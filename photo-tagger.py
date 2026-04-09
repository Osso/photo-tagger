#!/usr/bin/env -S uv run --project /syncthing/Sync/Projects/apps/photo-tagger --quiet python3 -u
"""
Photo tagger using local vision LLM (ollama).
Extracts tags, dates, and descriptions for photo organization.
Results cached in SQLite for resumability.
"""

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import signal
import sys

def handle_interrupt(signum, frame):
    print("\n\nInterrupted. Progress saved.")
    sys.exit(0)

signal.signal(signal.SIGINT, handle_interrupt)

import sqlite3
import subprocess
import json
import base64
from pathlib import Path
from datetime import datetime
import argparse
import pillow_heif
pillow_heif.register_heif_opener()  # Enable HEIC support in Pillow

DB_PATH = Path.home() / ".cache" / "photo-tagger" / "photos.db"
OUTPUT_DIR = Path("/syncthing/Pictures/Organized")
DUPLICATES_DIR = Path("/syncthing/Pictures/Duplicates")
MODEL = "qwen3-vl:8b"  # Best for orientation detection + tagging

PROMPT = """Analyze this photo and respond with ONLY valid JSON (no markdown):
{
  "rotation": 0,
  "tags": ["tag1", "tag2"],
  "people_count": 0,
  "event_type": "birthday/wedding/vacation/casual/portrait/landscape/other",
  "location_type": "indoor/outdoor/beach/park/home/restaurant/other",
  "description": "one sentence description"
}

For "rotation": If the image is sideways or upside down, specify degrees clockwise needed to fix it (0, 90, 180, or 270). Use 0 if already correct."""


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS photos (
            path TEXT PRIMARY KEY,
            hash TEXT,
            mtime REAL,
            exif_date TEXT,
            tags TEXT,
            people_count INTEGER,
            event_type TEXT,
            location_type TEXT,
            description TEXT,
            processed_at TEXT,
            error TEXT
        )
    """)
    # Add hash column if missing (migration)
    try:
        conn.execute("ALTER TABLE photos ADD COLUMN hash TEXT")
    except sqlite3.OperationalError:
        pass  # Column already exists
    conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(hash)")
    # Add phash column if missing (migration)
    try:
        conn.execute("ALTER TABLE photos ADD COLUMN phash TEXT")
    except sqlite3.OperationalError:
        pass  # Column already exists
    # Add faces_scanned column if missing (migration)
    try:
        conn.execute("ALTER TABLE photos ADD COLUMN faces_scanned INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Column already exists

    conn.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY,
            name TEXT,
            encoding BLOB,
            created_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS photo_faces (
            id INTEGER PRIMARY KEY,
            photo_hash TEXT,
            person_id INTEGER,
            face_index INTEGER,
            encoding BLOB,
            FOREIGN KEY (person_id) REFERENCES people(id)
        )
    """)
    # Add hash column if missing (migration)
    try:
        conn.execute("ALTER TABLE photo_faces ADD COLUMN photo_hash TEXT")
    except sqlite3.OperationalError:
        pass
    conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_faces_hash ON photo_faces(photo_hash)")

    conn.commit()
    return conn


def compute_hash(path: Path) -> str:
    """Compute SHA256 hash of file content."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]  # First 16 chars is enough


def get_exif_datetime(path: Path) -> datetime | None:
    """Extract full datetime from EXIF using exiv2."""
    try:
        result = subprocess.run(
            ["exiv2", "-g", "DateTimeOriginal", "-Pv", str(path)],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            # Format: "2013:08:10 11:16:56"
            dt_str = result.stdout.strip()
            return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass

    return None


def get_video_datetime(path: Path) -> datetime | None:
    """Extract creation datetime from video using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format_tags=creation_time",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            # Format: "2018-06-09T17:24:17.000000Z"
            dt_str = result.stdout.strip()
            # Remove microseconds and Z suffix
            if "." in dt_str:
                dt_str = dt_str.split(".")[0]
            if dt_str.endswith("Z"):
                dt_str = dt_str[:-1]
            return datetime.fromisoformat(dt_str)
    except Exception:
        pass

    return None


def get_media_datetime(path: Path) -> datetime | None:
    """Extract datetime from photo or video."""
    video_exts = {".mov", ".mp4", ".avi", ".3gp", ".mkv", ".webm", ".m4v"}
    if path.suffix.lower() in video_exts:
        return get_video_datetime(path)
    return get_exif_datetime(path)


def get_exif_date(path: Path) -> str | None:
    """Extract date from EXIF using exiv2."""
    try:
        result = subprocess.run(
            ["exiv2", "-g", "DateTimeOriginal", "-Pv", str(path)],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            # Format: "2013:08:10 11:16:56" -> "2013-08-10"
            date_str = result.stdout.strip().split()[0]
            return date_str.replace(":", "-")
    except Exception:
        pass

    # Try video date
    try:
        result = subprocess.run(
            ["exiv2", "-pa", str(path)],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stdout.split("\n"):
            if "CreateDate" in line and "T" in line:
                # Format: "2013-05-19T12:25:25-0400"
                parts = line.split()[-1].split("T")[0]
                return parts
    except Exception:
        pass

    return None


def needs_processing(conn: sqlite3.Connection, path: Path, min_age: int = 0) -> tuple[bool, str]:
    """Check if file needs processing. Returns (needs_processing, file_hash)."""
    import time
    stat = path.stat()
    mtime = stat.st_mtime

    # Skip files modified within min_age seconds
    if min_age > 0:
        age = time.time() - mtime
        if age < min_age:
            return False, ""

    file_hash = compute_hash(path)

    # Check by path first
    cur = conn.execute(
        "SELECT mtime, error, hash FROM photos WHERE path = ?",
        (str(path),)
    )
    row = cur.fetchone()
    if row is not None:
        # Re-process if modified or had error
        return (row[0] != mtime or row[1] is not None), file_hash

    # Check by hash (file may have been moved)
    cur = conn.execute(
        "SELECT path, error FROM photos WHERE hash = ?",
        (file_hash,)
    )
    row = cur.fetchone()
    if row is not None:
        old_path = row[0]
        # Update path in database
        conn.execute("UPDATE photos SET path = ? WHERE hash = ?", (str(path), file_hash))
        conn.commit()
        print(f"  (updated path: {old_path} -> {path})")
        # Re-process only if had error
        return row[1] is not None, file_hash

    return True, file_hash


def analyze_photo(path: Path, max_size: int = 1024, prompt: str = None) -> dict:
    """Send photo to ollama vision model for analysis."""
    from PIL import Image
    import io

    if prompt is None:
        prompt = PROMPT

    # Resize image to reduce processing time
    with Image.open(path) as img:
        # Convert to RGB if needed (handles RGBA, palette, etc.)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        # Resize if larger than max_size
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        # Encode to JPEG
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        image_data = base64.b64encode(buffer.getvalue()).decode()

    # Call ollama API
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [image_data],
        "stream": False
    }

    result = subprocess.run(
        ["curl", "-s", "http://localhost:11434/api/generate",
         "-d", "@-"],
        input=json.dumps(payload),
        capture_output=True, text=True, timeout=300
    )

    if result.returncode != 0:
        raise Exception(f"Ollama error: {result.stderr}")

    response = json.loads(result.stdout)
    text = response.get("response", "")

    # Parse JSON from response
    try:
        # Handle markdown code blocks
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {"description": text, "tags": [], "error": "parse_failed"}


def process_file(conn: sqlite3.Connection, path: Path, file_hash: str, dry_run: bool = False):
    """Process a single file."""
    mtime = path.stat().st_mtime
    exif_date = get_exif_date(path)

    if dry_run:
        print(f"Would process: {path} (date: {exif_date})")
        return

    try:
        import time
        start = time.time()
        result = analyze_photo(path)
        elapsed = time.time() - start

        # Fix rotation if needed
        rotation = result.get("rotation", 0)
        rotated = False
        if rotation in (90, 180, 270):
            rotated = rotate_image(path, rotation)

        conn.execute("""
            INSERT OR REPLACE INTO photos
            (path, hash, mtime, exif_date, tags, people_count, event_type,
             location_type, description, processed_at, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(path),
            file_hash,
            mtime,
            exif_date,
            json.dumps(result.get("tags", [])),
            result.get("people_count"),
            result.get("event_type"),
            result.get("location_type"),
            result.get("description"),
            datetime.now().isoformat(),
            result.get("error")
        ))
        conn.commit()
        rot_str = f" [rotated {rotation}°]" if rotated else ""
        print(f"✓ ({elapsed:.1f}s) {path.name}: {result.get('tags', [])[:3]}{rot_str}")
    except Exception as e:
        conn.execute("""
            INSERT OR REPLACE INTO photos (path, hash, mtime, exif_date, error, processed_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(path), file_hash, mtime, exif_date, str(e), datetime.now().isoformat()))
        conn.commit()
        print(f"✗ \"{path}\": {e}")


def find_photos(directory: Path) -> list[Path]:
    """Find all photo/video files."""
    extensions = {
        # Common formats
        ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".heic",
        # RAW formats
        ".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf",
        # Video formats
        ".mov", ".mp4", ".avi", ".3gp", ".mkv", ".webm", ".m4v",
    }
    photos = []
    for ext in extensions:
        photos.extend(directory.rglob(f"*{ext}"))
        photos.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted(set(photos))


def find_corrupted(directory: Path, delete: bool = False, dry_run: bool = False):
    """Find corrupted image files that can't be opened."""
    from PIL import Image

    photos = find_photos(directory)
    image_exts = {".jpg", ".jpeg", ".png", ".heic", ".gif", ".bmp", ".tif", ".tiff"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

    print(f"Checking {len(photos)} images for corruption...")

    corrupted = []
    for i, path in enumerate(photos, 1):
        if i % 500 == 0:
            print(f"  Checked {i}/{len(photos)}...")
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            corrupted.append((path, str(e)))

    print(f"\n=== Found {len(corrupted)} corrupted files ===\n")

    deleted = 0
    for path, error in corrupted:
        if delete:
            if dry_run:
                print(f"Would delete: \"{path}\" ({error})")
            else:
                path.unlink()
                print(f"Deleted: \"{path}\" ({error})")
            deleted += 1
        else:
            print(f"\"{path}\": {error}")

    if delete:
        print(f"\n{'Would delete' if dry_run else 'Deleted'} {deleted} corrupted files")


def compute_hashes(conn: sqlite3.Connection, directory: Path):
    """Compute and cache perceptual hashes for all images."""
    import imagehash
    from PIL import Image

    photos = find_photos(directory)
    image_exts = {".jpg", ".jpeg", ".png", ".heic", ".gif", ".bmp", ".tif", ".tiff"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

    # Load existing hashes
    cached = set()
    cur = conn.execute("SELECT path FROM photos WHERE phash IS NOT NULL")
    for row in cur.fetchall():
        cached.add(row[0])

    to_hash = [p for p in photos if str(p) not in cached]
    print(f"Found {len(photos)} images, {len(cached)} already hashed, {len(to_hash)} to hash...")

    for i, path in enumerate(to_hash, 1):
        if i % 100 == 0:
            print(f"  Hashed {i}/{len(to_hash)}...")
            conn.commit()
        try:
            img = Image.open(path)
            h = imagehash.phash(img)
            conn.execute(
                "INSERT OR REPLACE INTO photos (path, phash) VALUES (?, ?)",
                (str(path), str(h))
            )
        except Exception as e:
            print(f"  ✗ \"{path}\": {e}")

    conn.commit()
    print(f"Done. Hashed {len(to_hash)} images.")


def find_exact_duplicates(conn: sqlite3.Connection, directory: Path, delete: bool = False, dry_run: bool = False):
    """Find exact duplicate files using SHA256 content hash."""
    from collections import defaultdict

    all_files = find_photos(directory)
    print(f"Finding exact duplicates in {len(all_files)} files...")

    # Compute hashes
    hashes = defaultdict(list)  # hash -> [paths]
    for i, path in enumerate(all_files, 1):
        if i % 100 == 0:
            print(f"  Hashed {i}/{len(all_files)}...")

        # Check if already in database
        cur = conn.execute("SELECT hash FROM photos WHERE path = ?", (str(path),))
        row = cur.fetchone()
        if row and row[0]:
            file_hash = row[0]
        else:
            file_hash = compute_hash(path)
            # Store in database
            conn.execute("""
                INSERT OR REPLACE INTO photos (path, hash, mtime)
                VALUES (?, ?, ?)
            """, (str(path), file_hash, path.stat().st_mtime))

        hashes[file_hash].append(path)

    conn.commit()

    # Find groups with duplicates
    duplicates = [(h, paths) for h, paths in hashes.items() if len(paths) > 1]

    print(f"\n=== Exact Duplicates Found: {len(duplicates)} groups ===\n")

    deleted = 0
    for h, paths in duplicates:
        # Sort by path length (prefer shorter/cleaner names), then by name
        paths = sorted(paths, key=lambda p: (len(str(p)), str(p)))
        keep = paths[0]
        remove = paths[1:]

        if delete:
            if not keep.exists():
                continue
            print(f"Keep: \"{keep}\"")
            for p in remove:
                if not p.exists():
                    continue
                if dry_run:
                    print(f"  Would delete: \"{p}\"")
                else:
                    p.unlink()
                    conn.execute("DELETE FROM photos WHERE path = ?", (str(p),))
                    print(f"  Deleted: \"{p}\"")
                deleted += 1
            conn.commit()
        else:
            print(f"Hash {h}:")
            for p in paths:
                size_mb = p.stat().st_size / (1024 * 1024)
                print(f"  \"{p}\" ({size_mb:.1f} MB)")
        print()

    if delete:
        print(f"\n{'Would delete' if dry_run else 'Deleted'} {deleted} exact duplicates")

    return len(duplicates)


def find_duplicates(conn: sqlite3.Connection, directory: Path, threshold: int = 5, move: bool = False, dry_run: bool = False):
    """Find duplicate images using cached perceptual hashes."""
    import imagehash
    import shutil
    from collections import defaultdict

    photos = find_photos(directory)
    # Filter to images only
    image_exts = {".jpg", ".jpeg", ".png", ".heic", ".gif", ".bmp", ".tif", ".tiff"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]
    photo_set = {str(p) for p in photos}

    print(f"Finding duplicates in {len(photos)} images...")

    # Load cached phashes from database (only for files in this directory)
    cached = {}
    cur = conn.execute("SELECT path, phash FROM photos WHERE phash IS NOT NULL")
    for row in cur.fetchall():
        if row[0] in photo_set:
            cached[row[0]] = row[1]
    print(f"  ({len(cached)} hashes loaded)")

    hashes = defaultdict(list)
    for path_str, phash_str in cached.items():
        h = imagehash.hex_to_hash(phash_str)
        hashes[h].append(Path(path_str))

    # Find groups with duplicates
    duplicates = []
    seen_hashes = set()

    for h, paths in hashes.items():
        if len(paths) > 1:
            duplicates.append((h, paths))
        else:
            # Check for near-duplicates
            for other_h in seen_hashes:
                if h - other_h <= threshold:
                    duplicates.append((h, paths + hashes[other_h]))
                    break
        seen_hashes.add(h)

    print(f"\n=== Duplicates Found: {len(duplicates)} groups ===\n")

    moved = 0
    for h, paths in duplicates:
        # Sort by path length (prefer shorter/cleaner names), then by name
        paths = sorted(paths, key=lambda p: (len(str(p)), str(p)))
        keep = paths[0]
        remove = paths[1:]

        if move:
            # Skip if keep file no longer exists (already moved)
            if not keep.exists():
                continue
            print(f"Keep: \"{keep}\"")
            for p in remove:
                # Skip if file no longer exists (already moved)
                if not p.exists():
                    continue
                # Get year from EXIF or mtime
                exif_date = get_exif_date(p)
                if exif_date:
                    year = exif_date[:4]
                else:
                    mtime = p.stat().st_mtime
                    year = datetime.fromtimestamp(mtime).strftime("%Y")

                target_dir = DUPLICATES_DIR / year
                dst = target_dir / p.name

                # Handle duplicate filenames
                if dst.exists():
                    stem = dst.stem
                    ext = dst.suffix
                    i = 1
                    while dst.exists():
                        dst = target_dir / f"{stem}_{i}{ext}"
                        i += 1

                if dry_run:
                    print(f"  Would move: \"{p}\" -> \"{dst}\"")
                else:
                    target_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), str(dst))
                    conn.execute("UPDATE photos SET path = ? WHERE path = ?", (str(dst), str(p)))
                    print(f"  Moved: \"{p}\" -> \"{dst}\"")
                moved += 1
            conn.commit()
        else:
            print(f"Hash {h}:")
            for p in paths:
                print(f"  \"{p}\"")
        print()

    if move:
        print(f"\n{'Would move' if dry_run else 'Moved'} {moved} duplicates to {DUPLICATES_DIR}")


def find_faces(conn: sqlite3.Connection, directory: Path, name_faces: bool = False, limit: int = None):
    """Extract and cluster faces from photos."""
    import face_recognition
    import pickle
    from PIL import Image
    import tempfile

    photos = find_photos(directory)
    image_exts = {".jpg", ".jpeg", ".png"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

    # Skip photos already scanned for faces
    cur = conn.execute("SELECT path FROM photos WHERE faces_scanned = 1")
    scanned = {row[0] for row in cur.fetchall()}
    photos = [p for p in photos if str(p) not in scanned]

    if limit:
        photos = photos[:limit]

    # Load existing known people
    known_people = []
    cur = conn.execute("SELECT id, name, encoding FROM people WHERE encoding IS NOT NULL")
    for row in cur.fetchall():
        known_people.append({
            "id": row[0],
            "name": row[1],
            "encoding": pickle.loads(row[2])
        })

    print(f"Scanning {len(photos)} images for faces...")
    if known_people:
        print(f"  (matching against {len(known_people)} known people)")

    all_encodings = []  # (encoding, path, face_index, matched_person_id, face_location)

    for i, path in enumerate(photos, 1):
        if i % 50 == 0:
            print(f"  Processed {i}/{len(photos)}...")
        try:
            img = face_recognition.load_image_file(str(path))
            locations = face_recognition.face_locations(img)
            encodings = face_recognition.face_encodings(img, locations)
            for j, (enc, loc) in enumerate(zip(encodings, locations)):
                # Try to match against known people
                matched_id = None
                if known_people:
                    known_encs = [p["encoding"] for p in known_people]
                    distances = face_recognition.face_distance(known_encs, enc)
                    min_idx = distances.argmin()
                    if distances[min_idx] < 0.6:
                        matched_id = known_people[min_idx]["id"]
                all_encodings.append((enc, path, j, matched_id, loc))
        except Exception as e:
            print(f"  ✗ \"{path}\": {e}")
        # Mark photo as scanned for faces
        conn.execute("""
            INSERT INTO photos (path, faces_scanned) VALUES (?, 1)
            ON CONFLICT(path) DO UPDATE SET faces_scanned = 1
        """, (str(path),))
        if i % 100 == 0:
            conn.commit()
    conn.commit()

    print(f"\nFound {len(all_encodings)} faces total")

    if not all_encodings:
        return

    # Cluster unmatched faces
    print("Clustering faces...")
    clusters = []  # [(representative_encoding, [(path, idx, loc), ...], matched_person_id)]
    used = set()

    for i, (enc, path, idx, matched_id, loc) in enumerate(all_encodings):
        if i in used:
            continue

        cluster_faces = [(path, idx, loc)]
        used.add(i)

        for j, (other_enc, other_path, other_idx, other_matched, other_loc) in enumerate(all_encodings):
            if j in used:
                continue
            distance = face_recognition.face_distance([enc], other_enc)[0]
            if distance < 0.6:
                cluster_faces.append((other_path, other_idx, other_loc))
                used.add(j)

        clusters.append((enc, cluster_faces, matched_id))

    # Sort clusters by size
    clusters.sort(key=lambda x: len(x[1]), reverse=True)

    # Save all clusters to database and show results
    print(f"\n=== Face Clusters: {len(clusters)} people ===\n")

    for i, (enc, faces, matched_id) in enumerate(clusters[:20]):
        sample_path, sample_idx, sample_loc = faces[0]

        # Check if already in database
        existing_name = None
        person_id = matched_id
        if matched_id:
            cur = conn.execute("SELECT name FROM people WHERE id = ?", (matched_id,))
            row = cur.fetchone()
            if row:
                existing_name = row[0]
        else:
            # Save new cluster to database (unnamed)
            cur = conn.execute("""
                INSERT INTO people (name, encoding, created_at)
                VALUES (?, ?, ?)
            """, (None, pickle.dumps(enc), datetime.now().isoformat()))
            person_id = cur.lastrowid
            conn.commit()

        # Save photo-face relationships
        for path, idx, loc in faces:
            file_hash = compute_hash(path)
            conn.execute("""
                INSERT OR REPLACE INTO photo_faces (photo_hash, person_id, face_index)
                VALUES (?, ?, ?)
            """, (file_hash, person_id, idx))
        conn.commit()

        if existing_name:
            print(f"{existing_name}: {len(faces)} photos")
        else:
            print(f"Person {i+1} (unknown): {len(faces)} photos")

        for path, idx, loc in faces[:3]:
            print(f"  \"{path}\"")
        if len(faces) > 3:
            print(f"  ... and {len(faces) - 3} more")

        # Prompt for name if requested
        if name_faces and len(faces) >= 2:
            # Crop face from sample photo and display
            top, right, bottom, left = sample_loc
            # Add padding around face
            padding = int((bottom - top) * 0.3)
            img = Image.open(sample_path)
            crop_box = (
                max(0, left - padding),
                max(0, top - padding),
                min(img.width, right + padding),
                min(img.height, bottom + padding)
            )
            face_img = img.crop(crop_box)

            # Save to temp file and open
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                face_img.save(tmp.name)
                print(f"\n  Face from: \"{sample_path}\"")
                subprocess.Popen(["xdg-open", tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            import readline
            def prefill_input(prompt: str, prefill: str = "") -> str:
                def hook():
                    readline.insert_text(prefill)
                    readline.redisplay()
                readline.set_startup_hook(hook)
                try:
                    return input(prompt).strip()
                finally:
                    readline.set_startup_hook()

            if existing_name:
                name = prefill_input("  Name: ", existing_name)
            else:
                name = input("  Enter name (or Enter to skip): ").strip()
            if name and name != existing_name:
                conn.execute("UPDATE people SET name = ? WHERE id = ?", (name, person_id))
                conn.commit()
                print(f"  ✓ Saved as \"{name}\"")

        print()


def list_people(conn: sqlite3.Connection, name_people: bool = False, allow_rename: bool = False):
    """List known people from database."""
    import face_recognition
    import pickle
    from PIL import Image
    import tempfile

    cur = conn.execute("""
        SELECT p.id, p.name, p.encoding, p.created_at,
               COUNT(pf.id) as photo_count
        FROM people p
        LEFT JOIN photo_faces pf ON p.id = pf.person_id
        GROUP BY p.id
        ORDER BY photo_count DESC
    """)
    people = cur.fetchall()

    if not people:
        print("No known people yet. Run --faces first to detect faces.")
        return

    print(f"\n=== Known People: {len(people)} ===\n")

    for person_id, name, encoding_blob, created_at, photo_count in people:
        # Find sample photo via hash join
        sample_photo = None
        cur2 = conn.execute("""
            SELECT p.path FROM photo_faces pf
            JOIN photos p ON pf.photo_hash = p.hash
            WHERE pf.person_id = ? AND p.path IS NOT NULL
            LIMIT 10
        """, (person_id,))
        for row in cur2.fetchall():
            if row[0] and Path(row[0]).exists():
                sample_photo = row[0]
                break

        print(f"{name or '(unnamed)'}: {photo_count} photos (id={person_id})")
        if sample_photo:
            print(f"  Sample: \"{sample_photo}\"")

        # Only prompt for unnamed, or all if allow_rename
        if name_people and (not name or allow_rename):
            if not sample_photo or not Path(sample_photo).exists():
                print("  (no valid sample photo found)")
                continue

            # Find and crop the face from sample photo
            try:
                stored_enc = pickle.loads(encoding_blob) if encoding_blob else None
                img = face_recognition.load_image_file(sample_photo)
                locations = face_recognition.face_locations(img)
                encodings = face_recognition.face_encodings(img, locations)

                # Find the face matching stored encoding
                face_loc = None
                if stored_enc is not None and encodings:
                    distances = face_recognition.face_distance(encodings, stored_enc)
                    best_idx = distances.argmin()
                    if distances[best_idx] < 0.6:
                        face_loc = locations[best_idx]

                # Always open full photo for context
                subprocess.Popen(["xdg-open", sample_photo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                # Also open cropped face if found
                if face_loc:
                    top, right, bottom, left = face_loc
                    padding = int((bottom - top) * 0.3)
                    pil_img = Image.open(sample_photo)
                    crop_box = (
                        max(0, left - padding),
                        max(0, top - padding),
                        min(pil_img.width, right + padding),
                        min(pil_img.height, bottom + padding)
                    )
                    face_img = pil_img.crop(crop_box)

                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                        face_img.save(tmp.name)
                        subprocess.Popen(["xdg-open", tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                subprocess.Popen(["xdg-open", sample_photo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            import readline
            def prefill_input(prompt: str, prefill: str = "") -> str:
                def hook():
                    readline.insert_text(prefill)
                    readline.redisplay()
                readline.set_startup_hook(hook)
                try:
                    return input(prompt).strip()
                finally:
                    readline.set_startup_hook()

            if name:
                new_name = prefill_input("  Name: ", name)
            else:
                new_name = input("  Enter name (or Enter to skip): ").strip()
            if new_name and new_name != name:
                conn.execute("UPDATE people SET name = ? WHERE id = ?", (new_name, person_id))
                conn.commit()
                print(f"  ✓ Saved as \"{new_name}\"")

        print()


def detect_orientation_from_ml(path: Path) -> int | None:
    """Detect image orientation using ResNet ML model. Returns rotation needed (0, 90, 180, 270) or None."""
    try:
        import torch
        from PIL import Image
        import torchvision.transforms as transforms
        from check_orientation import pre_trained_models

        # Load model (cached after first call)
        if not hasattr(detect_orientation_from_ml, '_model'):
            detect_orientation_from_ml._model = pre_trained_models.create_model("swsl_resnext50_32x4d")
            detect_orientation_from_ml._model.eval()

        model = detect_orientation_from_ml._model

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        img = Image.open(path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            probs = output[0].numpy()
            pred_class = probs.argmax()

        # Model predicts current rotation of image
        # If image is at 270°, we need to rotate 90° CW to fix
        # If image is at 90°, we need to rotate 270° CW to fix
        fix_rotation = {0: 0, 1: 270, 2: 180, 3: 90}
        return fix_rotation[pred_class]
    except Exception as e:
        return None


def detect_orientation_from_llm(path: Path) -> int | None:
    """Detect image orientation using vision LLM. Returns rotation needed (0, 90, 180, 270) or None."""
    prompt = """Look at this image. Is it rotated incorrectly?
Respond with ONLY one of these exact words:
- "correct" if the image is right-side up
- "90" if it needs to be rotated 90 degrees clockwise to be correct
- "180" if it's upside down
- "270" if it needs to be rotated 270 degrees clockwise (or 90 counter-clockwise) to be correct"""

    try:
        with open(path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode()

        payload = {
            "model": MODEL,
            "prompt": prompt,
            "images": [image_data],
            "stream": False
        }

        result = subprocess.run(
            ["curl", "-s", "http://localhost:11434/api/generate", "-d", "@-"],
            input=json.dumps(payload),
            capture_output=True, text=True, timeout=300
        )

        if result.returncode != 0:
            return None

        response = json.loads(result.stdout)
        text = response.get("response", "").strip().lower()

        if "correct" in text or "right" in text or "normal" in text:
            return 0
        elif "270" in text:
            return 270
        elif "180" in text:
            return 180
        elif "90" in text:
            return 90

        return None
    except Exception:
        return None


def detect_orientation_from_faces(path: Path) -> int | None:
    """Detect image orientation using face detection. Returns rotation needed (0, 90, 180, 270) or None."""
    import face_recognition
    from PIL import Image

    try:
        # Try each rotation and see which one detects the most faces
        original = Image.open(path)
        best_rotation = None
        best_face_count = 0

        for rotation in [0, 90, 180, 270]:
            if rotation == 0:
                img = original
            else:
                img = original.rotate(-rotation, expand=True)

            # Convert to numpy array for face_recognition
            import numpy as np
            img_array = np.array(img)

            # Count faces detected at this rotation
            face_locations = face_recognition.face_locations(img_array)
            face_count = len(face_locations)

            if face_count > best_face_count:
                best_face_count = face_count
                best_rotation = rotation

        original.close()

        if best_face_count == 0:
            return None  # No faces at any rotation

        return best_rotation
    except Exception:
        return None


def rotate_image(path: Path, degrees: int) -> bool:
    """Rotate image by specified degrees (90, 180, 270). Lossless for JPEG."""
    if degrees == 0:
        return False

    if path.suffix.lower() in (".jpg", ".jpeg"):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name

        result = subprocess.run(
            ["jpegtran", "-copy", "all", "-perfect", "-rotate", str(degrees),
             "-outfile", tmp_path, str(path)],
            capture_output=True
        )
        if result.returncode == 0:
            import shutil
            shutil.move(tmp_path, str(path))
            return True
        else:
            Path(tmp_path).unlink(missing_ok=True)
            return False
    else:
        from PIL import Image
        try:
            with Image.open(path) as img:
                # PIL rotates counter-clockwise, so negate
                rotated = img.rotate(-degrees, expand=True)
                fmt = img.format or "PNG"
                rotated.save(path, fmt)
                return True
        except Exception:
            return False


def fix_orientation(path: Path) -> bool:
    """Fix photo orientation based on EXIF data. Returns True if modified."""
    from PIL import Image

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            orientation = exif.get(274)  # 274 is the orientation tag
            if orientation is None or orientation == 1:
                return False  # Already correct

        # Use jpegtran for lossless JPEG rotation
        if path.suffix.lower() in (".jpg", ".jpeg"):
            # Map EXIF orientation to jpegtran transforms
            transforms = {
                2: ["-flip", "horizontal"],
                3: ["-rotate", "180"],
                4: ["-flip", "vertical"],
                5: ["-transpose"],
                6: ["-rotate", "90"],
                7: ["-transverse"],
                8: ["-rotate", "270"],
            }
            if orientation not in transforms:
                return False

            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name

            result = subprocess.run(
                ["jpegtran", "-copy", "all", "-perfect"] + transforms[orientation] +
                ["-outfile", tmp_path, str(path)],
                capture_output=True
            )
            if result.returncode == 0:
                import shutil
                shutil.move(tmp_path, str(path))
                # Reset EXIF orientation to 1 (normal)
                subprocess.run(
                    ["exiv2", "-M", "set Exif.Image.Orientation 1", str(path)],
                    capture_output=True
                )
                return True
            else:
                Path(tmp_path).unlink(missing_ok=True)
                return False
        else:
            # Fallback to PIL for non-JPEG (lossy for formats that don't support lossless)
            from PIL import ImageOps
            with Image.open(path) as img:
                fixed = ImageOps.exif_transpose(img)
                if fixed is not None:
                    fmt = img.format or "PNG"
                    fixed.save(path, fmt)
                    return True
    except Exception:
        pass
    return False


def get_people_in_photo(conn: sqlite3.Connection, photo_path: str) -> list[str]:
    """Get names of people in a photo. Skips people named 'i' (ignore marker)."""
    # Look up by hash (canonical way)
    try:
        file_hash = compute_hash(Path(photo_path))
        cur = conn.execute("""
            SELECT DISTINCT p.name FROM photo_faces pf
            JOIN people p ON pf.person_id = p.id
            WHERE pf.photo_hash = ? AND p.name IS NOT NULL AND p.name != '' AND LOWER(p.name) != 'i'
            ORDER BY p.name
        """, (file_hash,))
        return [row[0] for row in cur.fetchall()]
    except Exception:
        return []


def rename_with_names(conn: sqlite3.Connection, directory: Path, dry_run: bool = False):
    """Rename photos to include people names."""
    import re

    photos = find_photos(directory)
    image_exts = {".jpg", ".jpeg", ".png", ".heic"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

    print(f"Checking {len(photos)} photos for people names...")
    renamed = 0
    skipped = 0

    for i, path in enumerate(photos, 1):
        if i % 100 == 0:
            print(f"  Processed {i}/{len(photos)}...")

        people = get_people_in_photo(conn, str(path))
        if not people:
            skipped += 1
            continue

        # Build new filename with people names
        stem = path.stem
        ext = path.suffix.lower()
        if ext == ".jpeg":
            ext = ".jpg"

        # Check if names already in filename
        people_str = "_".join(n.replace(" ", "-") for n in people[:5])
        if len(people) > 5:
            people_str += f"_+{len(people)-5}"

        if people_str in stem:
            continue  # Already has names

        # Clean up stem (normalize spaces)
        clean_stem = re.sub(r'\s+', ' ', stem).strip()
        new_name = f"{clean_stem}_{people_str}{ext}"
        new_path = path.parent / new_name

        if new_path.exists():
            print(f"  Skip (exists): \"{new_path}\"")
            continue

        if dry_run:
            print(f"Would rename: \"{path.name}\" -> \"{new_name}\"")
        else:
            path.rename(new_path)
            # Update database
            conn.execute("UPDATE photos SET path = ? WHERE path = ?", (str(new_path), str(path)))
            conn.commit()
            print(f"Renamed: \"{path.name}\" -> \"{new_name}\"")
        renamed += 1

    print(f"\n{'Would rename' if dry_run else 'Renamed'} {renamed} photos ({skipped} had no people)")


def fix_file_dates(directory: Path, dry_run: bool = False):
    """Update file mtime to match EXIF date."""
    import os

    photos = find_photos(directory)
    print(f"Checking {len(photos)} files for EXIF dates...")

    fixed = 0
    no_exif = 0
    already_correct = 0
    skipped_invalid = 0

    now = datetime.now()
    min_valid_date = datetime(1990, 1, 1)  # Photos before 1990 are suspicious

    for i, path in enumerate(photos, 1):
        if i % 100 == 0:
            print(f"  Processed {i}/{len(photos)}...")

        exif_dt = get_media_datetime(path)
        if not exif_dt:
            no_exif += 1
            continue

        # Sanity checks
        if exif_dt > now:
            print(f"  Skipping \"{path}\": EXIF date in future ({exif_dt})")
            skipped_invalid += 1
            continue
        if exif_dt < min_valid_date:
            print(f"  Skipping \"{path}\": EXIF date too old ({exif_dt})")
            skipped_invalid += 1
            continue
        # Skip placeholder dates (camera defaults when date not set)
        if exif_dt.hour == 0 and exif_dt.minute == 0 and exif_dt.second == 0 and exif_dt.day == 1:
            skipped_invalid += 1
            continue

        # Get current mtime
        current_mtime = datetime.fromtimestamp(path.stat().st_mtime)

        # Check if already matches (within 1 second)
        if abs((current_mtime - exif_dt).total_seconds()) < 1:
            already_correct += 1
            continue

        if dry_run:
            print(f"Would fix: \"{path}\" ({current_mtime} -> {exif_dt})")
        else:
            timestamp = exif_dt.timestamp()
            os.utime(path, (timestamp, timestamp))  # Set both atime and mtime
            print(f"Fixed: \"{path}\" -> {exif_dt}")
        fixed += 1

    print(f"\n{'Would fix' if dry_run else 'Fixed'} {fixed} files")
    print(f"  Already correct: {already_correct}")
    print(f"  No EXIF date: {no_exif}")
    if skipped_invalid:
        print(f"  Skipped (invalid date): {skipped_invalid}")


def organize_by_year(directory: Path, dry_run: bool = False):
    """Organize photos into folders by year based on EXIF date."""
    import shutil

    photos = find_photos(directory)
    output_dir = OUTPUT_DIR

    print(f"Scanning {len(photos)} files for dates...")
    moved = 0
    no_date = 0
    used_mtime = 0

    for i, path in enumerate(photos, 1):
        if i % 100 == 0:
            print(f"  Processed {i}/{len(photos)}...")

        exif_date = get_exif_date(path)
        if not exif_date:
            # Fall back to mtime if it looks like an old date (before 2020)
            mtime = path.stat().st_mtime
            mtime_date = datetime.fromtimestamp(mtime)
            if mtime_date.year < 2020:
                exif_date = mtime_date.strftime("%Y-%m-%d")
                used_mtime += 1
            else:
                no_date += 1
                continue

        year = exif_date[:4]
        target_dir = output_dir / year

        # Normalize extension
        ext = path.suffix.lower()
        if ext == ".jpeg":
            ext = ".jpg"

        dst = target_dir / f"{path.stem}{ext}"

        # Handle duplicate filenames
        if dst.exists():
            stem = dst.stem
            j = 1
            while dst.exists():
                dst = target_dir / f"{stem}_{j}{ext}"
                j += 1

        if dry_run:
            print(f"Would move: \"{path}\" -> \"{dst}\"")
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dst))
            print(f"Moved: \"{path}\" -> \"{dst}\"")
        moved += 1

    print(f"\n{'Would move' if dry_run else 'Moved'} {moved} photos ({used_mtime} used mtime, {no_date} had no date)")


def organize_by_events(conn: sqlite3.Connection, base_dir: Path, dry_run: bool = False):
    """Organize photos into folders by date/event."""
    import shutil
    from collections import defaultdict, Counter

    cur = conn.execute("""
        SELECT exif_date, path, tags, event_type, location_type
        FROM photos
        WHERE exif_date IS NOT NULL AND error IS NULL
        ORDER BY exif_date
    """)
    rows = cur.fetchall()

    if not rows:
        print("No processed photos with dates found.")
        return

    # Group by date
    by_date = defaultdict(list)
    for row in rows:
        date = row[0]
        by_date[date].append({
            "path": Path(row[1]),
            "tags": json.loads(row[2]) if row[2] else [],
            "event_type": row[3],
            "location_type": row[4]
        })

    output_dir = OUTPUT_DIR
    moved = 0

    for date in sorted(by_date.keys()):
        photos = by_date[date]
        year = date[:4]

        # Collect all tags and determine event name
        all_tags = []
        for p in photos:
            all_tags.extend(p["tags"])
        tag_counter = Counter(all_tags)
        top_tags = [t for t, _ in tag_counter.most_common(10)]
        tag_str = " ".join(t.lower() for t in top_tags)

        event_types = [p["event_type"] for p in photos if p["event_type"]]
        event_counter = Counter(event_types)
        primary_event = event_counter.most_common(1)[0][0] if event_counter else "misc"

        # Build event name from tags
        if "christmas" in tag_str or "xmas" in tag_str:
            event_name = "Christmas"
        elif "birthday" in tag_str:
            event_name = "Birthday"
        elif "wedding" in tag_str:
            event_name = "Wedding"
        elif "graduation" in tag_str:
            event_name = "Graduation"
        elif "halloween" in tag_str:
            event_name = "Halloween"
        elif "easter" in tag_str:
            event_name = "Easter"
        elif "thanksgiving" in tag_str:
            event_name = "Thanksgiving"
        elif "vacation" in tag_str or "beach" in tag_str or "travel" in tag_str:
            event_name = "Vacation"
        elif "concert" in tag_str or "performance" in tag_str or "choir" in tag_str:
            event_name = "Concert"
        elif "sports" in tag_str or "cheerleading" in tag_str or "game" in tag_str:
            event_name = "Sports"
        elif "family" in tag_str and "gathering" in tag_str:
            event_name = "Family_Gathering"
        else:
            event_name = primary_event.title().replace(" ", "_")

        # Build folder name: YYYY-MM-DD_EventName
        folder_name = f"{date}_{event_name}"

        target_dir = output_dir / year / folder_name

        for photo in photos:
            src = photo["path"]

            # Build filename with people names
            # Normalize spaces in original filename
            import re
            clean_stem = re.sub(r'\s+', ' ', src.stem).strip()

            # Normalize extension
            ext = src.suffix.lower()
            if ext == ".jpeg":
                ext = ".jpg"

            people = get_people_in_photo(conn, str(src))
            if people:
                # Sanitize names for filename
                people_str = "_".join(n.replace(" ", "-") for n in people[:5])
                if len(people) > 5:
                    people_str += f"_+{len(people)-5}"
                new_name = f"{clean_stem}_{people_str}{ext}"
            else:
                new_name = f"{clean_stem}{ext}"

            dst = target_dir / new_name

            # Handle duplicate filenames
            if dst.exists():
                stem = dst.stem
                suffix = dst.suffix
                i = 1
                while dst.exists():
                    dst = target_dir / f"{stem}_{i}{suffix}"
                    i += 1

            if dry_run:
                print(f"Would move: \"{src}\" -> \"{dst}\"")
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                # Update database with new path
                conn.execute("UPDATE photos SET path = ? WHERE path = ?", (str(dst), str(src)))
                conn.commit()
                print(f"Moved: \"{src}\" -> \"{dst}\"")
            moved += 1

    print(f"\n{'Would move' if dry_run else 'Moved'} {moved} photos into {output_dir}")


def show_events(conn: sqlite3.Connection):
    """Cluster photos by date and suggest event names."""
    cur = conn.execute("""
        SELECT exif_date, path, tags, event_type, location_type, people_count, description
        FROM photos
        WHERE exif_date IS NOT NULL AND error IS NULL
        ORDER BY exif_date
    """)
    rows = cur.fetchall()

    if not rows:
        print("No processed photos with dates found.")
        return

    # Group by date
    from collections import defaultdict
    by_date = defaultdict(list)
    for row in rows:
        date = row[0]  # YYYY-MM-DD
        by_date[date].append({
            "path": row[1],
            "tags": json.loads(row[2]) if row[2] else [],
            "event_type": row[3],
            "location_type": row[4],
            "people_count": row[5],
            "description": row[6]
        })

    print(f"\n=== Events by Date ({len(by_date)} dates) ===\n")

    for date in sorted(by_date.keys()):
        photos = by_date[date]

        # Collect all tags
        all_tags = []
        for p in photos:
            all_tags.extend(p["tags"])

        # Count event types
        event_types = [p["event_type"] for p in photos if p["event_type"]]
        location_types = [p["location_type"] for p in photos if p["location_type"]]
        total_people = sum(p["people_count"] or 0 for p in photos)

        # Most common event type
        from collections import Counter
        event_counter = Counter(event_types)
        location_counter = Counter(location_types)
        tag_counter = Counter(all_tags)

        primary_event = event_counter.most_common(1)[0][0] if event_counter else "unknown"
        location_counter.most_common(1)[0][0] if location_counter else "unknown"
        top_tags = [t for t, _ in tag_counter.most_common(5)]

        # Suggest event name from tags
        year = date[:4]
        tag_str = " ".join(t.lower() for t in top_tags[:10])

        if "christmas" in tag_str or "xmas" in tag_str:
            event_name = f"Christmas {year}"
        elif "birthday" in tag_str:
            event_name = f"Birthday {year}"
        elif "wedding" in tag_str:
            event_name = f"Wedding {year}"
        elif "graduation" in tag_str:
            event_name = f"Graduation {year}"
        elif "halloween" in tag_str:
            event_name = f"Halloween {year}"
        elif "easter" in tag_str:
            event_name = f"Easter {year}"
        elif "thanksgiving" in tag_str:
            event_name = f"Thanksgiving {year}"
        elif "vacation" in tag_str or "beach" in tag_str or "travel" in tag_str:
            event_name = f"Vacation {year}"
        elif "concert" in tag_str or "performance" in tag_str or "choir" in tag_str:
            event_name = f"Concert {year}"
        elif "sports" in tag_str or "cheerleading" in tag_str or "game" in tag_str:
            event_name = f"Sports Event {year}"
        elif "family" in tag_str and "gathering" in tag_str:
            event_name = f"Family Gathering {year}"
        else:
            event_name = f"{primary_event.title()} {year}"

        print(f"{date}: {len(photos)} photos")
        print(f"  Event: {event_name}")
        print(f"  People: ~{total_people}")
        print(f"  Top tags: {top_tags[:5]}")
        print()


def show_stats(conn: sqlite3.Connection):
    """Show processing statistics."""
    cur = conn.execute("SELECT COUNT(*) FROM photos WHERE error IS NULL")
    success = cur.fetchone()[0]
    cur = conn.execute("SELECT COUNT(*) FROM photos WHERE error IS NOT NULL")
    errors = cur.fetchone()[0]
    cur = conn.execute("""
        SELECT event_type, COUNT(*) FROM photos
        WHERE event_type IS NOT NULL
        GROUP BY event_type ORDER BY COUNT(*) DESC
    """)
    events = cur.fetchall()

    print("\n=== Stats ===")
    print(f"Processed: {success}, Errors: {errors}")
    if events:
        print("Event types:")
        for event, count in events:
            print(f"  {event}: {count}")


def main():
    global MODEL
    parser = argparse.ArgumentParser(description="Tag photos using local vision LLM")
    parser.add_argument("directory", type=Path, help="Directory to scan")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed")
    parser.add_argument("--stats", action="store_true", help="Show statistics only")
    parser.add_argument("--organize-by-event", action="store_true", help="Move photos into event folders")
    parser.add_argument("--organize-by-year", action="store_true", help="Move photos into year folders (no tagging needed)")
    parser.add_argument("--move-duplicates", action="store_true", help="Move similar images to Duplicates folder (perceptual hash)")
    parser.add_argument("--delete-exact-duplicates", action="store_true", help="Delete exact duplicates (SHA256, keeps shortest filename)")
    parser.add_argument("--compute-phash", action="store_true", help="Compute perceptual hashes for images")
    parser.add_argument("--compute-sha256", action="store_true", help="Compute SHA256 hashes for all files")
    parser.add_argument("--delete-corrupted", action="store_true", help="Delete corrupted image files")
    parser.add_argument("--fix-orientation-from-exif", action="store_true", help="Fix photo orientation from EXIF")
    parser.add_argument("--fix-dates", action="store_true", help="Set file mtime from EXIF date")
    parser.add_argument("--fix-orientation-llm", action="store_true", help="Fix orientation using vision LLM")
    parser.add_argument("--fix-orientation-ml", action="store_true", help="Fix orientation using ResNet ML model")
    parser.add_argument("--compute-tags", action="store_true", help="Analyze photos with vision LLM for tags")
    parser.add_argument("--compute-faces", action="store_true", help="Find and cluster faces")
    parser.add_argument("--name-people", action="store_true", help="Name/rename known people")
    parser.add_argument("--rename-with-names", action="store_true", help="Rename photos to include people names")
    parser.add_argument("--name", action="store_true", help="Prompt to name (use with --compute-faces)")
    parser.add_argument("--limit", type=int, help="Process only N files")
    parser.add_argument("--min-age", type=int, default=300, help="Skip files modified within N seconds (default: 300)")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default: {MODEL})")
    args = parser.parse_args()

    MODEL = args.model

    conn = init_db()

    if args.stats:
        show_stats(conn)
        return

    if args.organize_by_event:
        organize_by_events(conn, args.directory, args.dry_run)
        return

    if args.organize_by_year:
        organize_by_year(args.directory, args.dry_run)
        return

    if args.delete_exact_duplicates:
        find_exact_duplicates(conn, args.directory, delete=True, dry_run=args.dry_run)
        return

    if args.move_duplicates:
        compute_hashes(conn, args.directory)
        find_duplicates(conn, args.directory, move=True, dry_run=args.dry_run)
        return

    if args.compute_phash:
        compute_hashes(conn, args.directory)
        return

    if args.compute_sha256:
        photos = find_photos(args.directory)
        print(f"Computing SHA256 for {len(photos)} files...")
        computed = 0
        for i, path in enumerate(photos, 1):
            if i % 100 == 0:
                print(f"  Hashed {i}/{len(photos)}...")
            cur = conn.execute("SELECT hash FROM photos WHERE path = ?", (str(path),))
            row = cur.fetchone()
            if row and row[0]:
                continue
            file_hash = compute_hash(path)
            conn.execute("""
                INSERT OR REPLACE INTO photos (path, hash, mtime)
                VALUES (?, ?, ?)
            """, (str(path), file_hash, path.stat().st_mtime))
            computed += 1
            if computed % 100 == 0:
                conn.commit()
        conn.commit()
        print(f"Done. Computed {computed} new hashes.")
        return

    if args.delete_corrupted:
        find_corrupted(args.directory, delete=True, dry_run=args.dry_run)
        return

    if args.fix_dates:
        fix_file_dates(args.directory, args.dry_run)
        return

    if args.fix_orientation_from_exif:
        photos = find_photos(args.directory)
        image_exts = {".jpg", ".jpeg", ".png"}
        photos = [p for p in photos if p.suffix.lower() in image_exts]
        print(f"Checking {len(photos)} images for orientation...")
        fixed = 0
        for i, path in enumerate(photos, 1):
            if i % 100 == 0:
                print(f"  Checked {i}/{len(photos)}...")
            if args.dry_run:
                from PIL import Image
                try:
                    with Image.open(path) as img:
                        orientation = img.getexif().get(274)
                        if orientation and orientation != 1:
                            print(f"Would fix: \"{path}\" (orientation={orientation})")
                            fixed += 1
                except Exception:
                    pass
            else:
                if fix_orientation(path):
                    print(f"Fixed: \"{path}\"")
                    fixed += 1
        print(f"\n{'Would fix' if args.dry_run else 'Fixed'} {fixed} photos")
        return

    if args.fix_orientation_llm:
        photos = find_photos(args.directory)
        image_exts = {".jpg", ".jpeg", ".png"}
        photos = [p for p in photos if p.suffix.lower() in image_exts]
        if args.limit:
            photos = photos[:args.limit]
        print(f"Detecting orientation in {len(photos)} images using LLM...")
        fixed = 0
        for i, path in enumerate(photos, 1):
            print(f"[{i}/{len(photos)}] ", end="", flush=True)
            rotation = detect_orientation_from_llm(path)
            if rotation is None:
                print(f"? \"{path}\"")
                continue
            if rotation == 0:
                print(f"✓ \"{path}\"")
                continue
            if args.dry_run:
                print(f"Would rotate {rotation}°: \"{path}\"")
                fixed += 1
            else:
                if rotate_image(path, rotation):
                    print(f"Rotated {rotation}°: \"{path}\"")
                    fixed += 1
        print(f"\n{'Would fix' if args.dry_run else 'Fixed'} {fixed} photos")
        return

    if args.fix_orientation_ml:
        photos = find_photos(args.directory)
        image_exts = {".jpg", ".jpeg", ".png"}
        photos = [p for p in photos if p.suffix.lower() in image_exts]
        if args.limit:
            photos = photos[:args.limit]
        print(f"Detecting orientation in {len(photos)} images using ML model...")
        fixed = 0
        for i, path in enumerate(photos, 1):
            print(f"[{i}/{len(photos)}] ", end="", flush=True)
            rotation = detect_orientation_from_ml(path)
            if rotation is None:
                print(f"? \"{path}\"")
                continue
            if rotation == 0:
                print(f"✓ \"{path}\"")
                continue
            if args.dry_run:
                print(f"Would rotate {rotation}°: \"{path}\"")
                fixed += 1
            else:
                if rotate_image(path, rotation):
                    print(f"Rotated {rotation}°: \"{path}\"")
                    fixed += 1
        print(f"\n{'Would fix' if args.dry_run else 'Fixed'} {fixed} photos")
        return

    if args.name_people:
        list_people(conn, name_people=True, allow_rename=True)
        return

    if args.rename_with_names:
        rename_with_names(conn, args.directory, args.dry_run)
        return

    if args.compute_faces:
        find_faces(conn, args.directory, args.name, args.limit)
        return

    if args.compute_tags:
        photos = find_photos(args.directory)
        print(f"Found {len(photos)} photos/videos")

        # Filter to only those needing processing
        to_process = []
        for p in photos:
            needs, file_hash = needs_processing(conn, p, args.min_age)
            if needs:
                to_process.append((p, file_hash))
        print(f"Need processing: {len(to_process)}")

        if args.limit:
            to_process = to_process[:args.limit]
            print(f"Limited to: {len(to_process)}")

        for i, (path, file_hash) in enumerate(to_process, 1):
            print(f"[{i}/{len(to_process)}] ", end="")
            process_file(conn, path, file_hash, args.dry_run)

        if not args.dry_run:
            show_stats(conn)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
