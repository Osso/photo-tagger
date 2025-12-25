#!/usr/bin/env -S uv run --project /home/osso/Projects/photo-tagger --quiet python3 -u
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

DB_PATH = Path.home() / ".cache" / "photo-tagger" / "photos.db"
MODEL = "llava:7b"  # Good quality vision model

PROMPT = """Analyze this photo and respond with ONLY valid JSON (no markdown):
{
  "tags": ["tag1", "tag2"],
  "people_count": 0,
  "event_type": "birthday/wedding/vacation/casual/portrait/landscape/other",
  "location_type": "indoor/outdoor/beach/park/home/restaurant/other",
  "description": "one sentence description"
}"""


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

    conn.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY,
            name TEXT,
            encoding BLOB,
            sample_photo TEXT,
            created_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS photo_faces (
            id INTEGER PRIMARY KEY,
            photo_path TEXT,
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
        conn.execute("UPDATE photo_faces SET photo_path = ? WHERE photo_hash = ?", (str(path), file_hash))
        conn.commit()
        print(f"  (updated path: {old_path} -> {path})")
        # Re-process only if had error
        return row[1] is not None, file_hash

    return True, file_hash


def analyze_photo(path: Path) -> dict:
    """Send photo to ollama vision model for analysis."""
    # Read and base64 encode image
    with open(path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()

    # Call ollama API
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [image_data],
        "stream": False
    }

    result = subprocess.run(
        ["curl", "-s", "http://localhost:11434/api/generate",
         "-d", "@-"],
        input=json.dumps(payload),
        capture_output=True, text=True, timeout=120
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
        result = analyze_photo(path)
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
        print(f"✓ \"{path}\": {result.get('tags', [])[:3]}")
    except Exception as e:
        conn.execute("""
            INSERT OR REPLACE INTO photos (path, hash, mtime, exif_date, error, processed_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(path), file_hash, mtime, exif_date, str(e), datetime.now().isoformat()))
        conn.commit()
        print(f"✗ \"{path}\": {e}")


def find_photos(directory: Path) -> list[Path]:
    """Find all photo/video files."""
    extensions = {".jpg", ".jpeg", ".png", ".heic", ".mov", ".mp4", ".avi", ".3gp"}
    photos = []
    for ext in extensions:
        photos.extend(directory.rglob(f"*{ext}"))
        photos.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted(set(photos))


def find_duplicates(directory: Path, threshold: int = 5):
    """Find duplicate images using perceptual hashing."""
    import imagehash
    from PIL import Image
    from collections import defaultdict

    photos = find_photos(directory)
    # Filter to images only
    image_exts = {".jpg", ".jpeg", ".png", ".heic"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

    print(f"Scanning {len(photos)} images for duplicates...")

    hashes = defaultdict(list)
    for i, path in enumerate(photos, 1):
        if i % 100 == 0:
            print(f"  Hashed {i}/{len(photos)}...")
        try:
            img = Image.open(path)
            h = imagehash.phash(img)
            hashes[h].append(path)
        except Exception as e:
            print(f"  ✗ \"{path}\": {e}")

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
    for h, paths in duplicates:
        print(f"Hash {h}:")
        for p in paths:
            print(f"  \"{p}\"")
        print()


def find_faces(conn: sqlite3.Connection, directory: Path, name_faces: bool = False):
    """Extract and cluster faces from photos."""
    import face_recognition
    import pickle
    from PIL import Image
    import tempfile

    photos = find_photos(directory)
    image_exts = {".jpg", ".jpeg", ".png"}
    photos = [p for p in photos if p.suffix.lower() in image_exts]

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
        sample_photo = str(sample_path)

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
                INSERT INTO people (name, encoding, sample_photo, created_at)
                VALUES (?, ?, ?, ?)
            """, (None, pickle.dumps(enc), sample_photo, datetime.now().isoformat()))
            person_id = cur.lastrowid
            conn.commit()

        # Save photo-face relationships
        for path, idx, loc in faces:
            file_hash = compute_hash(path)
            conn.execute("""
                INSERT OR REPLACE INTO photo_faces (photo_path, photo_hash, person_id, face_index)
                VALUES (?, ?, ?, ?)
            """, (str(path), file_hash, person_id, idx))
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
            img = Image.open(sample_photo)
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
                print(f"\n  Face from: \"{sample_photo}\"")
                subprocess.Popen(["xdg-open", tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if existing_name:
                name = input(f"  Rename \"{existing_name}\" (or Enter to keep): ").strip()
            else:
                name = input("  Enter name for this person (or Enter to skip): ").strip()
            if name:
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
        SELECT id, name, sample_photo, encoding, created_at
        FROM people
        ORDER BY created_at DESC
    """)
    people = cur.fetchall()

    if not people:
        print("No known people yet. Run --faces first to detect faces.")
        return

    print(f"\n=== Known People: {len(people)} ===\n")

    for person_id, name, sample_photo, encoding_blob, created_at in people:
        print(f"{name or '(unnamed)'}: id={person_id}")
        print(f"  Sample: \"{sample_photo}\"")

        # Only prompt for unnamed, or all if allow_rename
        if name_people and (not name or allow_rename):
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
                else:
                    # Fallback to full photo
                    subprocess.Popen(["xdg-open", sample_photo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                subprocess.Popen(["xdg-open", sample_photo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if name:
                new_name = input(f"  Rename \"{name}\" (or Enter to keep): ").strip()
            else:
                new_name = input("  Enter name (or Enter to skip): ").strip()
            if new_name:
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
            capture_output=True, text=True, timeout=60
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
    """Get names of people in a photo."""
    # Try by path first
    cur = conn.execute("""
        SELECT DISTINCT p.name FROM photo_faces pf
        JOIN people p ON pf.person_id = p.id
        WHERE pf.photo_path = ? AND p.name IS NOT NULL AND p.name != ''
        ORDER BY p.name
    """, (photo_path,))
    names = [row[0] for row in cur.fetchall()]
    if names:
        return names

    # Fallback to hash lookup
    try:
        file_hash = compute_hash(Path(photo_path))
        cur = conn.execute("""
            SELECT DISTINCT p.name FROM photo_faces pf
            JOIN people p ON pf.person_id = p.id
            WHERE pf.photo_hash = ? AND p.name IS NOT NULL AND p.name != ''
            ORDER BY p.name
        """, (file_hash,))
        return [row[0] for row in cur.fetchall()]
    except Exception:
        return []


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

    output_dir = base_dir / "Organized"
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
                # Update photo_faces with new path
                conn.execute("UPDATE photo_faces SET photo_path = ? WHERE photo_path = ?", (str(dst), str(src)))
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
    parser.add_argument("--events", action="store_true", help="Cluster by date and suggest events")
    parser.add_argument("--organize", action="store_true", help="Move photos into event folders")
    parser.add_argument("--duplicates", action="store_true", help="Find duplicate images")
    parser.add_argument("--fix-orientation", action="store_true", help="Fix photo orientation from EXIF")
    parser.add_argument("--detect-orientation", action="store_true", help="Detect and fix orientation using face detection")
    parser.add_argument("--detect-orientation-llm", action="store_true", help="Detect and fix orientation using vision LLM")
    parser.add_argument("--detect-orientation-ml", action="store_true", help="Detect and fix orientation using ResNet ML model")
    parser.add_argument("--faces", action="store_true", help="Find and cluster faces")
    parser.add_argument("--people", action="store_true", help="List/name known people (no re-scan)")
    parser.add_argument("--name", action="store_true", help="Prompt to name (use with --faces or --people)")
    parser.add_argument("--rename", action="store_true", help="Also allow renaming already-named people")
    parser.add_argument("--limit", type=int, help="Process only N files")
    parser.add_argument("--min-age", type=int, default=300, help="Skip files modified within N seconds (default: 300)")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default: {MODEL})")
    args = parser.parse_args()

    MODEL = args.model

    conn = init_db()

    if args.stats:
        show_stats(conn)
        return

    if args.events:
        show_events(conn)
        return

    if args.organize:
        organize_by_events(conn, args.directory, args.dry_run)
        return

    if args.duplicates:
        find_duplicates(args.directory)
        return

    if args.fix_orientation:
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

    if args.detect_orientation:
        photos = find_photos(args.directory)
        image_exts = {".jpg", ".jpeg", ".png"}
        photos = [p for p in photos if p.suffix.lower() in image_exts]
        if args.limit:
            photos = photos[:args.limit]
        print(f"Detecting orientation in {len(photos)} images using face detection...")
        fixed = 0
        no_faces = 0
        for i, path in enumerate(photos, 1):
            if i % 10 == 0:
                print(f"  Processed {i}/{len(photos)}...")
            rotation = detect_orientation_from_faces(path)
            if rotation is None:
                no_faces += 1
                continue
            if rotation == 0:
                continue  # Already correct
            if args.dry_run:
                print(f"Would rotate {rotation}°: \"{path}\"")
                fixed += 1
            else:
                if rotate_image(path, rotation):
                    print(f"Rotated {rotation}°: \"{path}\"")
                    fixed += 1
        print(f"\n{'Would fix' if args.dry_run else 'Fixed'} {fixed} photos ({no_faces} had no detectable faces)")
        return

    if args.detect_orientation_llm:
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

    if args.detect_orientation_ml:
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

    if args.people:
        list_people(conn, args.name, args.rename)
        return

    if args.faces:
        find_faces(conn, args.directory, args.name)
        return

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


if __name__ == "__main__":
    main()
