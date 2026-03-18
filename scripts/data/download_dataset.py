"""
download_dataset.py
-------------------
Downloads vehicle images using the Open Images v7 CSV metadata files
(which fiftyone already cached on disk) + direct HTTP downloads.

No MongoDB / fiftyone Dataset object needed.

Class mapping
-------------
  0 Bus | 1 Truck | 2 Car | 3 Bike | 4 None

Output
------
  datasets/processed/data/
    train/Bus/  train/Truck/  train/Car/  train/Bike/  train/None/
    val/Bus/    val/Truck/    val/Car/    val/Bike/    val/None/
"""

import csv
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.project_paths import PROCESSED_DATA_DIR

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)

# Samples to write into our processed dataset folder (after filtering)
N_TRAIN = 500      # per vehicle class
N_VAL   = 120      # per vehicle class
N_NONE_TRAIN = 500
N_NONE_VAL   = 120

WORKERS = 8        # parallel download threads
TIMEOUT = 15       # seconds per image request

# Open Images label names (as they appear in the CSV)
OI_LABEL = {
    "Bus":   "/m/01bjv",   # Open Images machine ID for Bus
    "Truck": "/m/07r04",   # Truck
    "Car":   "/m/0k4j",    # Car
    "Bike":  "/m/0199g",   # Bicycle
    "None":  None,         # special handling
}

# Paths where fiftyone cached the metadata CSVs
FO_ROOT   = Path.home() / "fiftyone" / "open-images-v7"
TRAIN_CSV = FO_ROOT / "train"      / "metadata" / "image_ids.csv"
VAL_CSV   = FO_ROOT / "validation" / "metadata" / "image_ids.csv"
TRAIN_CLS = FO_ROOT / "train"      / "labels"   / "classifications.csv"
VAL_CLS   = FO_ROOT / "validation" / "labels"   / "classifications.csv"
TRAIN_IMG = FO_ROOT / "train"      / "data"
VAL_IMG   = FO_ROOT / "validation" / "data"
CLASSES_CSV = FO_ROOT / "train"    / "metadata" / "classes.csv"

DATA_ROOT = PROCESSED_DATA_DIR

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_dirs():
    for split in ["train", "val"]:
        for cls in ["Bus", "Truck", "Car", "Bike", "None"]:
            (DATA_ROOT / split / cls).mkdir(parents=True, exist_ok=True)


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://",  HTTPAdapter(max_retries=retry))
    return s


def load_label_map() -> dict:
    """Returns {machine_id: human_label} from classes.csv."""
    mapping = {}
    if not CLASSES_CSV.exists():
        print(f"  WARNING: classes.csv not found at {CLASSES_CSV}")
        return mapping
    with open(CLASSES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                mapping[row[0].strip()] = row[1].strip()
    return mapping


def load_image_id_to_url(csv_path: Path) -> dict:
    """Returns {image_id: url} from image_ids.csv.
    Prefers Thumbnail300KURL (~640x480) over OriginalURL for faster downloads.
    """
    id2url = {}
    if not csv_path.exists():
        return id2url
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id    = (row.get("ImageID") or "").strip()
            thumb_url = (row.get("Thumbnail300KURL") or "").strip()
            orig_url  = (row.get("OriginalURL") or "").strip()
            url = thumb_url if thumb_url else orig_url
            if img_id and url:
                id2url[img_id] = url
    return id2url


def load_class_image_ids(cls_csv: Path, target_mid: str) -> list:
    """
    Returns list of ImageIDs that have a positive label for the given
    machine ID (Confidence == 1 means positive label).
    """
    ids = []
    if not cls_csv.exists():
        return ids
    with open(cls_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid  = row.get("LabelName", "").strip()
            conf = row.get("Confidence", "0").strip()
            if mid == target_mid and conf == "1":
                ids.append(row.get("ImageID", "").strip())
    return ids


def copy_or_download(img_id: str, url: str, dest: Path,
                     cache_dir: Path, session: requests.Session) -> bool:
    """Try to copy from fiftyone cache first, else download from URL."""
    # Try cache
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        cached = cache_dir / f"{img_id}{ext}"
        if cached.exists():
            shutil.copy2(cached, dest)
            return True

    # Download
    try:
        resp = session.get(url, timeout=TIMEOUT, stream=True)
        resp.raise_for_status()
        ext = Path(urlparse(url).path).suffix.lower() or ".jpg"
        dest_with_ext = dest.with_suffix(ext)
        with open(dest_with_ext, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        return True
    except Exception:
        return False


def gather_and_copy(class_name: str, target_mid: str,
                    n_train: int, n_val: int):
    """Download/copy n_train + n_val images for one vehicle class."""
    print(f"\n{'='*60}")
    print(f"  Class: {class_name}  (OI ID: {target_mid})")

    session = make_session()

    # Load metadata
    train_id2url = load_image_id_to_url(TRAIN_CSV)
    val_id2url   = load_image_id_to_url(VAL_CSV)

    # IDs with positive label
    train_ids = load_class_image_ids(TRAIN_CLS, target_mid)
    val_ids   = load_class_image_ids(VAL_CLS,   target_mid)

    print(f"  Found {len(train_ids)} train / {len(val_ids)} val images in OI")

    random.shuffle(train_ids)
    random.shuffle(val_ids)

    def run_split(ids, id2url, cache_dir, split_dir, n, split_name):
        dest_dir  = split_dir / class_name
        done, fail = 0, 0
        chosen = ids[:n + 50]   # grab extras in case some fail

        def _worker(i, img_id):
            url  = id2url.get(img_id, "")
            dest = dest_dir / f"{class_name}_{i:04d}"
            if copy_or_download(img_id, url, dest, cache_dir, session):
                return True
            return False

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(_worker, i, iid): iid
                       for i, iid in enumerate(chosen)}
            for fut in as_completed(futures):
                if done >= n:
                    break
                if fut.result():
                    done += 1
                else:
                    fail += 1

        print(f"    [{split_name}] copied/downloaded {done}, failed {fail}")
        return done

    run_split(train_ids, train_id2url, TRAIN_IMG,
              DATA_ROOT / "train", n_train, "train")
    run_split(val_ids,   val_id2url,   VAL_IMG,
              DATA_ROOT / "val",   n_val,   "val")


# ──────────────────────────────────────────────────────────────────────────────
# None class: download street-scene images with NO vehicle labels
# ──────────────────────────────────────────────────────────────────────────────

NONE_SEARCH_MIDS = {
    "/m/01d74z",  # Night
    "/m/06bvp",   # Street
    "/m/0cgh4",   # Building
    "/m/015p6",   # Mountain
    "/m/07yv9",   # Vehicle (negative – we EXCLUDE these)
}

VEHICLE_MIDS = set(OI_LABEL[c] for c in ["Bus", "Truck", "Car", "Bike"])

# Use  "outdoor" and "sky" / "building" to pick None images
NONE_POSITIVE_MIDS = {"/m/0cgh4", "/m/01d74z", "/m/015p6", "/m/06bvp"}


def gather_none_class(n_train: int, n_val: int):
    print(f"\n{'='*60}")
    print("  Class: None  (no vehicles)")

    session = make_session()
    train_id2url = load_image_id_to_url(TRAIN_CSV)
    val_id2url   = load_image_id_to_url(VAL_CSV)

    def get_none_ids(cls_csv: Path, id2url: dict, n: int) -> list:
        # Build set of image IDs that have a vehicle label
        vehicle_ids = set()
        with open(cls_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mid  = row.get("LabelName", "").strip()
                conf = row.get("Confidence", "0").strip()
                if mid in VEHICLE_MIDS and conf == "1":
                    vehicle_ids.add(row.get("ImageID", "").strip())

        # Pick IDs that appear in the id2url dict but NOT in vehicle_ids
        candidates = [iid for iid in id2url if iid not in vehicle_ids]
        random.shuffle(candidates)
        return candidates[:n + 200]

    if not TRAIN_CLS.exists():
        print("  classifications.csv not found – skipping None class")
        return

    train_none_ids = get_none_ids(TRAIN_CLS, train_id2url, n_train)
    val_none_ids   = get_none_ids(VAL_CLS,   val_id2url,   n_val)

    def _worker(args):
        i, img_id, id2url, cache_dir, dest_dir = args
        url  = id2url.get(img_id, "")
        dest = dest_dir / f"None_{i:04d}"
        return copy_or_download(img_id, url, dest, cache_dir, session)

    for split_name, ids, id2url, cache_dir, n in [
        ("train", train_none_ids, train_id2url, TRAIN_IMG, n_train),
        ("val",   val_none_ids,   val_id2url,   VAL_IMG,   n_val),
    ]:
        dest_dir = DATA_ROOT / split_name / "None"
        done, fail = 0, 0
        args_list = [(i, iid, id2url, cache_dir, dest_dir)
                     for i, iid in enumerate(ids)]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for ok in ex.map(_worker, args_list):
                if done >= n:
                    break
                if ok:
                    done += 1
                else:
                    fail += 1
        print(f"    [{split_name}] None class: copied {done}, failed {fail}")


# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "="*60)
    print("Dataset summary:")
    total = 0
    for split in ["train", "val"]:
        print(f"\n  {split}/")
        for cls in sorted(os.listdir(DATA_ROOT / split)):
            n = len(list((DATA_ROOT / split / cls).glob("*.*")))
            total += n
            print(f"    {cls:8s}: {n:4d} images")
    print(f"\n  Total: {total} images")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def check_csvs():
    missing = []
    for p in [TRAIN_CSV, VAL_CSV, TRAIN_CLS, VAL_CLS]:
        if not p.exists():
            missing.append(str(p))
    if missing:
        print("Missing CSVs (these were cached by fiftyone earlier):")
        for m in missing:
            print(f"  {m}")
        print("\nPlease run the original download_dataset.py once to let")
        print("fiftyone download the metadata, or download the CSVs manually.")
        sys.exit(1)


if __name__ == "__main__":
    print("Checking cached metadata CSVs ...")
    check_csvs()

    print("Setting up output directories ...")
    ensure_dirs()

    for cls_name, mid in OI_LABEL.items():
        if cls_name == "None":
            continue
        gather_and_copy(cls_name, mid, N_TRAIN, N_VAL)

    gather_none_class(N_NONE_TRAIN, N_NONE_VAL)
    print_summary()
    print(f"\nDone! Images are in {DATA_ROOT}")
