"""
setup_dataset.py
----------------
Processes the Kaggle YOLO vehicle dataset into our train/val structure.

Kaggle dataset: nadinpethiyagoda/vehicle-dataset-for-yolo
Structure inside zip:
  vehicle dataset/
    classes.txt          ← class_id → class_name
    train/
      images/  *.jpg
      labels/  *.txt     ← YOLO format: "class_id cx cy w h" per line

Classes used   : Car, Bus, Truck, Motorbike → Bike
Classes IGNORED: Van, Threewheel

For the "None" class we use icrawler (Bing) to scrape outdoor/scene images.

Usage
-----
  .venv/bin/python scripts/data/setup_dataset.py
  (vehicle-dataset-for-yolo.zip should be placed in the project root)
"""

import os, sys, re, shutil, random, zipfile, io
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.project_paths import PROCESSED_DATA_DIR, PROJECT_ROOT

SEED       = 42
VAL_SPLIT  = 0.20
N_NONE_TRAIN = 500
N_NONE_VAL   = 120
random.seed(SEED)

PROJECT_DIR = PROJECT_ROOT
DATA_ROOT   = PROCESSED_DATA_DIR
TRAIN_DIR   = DATA_ROOT / "train"
VAL_DIR     = DATA_ROOT / "val"
ZIP_PATH    = PROJECT_DIR / "vehicle-dataset-for-yolo.zip"

# How Kaggle class names map to our required folder names
CLASS_MAP = {
    "Car":       "Car",
    "Bus":       "Bus",
    "Truck":     "Truck",
    "Motorbike": "Bike",
    # Van and Threewheel are intentionally absent → skipped
}

# ──────────────────────────────────────────────────────────────────────────────

def ensure_dirs():
    for split_dir in [TRAIN_DIR, VAL_DIR]:
        for cls in list(CLASS_MAP.values()) + ["None"]:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)


def install_if_missing(pkg):
    import importlib, subprocess
    try:
        importlib.import_module(pkg.replace("-","_"))
    except ImportError:
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


# ──────────────────────────────────────────────────────────────────────────────
# Parse zip contents (YOLO format)
# ──────────────────────────────────────────────────────────────────────────────

def read_classes_txt(zf: zipfile.ZipFile) -> dict:
    """Return {class_id (int): class_name_titlecase} from classes.txt inside the zip."""
    for name in zf.namelist():
        if name.endswith("classes.txt"):
            content = zf.read(name).decode("utf-8")
            mapping = {}
            for i, line in enumerate(content.strip().splitlines()):
                # Normalise to Title Case so lookups against CLASS_MAP work
                mapping[i] = line.strip().title()
            print("  Classes in dataset (title-cased):")
            for idx, cls in mapping.items():
                print(f"    {idx}: {cls}")
            return mapping
    raise FileNotFoundError("classes.txt not found in zip!")


CLASS_PREFIX_MAP = {
    # label filename prefixes → our class folder name
    "car":          "Car",
    "bus":          "Bus",
    "truck":        "Truck",
    "motorbike":    "Bike",
    "srilankamotorbike": "Bike",
    "srilankatruck":    "Truck",
    "srilankalorry":    "Truck",
    "lorry":        "Truck",
    "srilankavan":  None,   # Van → skip
    "van":          None,
    "indianvan":    None,
    "threewheel":   None,
}


def dominant_class(label_bytes: bytes) -> int | None:
    """Return the most-frequent class_id in a YOLO label file, or None."""
    counts = Counter()
    for line in label_bytes.decode("utf-8").strip().splitlines():
        parts = line.strip().split()
        if parts:
            try:
                counts[int(parts[0])] += 1
            except ValueError:
                pass
    return counts.most_common(1)[0][0] if counts else None


def _our_class_from_label(label_path: str, cls_id: int, id2cls: dict) -> str | None:
    """
    Determine our class folder name for an image.
    Strategy 1: use YOLO class_id → classes.txt → CLASS_MAP.
    Strategy 2 (fallback): infer from the label filename prefix.
    """
    # Strategy 1: class_id lookup
    kaggle_cls = id2cls.get(cls_id, "")
    our_cls = CLASS_MAP.get(kaggle_cls)
    if our_cls is not None:
        return our_cls

    # Strategy 2: filename prefix (handles case where classes.txt mapping fails)
    stem_lower = Path(label_path).stem.lower()
    for prefix, mapped in CLASS_PREFIX_MAP.items():
        if stem_lower.startswith(prefix):
            return mapped  # may be None (skip Van/Threewheel)

    return None  # unknown → skip


def process_vehicle_classes(zf: zipfile.ZipFile, id2cls: dict):
    """
    Walk all images, find matching label file, assign a class and copy to
    datasets/processed/data/train/ or datasets/processed/data/val/.
    """
    # Build lookup: stem → label_path inside zip
    label_map: dict[str, str] = {}
    for name in zf.namelist():
        if "/labels/" in name and name.endswith(".txt"):
            stem = Path(name).stem
            label_map[stem] = name

    print(f"  Label map size: {len(label_map)} entries")

    # Process images
    per_class: dict[str, list[str]] = {v: [] for v in CLASS_MAP.values()}
    skipped = 0

    for name in zf.namelist():
        if "/images/" not in name:
            continue
        suffix = Path(name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            continue

        stem = Path(name).stem
        label_path = label_map.get(stem)
        if label_path is None:
            skipped += 1
            continue

        label_bytes = zf.read(label_path)
        cls_id = dominant_class(label_bytes)
        if cls_id is None:
            skipped += 1
            continue

        our_cls = _our_class_from_label(label_path, cls_id, id2cls)
        if our_cls is None:
            continue  # skip Van, Threewheel, unknowns

        per_class[our_cls].append(name)

    print(f"  Images skipped (no matching label): {skipped}")
    print(f"  Class distribution before split: " +
          ", ".join(f"{k}={len(v)}" for k, v in per_class.items()))

    # Shuffle, split, copy
    for our_cls, paths in per_class.items():
        random.shuffle(paths)
        n_val   = max(1, int(len(paths) * VAL_SPLIT))
        n_train = len(paths) - n_val
        val_paths   = paths[:n_val]
        train_paths = paths[n_val:]

        print(f"  {our_cls:8s}: {n_train} train, {n_val} val  (total {len(paths)})")

        for i, zpath in enumerate(train_paths):
            ext = Path(zpath).suffix.lower()
            dst = TRAIN_DIR / our_cls / f"{our_cls}_{i:04d}{ext}"
            img_bytes = zf.read(zpath)
            dst.write_bytes(img_bytes)

        for i, zpath in enumerate(val_paths):
            ext = Path(zpath).suffix.lower()
            dst = VAL_DIR / our_cls / f"{our_cls}_{i:04d}{ext}"
            img_bytes = zf.read(zpath)
            dst.write_bytes(img_bytes)


# ──────────────────────────────────────────────────────────────────────────────
# None class via icrawler (Bing)
# ──────────────────────────────────────────────────────────────────────────────

NONE_QUERIES = [
    "empty street no cars",
    "indoor living room",
    "forest trail nature",
    "city park pedestrian",
    "countryside field landscape",
    "building architecture exterior",
    "beach ocean scenery",
    "desert road no vehicle",
]


def download_none_class():
    install_if_missing("icrawler")
    from icrawler.builtin import BingImageCrawler

    total   = N_NONE_TRAIN + N_NONE_VAL
    per_q   = max(1, total // len(NONE_QUERIES) + 15)
    tmp_dir = PROJECT_DIR / "_none_tmp"
    tmp_dir.mkdir(exist_ok=True)

    print(f"\n  Downloading ~{total} 'None' images via Bing ...")
    for query in NONE_QUERIES:
        q_dir = tmp_dir / re.sub(r"\W+", "_", query)
        q_dir.mkdir(exist_ok=True)
        try:
            crawler = BingImageCrawler(
                storage={"root_dir": str(q_dir)},
                feeder_threads=1, parser_threads=1, downloader_threads=4,
            )
            crawler.crawl(keyword=query, max_num=per_q, min_size=(64, 64))
        except Exception as e:
            print(f"    WARNING: '{query}' failed: {e}")

    all_imgs = [p for p in tmp_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    random.shuffle(all_imgs)
    print(f"  Collected {len(all_imgs)} None images.")

    train_imgs = all_imgs[:N_NONE_TRAIN]
    val_imgs   = all_imgs[N_NONE_TRAIN:N_NONE_TRAIN + N_NONE_VAL]

    for i, src in enumerate(train_imgs):
        shutil.copy2(src, TRAIN_DIR / "None" / f"None_{i:04d}{src.suffix.lower()}")
    for i, src in enumerate(val_imgs):
        shutil.copy2(src, VAL_DIR / "None" / f"None_{i:04d}{src.suffix.lower()}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  None class: {len(train_imgs)} train, {len(val_imgs)} val")


# ──────────────────────────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "=" * 60)
    print("Dataset summary:")
    total = 0
    for split in ["train", "val"]:
        print(f"\n  {split}/")
        for cls in sorted(os.listdir(DATA_ROOT / split)):
            n = len(list((DATA_ROOT / split / cls).glob("*.*")))
            total += n
            bar = "▓" * (n // 10)
            print(f"    {cls:8s}: {n:4d}  {bar}")
    print(f"\n  Total: {total} images")


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not ZIP_PATH.exists():
        print(f"ERROR: {ZIP_PATH} not found. Download from Kaggle first.")
        sys.exit(1)

    print("Setting up directories ...")
    ensure_dirs()

    print(f"\nOpening {ZIP_PATH.name} ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        id2cls = read_classes_txt(zf)
        print("\nProcessing vehicle images ...")
        process_vehicle_classes(zf, id2cls)

    download_none_class()
    print_summary()
    print(f"\nDataset ready in {DATA_ROOT}")
