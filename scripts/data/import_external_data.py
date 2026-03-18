"""
import_external_data.py
-----------------------
Imports the locally downloaded external datasets into the assignment layout:

  datasets/processed/data/
    train/Bus  train/Truck  train/Car  train/Bike  train/None
    val/Bus    val/Truck    val/Car    val/Bike    val/None

Supported sources in this repository:
- datasets/external/cars/Cars Dataset/{train,test}/... -> Car
- datasets/external/motorbike/*                        -> Bike
- datasets/external/bus_and_truck/images/images + df.csv -> Bus / Truck crops

This script appends files into the existing processed data tree and avoids overwriting
previously prepared samples by continuing each class counter from the current
maximum filename index.
"""

from __future__ import annotations

import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.project_paths import EXTERNAL_DATASETS_DIR, PROCESSED_DATA_DIR


SEED = 42
random.seed(SEED)

DATA_ROOT = PROCESSED_DATA_DIR
CLASSES = ("Bus", "Truck", "Car", "Bike", "None")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

CARS_ROOT = EXTERNAL_DATASETS_DIR / "cars" / "Cars Dataset"
MOTORBIKE_ROOT = EXTERNAL_DATASETS_DIR / "motorbike"
BUS_TRUCK_ROOT = EXTERNAL_DATASETS_DIR / "bus_and_truck"
BUS_TRUCK_IMAGES = BUS_TRUCK_ROOT / "images" / "images"
BUS_TRUCK_CSV = BUS_TRUCK_ROOT / "df.csv"

TRAIN_SPLIT = 0.8
BUS_TRUCK_MIN_SIDE = 48
BUS_TRUCK_CONTEXT = 0.08


def ensure_dirs() -> None:
    for split in ("train", "val"):
        for cls in CLASSES:
            (DATA_ROOT / split / cls).mkdir(parents=True, exist_ok=True)


def next_index(split: str, cls: str) -> int:
    folder = DATA_ROOT / split / cls
    max_idx = -1
    for path in folder.glob(f"{cls}_*"):
        stem = path.stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        try:
            max_idx = max(max_idx, int(parts[-1]))
        except ValueError:
            continue
    return max_idx + 1


def build_counters() -> dict[str, dict[str, int]]:
    return {
        "train": {cls: next_index("train", cls) for cls in CLASSES},
        "val": {cls: next_index("val", cls) for cls in CLASSES},
    }


def save_copy(src: Path, split: str, cls: str, counters: dict[str, dict[str, int]]) -> Path:
    ext = src.suffix.lower()
    if ext not in IMAGE_EXTS:
        ext = ".jpg"
    out = DATA_ROOT / split / cls / f"{cls}_{counters[split][cls]:05d}{ext}"
    shutil.copy2(src, out)
    counters[split][cls] += 1
    return out


def save_crop(
    image: Image.Image,
    box: tuple[int, int, int, int],
    split: str,
    cls: str,
    counters: dict[str, dict[str, int]],
) -> Path:
    out = DATA_ROOT / split / cls / f"{cls}_{counters[split][cls]:05d}.jpg"
    image.crop(box).save(out, quality=95)
    counters[split][cls] += 1
    return out


def split_name_from_key(key: str) -> str:
    rng = random.Random(f"{SEED}:{key}")
    return "train" if rng.random() < TRAIN_SPLIT else "val"


def import_cars(counters: dict[str, dict[str, int]]) -> int:
    imported = 0
    if not CARS_ROOT.exists():
        return imported

    split_map = {"train": "train", "test": "val"}
    for source_split, target_split in split_map.items():
        split_dir = CARS_ROOT / source_split
        if not split_dir.exists():
            continue
        for img_path in split_dir.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                save_copy(img_path, target_split, "Car", counters)
                imported += 1
    return imported


def import_motorbike(counters: dict[str, dict[str, int]]) -> int:
    imported = 0
    if not MOTORBIKE_ROOT.exists():
        return imported

    files = sorted(
        p for p in MOTORBIKE_ROOT.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for img_path in files:
        split = split_name_from_key(img_path.name)
        save_copy(img_path, split, "Bike", counters)
        imported += 1
    return imported


def clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(1, min(x2, width))
    y2 = max(1, min(y2, height))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def add_context(box: tuple[int, int, int, int], width: int, height: int, ratio: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * ratio)
    pad_y = int((y2 - y1) * ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def import_bus_truck(counters: dict[str, dict[str, int]]) -> dict[str, int]:
    imported = {"Bus": 0, "Truck": 0}
    if not BUS_TRUCK_CSV.exists() or not BUS_TRUCK_IMAGES.exists():
        return imported

    rows_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    with BUS_TRUCK_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Confidence") != "1":
                continue
            label = (row.get("LabelName") or "").strip()
            if label not in {"Bus", "Truck"}:
                continue
            rows_by_image[row["ImageID"]].append(row)

    for image_id, rows in rows_by_image.items():
        image_path = BUS_TRUCK_IMAGES / f"{image_id}.jpg"
        if not image_path.exists():
            continue

        split = split_name_from_key(image_id)
        try:
            with Image.open(image_path) as raw_image:
                image = raw_image.convert("RGB")
                width, height = image.size
                for idx, row in enumerate(rows):
                    cls = row["LabelName"].strip()
                    x1 = int(float(row["XMin"]) * width)
                    x2 = int(float(row["XMax"]) * width)
                    y1 = int(float(row["YMin"]) * height)
                    y2 = int(float(row["YMax"]) * height)
                    box = clamp_box(x1, y1, x2, y2, width, height)
                    if box is None:
                        continue
                    if min(box[2] - box[0], box[3] - box[1]) < BUS_TRUCK_MIN_SIDE:
                        continue
                    crop_box = add_context(box, width, height, BUS_TRUCK_CONTEXT)
                    save_crop(image, crop_box, split, cls, counters)
                    imported[cls] += 1
        except Exception:
            continue

    return imported


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def print_summary() -> None:
    print("\nDataset totals after import:")
    for split in ("train", "val"):
        counts = {cls: count_images(DATA_ROOT / split / cls) for cls in CLASSES}
        summary = ", ".join(f"{cls}={counts[cls]}" for cls in CLASSES)
        print(f"  {split}: {summary}")


def main() -> None:
    ensure_dirs()
    counters = build_counters()

    print(f"Importing external datasets into {DATA_ROOT} ...")
    car_count = import_cars(counters)
    bike_count = import_motorbike(counters)
    bus_truck_counts = import_bus_truck(counters)

    print(f"  Imported cars: {car_count}")
    print(f"  Imported motorbikes: {bike_count}")
    print(f"  Imported bus crops: {bus_truck_counts['Bus']}")
    print(f"  Imported truck crops: {bus_truck_counts['Truck']}")
    print_summary()


if __name__ == "__main__":
    main()
