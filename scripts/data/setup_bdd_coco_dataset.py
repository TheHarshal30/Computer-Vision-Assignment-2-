"""
setup_bdd_coco_dataset.py
-------------------------
Builds the assignment dataset from locally downloaded BDD100K data and,
optionally, COCO annotations.

Output layout:
  datasets/processed/data/
    train/Bus  train/Truck  train/Car  train/Bike  train/None
    val/Bus    val/Truck    val/Car    val/Bike    val/None

Recommended usage:
  ./.venv/bin/python setup_bdd_coco_dataset.py \
      --bdd-images-train /path/to/bdd100k/images/100k/train \
      --bdd-images-val /path/to/bdd100k/images/100k/val \
      --bdd-labels-train /path/to/bdd100k_labels_images_train.json \
      --bdd-labels-val /path/to/bdd100k_labels_images_val.json \
      --overwrite

Optional COCO augmentation:
  ./.venv/bin/python setup_bdd_coco_dataset.py \
      ...BDD args... \
      --coco-train-images /path/to/train2017 \
      --coco-val-images /path/to/val2017 \
      --coco-train-annotations /path/to/instances_train2017.json \
      --coco-val-annotations /path/to/instances_val2017.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.project_paths import PROCESSED_DATA_DIR


SEED = 42
random.seed(SEED)

DATA_ROOT = PROCESSED_DATA_DIR
SPLITS = ("train", "val")
CLASSES = ("Bus", "Truck", "Car", "Bike", "None")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

TARGETS = {
    "train": {"Bus": 1200, "Truck": 1200, "Car": 1500, "Bike": 1200, "None": 2000},
    "val": {"Bus": 240, "Truck": 240, "Car": 300, "Bike": 240, "None": 400},
}

BDD_TO_CLASS = {
    "bus": "Bus",
    "truck": "Truck",
    "car": "Car",
    "bicycle": "Bike",
    "motorcycle": "Bike",
}

COCO_TO_CLASS = {
    "bus": "Bus",
    "truck": "Truck",
    "car": "Car",
    "bicycle": "Bike",
    "motorcycle": "Bike",
}

VEHICLE_CLASSES = {"Bus", "Truck", "Car", "Bike"}
STRICT_VEHICLE_CLASSES = {"Bus", "Truck"}
MODERATE_VEHICLE_CLASSES = {"Car", "Bike"}

CLASS_MIN_BOX_SIZE = {
    "Bus": 60,
    "Truck": 60,
    "Car": 48,
    "Bike": 40,
}

CLASS_CONTEXT_RATIO = {
    "Bus": 0.08,
    "Truck": 0.08,
    "Car": 0.08,
    "Bike": 0.10,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BDD100K/COCO dataset for the assignment.")
    parser.add_argument("--bdd-images-train", type=Path)
    parser.add_argument("--bdd-images-val", type=Path)
    parser.add_argument("--bdd-labels-train", type=Path)
    parser.add_argument("--bdd-labels-val", type=Path)
    parser.add_argument("--coco-train-images", type=Path)
    parser.add_argument("--coco-val-images", type=Path)
    parser.add_argument("--coco-train-annotations", type=Path)
    parser.add_argument("--coco-val-annotations", type=Path)
    parser.add_argument("--coco-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-box-size", type=int, default=32)
    parser.add_argument("--context-ratio", type=float, default=0.12)
    parser.add_argument("--none-crops-per-image", type=int, default=2)
    return parser.parse_args()


def ensure_clean_dirs(overwrite: bool) -> None:
    if overwrite and DATA_ROOT.exists():
        shutil.rmtree(DATA_ROOT)

    for split in SPLITS:
        for cls in CLASSES:
            (DATA_ROOT / split / cls).mkdir(parents=True, exist_ok=True)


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


def boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def intersection_over_union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def should_skip_bdd_label(category: str, label: dict, box: tuple[int, int, int, int], all_boxes: list[tuple[str, tuple[int, int, int, int]]]) -> bool:
    attrs = label.get("attributes") or {}
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    min_side = CLASS_MIN_BOX_SIZE.get(category, 32)

    if box_w < min_side or box_h < min_side:
        return True

    if category in STRICT_VEHICLE_CLASSES and (attrs.get("occluded") or attrs.get("truncated")):
        return True

    overlap_count = 0
    for other_category, other_box in all_boxes:
        if other_box == box:
            continue
        if other_category not in VEHICLE_CLASSES:
            continue
        if intersection_over_union(box, other_box) > 0.20:
            overlap_count += 1

    if category in STRICT_VEHICLE_CLASSES and overlap_count > 0:
        return True

    if category in MODERATE_VEHICLE_CLASSES and attrs.get("truncated"):
        return True

    if category == "Car" and overlap_count > 1:
        return True

    if category == "Bike" and attrs.get("occluded"):
        return True

    if category == "Bike" and overlap_count > 0:
        return True

    return False


def load_bdd_annotations(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_coco_annotations(path: Path) -> tuple[dict[int, str], dict[int, list[dict]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    category_map = {item["id"]: item["name"] for item in data["categories"]}
    images = {item["id"]: item["file_name"] for item in data["images"]}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    return {img_id: images[img_id] for img_id in images}, {
        img_id: anns_by_image.get(img_id, []) for img_id in images
    }, category_map


def save_crop(image: Image.Image, box: tuple[int, int, int, int], out_path: Path) -> None:
    image.crop(box).save(out_path, quality=95)


def candidate_none_boxes(
    width: int,
    height: int,
    occupied: list[tuple[int, int, int, int]],
    tries: int,
    min_side: int,
) -> list[tuple[int, int, int, int]]:
    boxes = []
    for _ in range(tries):
        side = random.randint(min_side, max(min_side, min(width, height) // 2))
        x1 = random.randint(0, max(0, width - side))
        y1 = random.randint(0, max(0, height - side))
        box = (x1, y1, x1 + side, y1 + side)
        if all(not boxes_intersect(box, other) for other in occupied):
            boxes.append(box)
    return boxes


def process_bdd_split(
    split: str,
    images_dir: Path,
    labels_path: Path,
    min_box_size: int,
    context_ratio: float,
    none_crops_per_image: int,
    counters: dict[str, dict[str, int]],
) -> None:
    annotations = load_bdd_annotations(labels_path)
    print(f"BDD {split}: loaded {len(annotations)} image annotations")

    for item in annotations:
        if all(counters[split][cls] >= TARGETS[split][cls] for cls in CLASSES):
            break

        image_path = images_dir / item["name"]
        if not image_path.exists():
            continue

        try:
            with Image.open(image_path) as raw_image:
                image = raw_image.convert("RGB")
                width, height = image.size
                labels = item.get("labels") or []
                raw_vehicle_boxes = []
                for label in labels:
                    category = BDD_TO_CLASS.get(label.get("category", ""))
                    box2d = label.get("box2d")
                    if category is None or not box2d:
                        continue

                    box = clamp_box(
                        int(box2d["x1"]),
                        int(box2d["y1"]),
                        int(box2d["x2"]),
                        int(box2d["y2"]),
                        width,
                        height,
                    )
                    if box is None:
                        continue
                    raw_vehicle_boxes.append((category, box, label))

                mapped_boxes = []
                all_boxes = [(category, box) for category, box, _ in raw_vehicle_boxes]
                for category, box, label in raw_vehicle_boxes:
                    if (box[2] - box[0]) < min_box_size or (box[3] - box[1]) < min_box_size:
                        continue
                    if should_skip_bdd_label(category, label, box, all_boxes):
                        continue
                    mapped_boxes.append((category, box))

                if not mapped_boxes and counters[split]["None"] >= TARGETS[split]["None"]:
                    continue

                occupied = []
                for category, box in mapped_boxes:
                    if counters[split][category] >= TARGETS[split][category]:
                        occupied.append(box)
                        continue
                    crop_box = add_context(
                        box,
                        width,
                        height,
                        CLASS_CONTEXT_RATIO.get(category, context_ratio),
                    )
                    out_path = DATA_ROOT / split / category / f"{category}_{counters[split][category]:05d}.jpg"
                    save_crop(image, crop_box, out_path)
                    counters[split][category] += 1
                    occupied.append(crop_box)

                if counters[split]["None"] < TARGETS[split]["None"]:
                    trials = max(8, none_crops_per_image * 6)
                    for box in candidate_none_boxes(width, height, occupied, trials, min_box_size):
                        out_path = DATA_ROOT / split / "None" / f"None_{counters[split]['None']:05d}.jpg"
                        save_crop(image, box, out_path)
                        counters[split]["None"] += 1
                        if counters[split]["None"] >= TARGETS[split]["None"]:
                            break
        except Exception:
            continue


def process_coco_split(
    split: str,
    images_dir: Path | None,
    annotations_path: Path | None,
    min_box_size: int,
    context_ratio: float,
    counters: dict[str, dict[str, int]],
) -> None:
    if not images_dir or not annotations_path:
        return

    image_map, anns_by_image, category_map = load_coco_annotations(annotations_path)
    print(f"COCO {split}: loaded {len(image_map)} images")

    for image_id, file_name in image_map.items():
        if all(counters[split][cls] >= TARGETS[split][cls] for cls in CLASSES):
            break

        anns = anns_by_image.get(image_id, [])
        relevant = []
        occupied = []
        for ann in anns:
            if ann.get("iscrowd"):
                continue
            coco_name = category_map.get(ann["category_id"], "")
            category = COCO_TO_CLASS.get(coco_name)
            if category is None:
                continue
            x, y, w, h = ann["bbox"]
            if w < min_box_size or h < min_box_size:
                continue
            box = (int(x), int(y), int(x + w), int(y + h))
            relevant.append((category, box))
            occupied.append(box)

        if not relevant and counters[split]["None"] >= TARGETS[split]["None"]:
            continue

        image_path = images_dir / file_name
        if not image_path.exists():
            continue

        try:
            with Image.open(image_path) as raw_image:
                image = raw_image.convert("RGB")
                width, height = image.size
                for category, box in relevant:
                    if counters[split][category] >= TARGETS[split][category]:
                        continue
                    clamped = clamp_box(*box, width, height)
                    if clamped is None:
                        continue
                    crop_box = add_context(clamped, width, height, context_ratio)
                    out_path = DATA_ROOT / split / category / f"{category}_{counters[split][category]:05d}.jpg"
                    save_crop(image, crop_box, out_path)
                    counters[split][category] += 1

                if counters[split]["None"] < TARGETS[split]["None"]:
                    for box in candidate_none_boxes(width, height, occupied, 12, min_box_size):
                        out_path = DATA_ROOT / split / "None" / f"None_{counters[split]['None']:05d}.jpg"
                        save_crop(image, box, out_path)
                        counters[split]["None"] += 1
                        if counters[split]["None"] >= TARGETS[split]["None"]:
                            break
        except Exception:
            continue


def print_summary() -> None:
    print("\nDataset summary")
    total = 0
    for split in SPLITS:
        print(f"\n{split}/")
        for cls in CLASSES:
            count = len(list((DATA_ROOT / split / cls).glob("*.*")))
            total += count
            print(f"  {cls:5s}: {count}")
    print(f"\nTotal: {total}")


def validate_args(args: argparse.Namespace) -> None:
    coco_args = [
        args.coco_train_images,
        args.coco_val_images,
        args.coco_train_annotations,
        args.coco_val_annotations,
    ]
    provided = [path is not None for path in coco_args]
    if any(provided) and not all(provided):
        raise ValueError("Provide all four COCO args together, or none of them.")
    if all(provided):
        missing = [str(path) for path in coco_args if path is not None and not path.exists()]
        if missing:
            raise FileNotFoundError("Missing COCO paths:\n" + "\n".join(missing))
    elif args.coco_only:
        raise ValueError("`--coco-only` requires all four COCO args.")

    if not args.coco_only:
        required = [
            args.bdd_images_train,
            args.bdd_images_val,
            args.bdd_labels_train,
            args.bdd_labels_val,
        ]
        missing = [str(path) for path in required if path is None or not path.exists()]
        if missing:
            raise FileNotFoundError("Missing required BDD paths:\n" + "\n".join(missing))


def main() -> None:
    args = parse_args()
    validate_args(args)
    ensure_clean_dirs(args.overwrite)

    counters = {split: {cls: 0 for cls in CLASSES} for split in SPLITS}

    if not args.coco_only:
        process_bdd_split(
            "train",
            args.bdd_images_train,
            args.bdd_labels_train,
            args.min_box_size,
            args.context_ratio,
            args.none_crops_per_image,
            counters,
        )
        process_bdd_split(
            "val",
            args.bdd_images_val,
            args.bdd_labels_val,
            args.min_box_size,
            args.context_ratio,
            args.none_crops_per_image,
            counters,
        )

    process_coco_split(
        "train",
        args.coco_train_images,
        args.coco_train_annotations,
        args.min_box_size,
        args.context_ratio,
        counters,
    )
    process_coco_split(
        "val",
        args.coco_val_images,
        args.coco_val_annotations,
        args.min_box_size,
        args.context_ratio,
        counters,
    )

    print_summary()
    print("\nTargets")
    for split in SPLITS:
        target_str = ", ".join(f"{cls}={TARGETS[split][cls]}" for cls in CLASSES)
        print(f"  {split}: {target_str}")


if __name__ == "__main__":
    main()
