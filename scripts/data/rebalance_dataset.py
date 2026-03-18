"""
rebalance_dataset.py
--------------------
Deterministically rebuilds the assignment dataset to the target class counts
used elsewhere in this repository.

By default it reads from ./datasets/processed/data and writes a rebalanced
copy to ./datasets/backups/data_rebalanced.
"""

from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.project_paths import BACKUPS_DIR, PROCESSED_DATA_DIR


SEED = 42
random.seed(SEED)

SOURCE_ROOT = PROCESSED_DATA_DIR
OUTPUT_ROOT = BACKUPS_DIR / "data_rebalanced"
CLASSES = ("Bus", "Truck", "Car", "Bike", "None")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

TARGETS = {
    "train": {"Bus": 1200, "Truck": 1200, "Car": 1500, "Bike": 1200, "None": 2000},
    "val": {"Bus": 240, "Truck": 240, "Car": 300, "Bike": 240, "None": 400},
}


def ensure_clean_output() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    for split in TARGETS:
        for cls in CLASSES:
            (OUTPUT_ROOT / split / cls).mkdir(parents=True, exist_ok=True)


def list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.glob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def sample_paths(paths: list[Path], target: int, key: str) -> list[Path]:
    if len(paths) < target:
        raise ValueError(f"Not enough samples for {key}: need {target}, found {len(paths)}")
    rng = random.Random(f"{SEED}:{key}")
    picked = list(paths)
    rng.shuffle(picked)
    return sorted(picked[:target], key=lambda p: p.name)


def copy_subset(split: str, cls: str, picked: list[Path]) -> None:
    for idx, src in enumerate(picked):
        dst = OUTPUT_ROOT / split / cls / f"{cls}_{idx:05d}{src.suffix.lower()}"
        shutil.copy2(src, dst)


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main() -> None:
    ensure_clean_output()

    print("Rebalancing dataset...")
    for split, class_targets in TARGETS.items():
        for cls, target in class_targets.items():
            source_dir = SOURCE_ROOT / split / cls
            paths = list_images(source_dir)
            picked = sample_paths(paths, target, f"{split}:{cls}")
            copy_subset(split, cls, picked)
            print(f"  {split}/{cls}: selected {target} of {len(paths)}")

    print("\nRebalanced totals:")
    for split in TARGETS:
        summary = ", ".join(
            f"{cls}={count_images(OUTPUT_ROOT / split / cls)}"
            for cls in CLASSES
        )
        print(f"  {split}: {summary}")


if __name__ == "__main__":
    main()
