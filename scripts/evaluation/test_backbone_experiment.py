"""
test_backbone_experiment.py
---------------------------
Evaluate an experiment backbone checkpoint without touching the current main
pipeline.

Example:
  BACKBONE=mobilenet_v3_small ./.venv/bin/python test_backbone_experiment.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student_model_backbones import build_experiment_model
from src.project_paths import EXPERIMENT_RUNS_DIR, PROCESSED_DATA_DIR


BACKBONE = os.environ.get("BACKBONE", "mobilenet_v3_small")
MODEL_PATH = EXPERIMENT_RUNS_DIR / f"{BACKBONE}.pth"
VAL_DIR = PROCESSED_DATA_DIR / "val"
IMG_SIZE = 256
NUM_CLASSES = 5

CLASS_TO_IDX = {"Bus": 0, "Truck": 1, "Car": 2, "Bike": 3, "None": 4}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict_with_tta(model, tensor):
    logits = model(tensor)
    flipped_logits = model(torch.flip(tensor, dims=[3]))
    return (logits + flipped_logits) / 2.0


def main():
    print(f"Loading {BACKBONE} from {MODEL_PATH}")
    model = build_experiment_model(BACKBONE, num_classes=NUM_CLASSES)
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)\n")

    correct_per_class = defaultdict(int)
    total_per_class = defaultdict(int)
    confusion = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

    for class_name, true_idx in CLASS_TO_IDX.items():
        class_dir = VAL_DIR / class_name
        img_files = list(class_dir.glob("*.*"))
        for img_path in img_files:
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                continue

            tensor = transform(img).unsqueeze(0)
            with torch.no_grad():
                logits = predict_with_tta(model, tensor)
                pred_idx = logits.argmax(dim=1).item()

            confusion[true_idx][pred_idx] += 1
            total_per_class[class_name] += 1
            if pred_idx == true_idx:
                correct_per_class[class_name] += 1

    print("=" * 55)
    print(f"{'Class':<10}  {'Correct':>7}  {'Total':>7}  {'Acc':>7}")
    print("-" * 55)

    total_correct = 0
    total_images = 0
    for class_name in CLASS_TO_IDX:
        c = correct_per_class[class_name]
        t = total_per_class[class_name]
        acc = c / t if t else 0
        total_correct += c
        total_images += t
        print(f"{class_name:<10}  {c:>7}  {t:>7}  {acc*100:>6.1f}%")

    print("=" * 55)
    overall = total_correct / total_images if total_images else 0
    print(f"{'OVERALL':<10}  {total_correct:>7}  {total_images:>7}  {overall*100:>6.1f}%")

    print("\nConfusion matrix (rows=true, cols=pred):")
    header = f"{'':>12}" + "".join(f"{IDX_TO_CLASS[i]:>8}" for i in range(NUM_CLASSES))
    print(header)
    for true_i, row in enumerate(confusion):
        line = f"{IDX_TO_CLASS[true_i]:>12}" + "".join(f"{v:>8}" for v in row)
        print(line)

    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"\nModel file size: {size_mb:.3f} MB")


if __name__ == "__main__":
    main()
