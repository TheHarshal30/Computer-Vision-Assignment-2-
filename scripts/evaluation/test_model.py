"""
test_model.py
-------------
Sanity-test student_model.pth against data/val/ BEFORE packaging submission.

Usage
-----
    python test_model.py

Outputs
-------
- Per-class accuracy
- Overall accuracy
- Confusion matrix
- A few sample predictions
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student_model import StudentMobileNetV2, load_compact_state_dict
from src.project_paths import CHECKPOINTS_DIR, PROCESSED_DATA_DIR

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH  = CHECKPOINTS_DIR / "student_model.pth"
VAL_DIR     = PROCESSED_DATA_DIR / "val"
IMG_SIZE    = 256
WIDTH_MULT  = 0.5
NUM_CLASSES = 5

# Assignment-required class → index mapping
CLASS_TO_IDX = {"Bus": 0, "Truck": 1, "Car": 2, "Bike": 3, "None": 4}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict_with_tta(model, tensor):
    logits = model(tensor)
    flipped_logits = model(torch.flip(tensor, dims=[3]))
    return (logits + flipped_logits) / 2.0

# ── Load model ───────────────────────────────────────────────────────────────
print(f"Loading model from {MODEL_PATH}")
model = StudentMobileNetV2(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT)
state_dict = torch.load(MODEL_PATH, map_location="cpu")
load_compact_state_dict(model, state_dict)
model.eval()
print(f"Model loaded  ({sum(p.numel() for p in model.parameters()):,} params)\n")

# ── Run inference on val/ ────────────────────────────────────────────────────
correct_per_class = defaultdict(int)
total_per_class   = defaultdict(int)
confusion = [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]   # confusion[true][pred]

for class_name, true_idx in CLASS_TO_IDX.items():
    class_dir = VAL_DIR / class_name
    if not class_dir.exists():
        print(f"  WARNING: {class_dir} not found, skipping.")
        continue

    img_files = list(class_dir.glob("*.*"))
    for img_path in img_files:
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        tensor = transform(img).unsqueeze(0)          # (1, 3, H, W)
        with torch.no_grad():
            logits = predict_with_tta(model, tensor)
            pred_idx = logits.argmax(dim=1).item()

        confusion[true_idx][pred_idx] += 1
        total_per_class[class_name] += 1
        if pred_idx == true_idx:
            correct_per_class[class_name] += 1

# ── Print results ────────────────────────────────────────────────────────────
print("=" * 55)
print(f"{'Class':<10}  {'Correct':>7}  {'Total':>7}  {'Acc':>7}")
print("-" * 55)

total_correct = 0
total_images  = 0
for class_name in CLASS_TO_IDX:
    c = correct_per_class[class_name]
    t = total_per_class[class_name]
    acc = c / t if t else 0
    total_correct += c
    total_images  += t
    bar = "▓" * int(acc * 20)
    print(f"{class_name:<10}  {c:>7}  {t:>7}  {acc*100:>6.1f}%  {bar}")

print("=" * 55)
overall = total_correct / total_images if total_images else 0
print(f"{'OVERALL':<10}  {total_correct:>7}  {total_images:>7}  {overall*100:>6.1f}%")

print("\nConfusion matrix (rows=true, cols=pred):")
header = f"{'':>12}" + "".join(f"{IDX_TO_CLASS[i]:>8}" for i in range(NUM_CLASSES))
print(header)
for true_i, row in enumerate(confusion):
    line = f"{IDX_TO_CLASS[true_i]:>12}" + "".join(f"{v:>8}" for v in row)
    print(line)

# ── Model size ───────────────────────────────────────────────────────────────
size_mb = os.path.getsize(MODEL_PATH) / 1e6
flag = "✓ UNDER 5 MB" if size_mb < 5.0 else "✗ TOO BIG"
print(f"\nModel file size: {size_mb:.3f} MB  {flag}")
