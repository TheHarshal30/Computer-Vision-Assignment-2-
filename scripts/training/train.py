"""
train.py
--------
Trains StudentMobileNetV2 on the downloaded vehicle dataset.

Usage
-----
    python train.py

Assumptions
-----------
- Dataset lives in ./datasets/processed/data/train/ and ./datasets/processed/data/val/
  (created by download_dataset.py)
- Each subfolder name is the class label: Bus, Truck, Car, Bike, None
"""

import os
import time
import copy
import random
import sys
import warnings
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import ImageFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Suppress noisy PIL palette warnings from icrawler-downloaded images
warnings.filterwarnings("ignore", message="Palette images with Transparency")
ImageFile.LOAD_TRUNCATED_IMAGES = True

from src.models.student_model import StudentMobileNetV2, load_compact_state_dict
from src.project_paths import CHECKPOINTS_DIR, PROCESSED_DATA_DIR

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR    = PROCESSED_DATA_DIR
MODEL_OUT   = CHECKPOINTS_DIR / "student_model.pth"
NUM_CLASSES = 5
WIDTH_MULT  = 0.5         # Must match vehicle_classifier.py at inference time
IMG_SIZE    = 256         # Must match vehicle_classifier.py preprocessing
BATCH_SIZE  = 16
NUM_EPOCHS  = 60          # 60 epochs for the higher capacity model
LR          = 3e-3
WEIGHT_DECAY= 1e-4
NUM_WORKERS = 4
SEED        = 42
SIZE_LIMIT_MB = 4.9       # warn if checkpoint exceeds this
MIXUP_PROB  = 0.3
MIXUP_ALPHA = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------------------------------------------------------------------------
# Data transforms
# ---------------------------------------------------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),  # slightly larger, then crop
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomAutocontrast(p=0.25),
    transforms.RandomEqualize(p=0.10),
    transforms.RandomRotation(10),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.10)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------

# Assignment-defined class order (MUST match vehicle_classifier.py CLASS_IDX)
REQUIRED_CLASS_TO_IDX = {
    "Bus":   0,
    "Truck": 1,
    "Car":   2,
    "Bike":  3,
    "None":  4,
}


class OrderedImageFolder(datasets.ImageFolder):
    """ImageFolder that uses a fixed class→index mapping instead of alphabetical."""

    def find_classes(self, directory):
        classes = [d.name for d in os.scandir(directory) if d.is_dir()]
        # Only keep classes present on disk; preserve required ordering
        present = [c for c in REQUIRED_CLASS_TO_IDX if c in classes]
        missing = set(classes) - set(REQUIRED_CLASS_TO_IDX)
        if missing:
            print(f"  WARNING: unexpected folders in dataset (ignored): {missing}")
        class_to_idx = {c: REQUIRED_CLASS_TO_IDX[c] for c in present}
        return present, class_to_idx


def build_dataloaders():
    train_ds = OrderedImageFolder(DATA_DIR / "train", transform=train_transform)
    val_ds   = OrderedImageFolder(DATA_DIR / "val",   transform=val_transform)

    print("Class mapping:", train_ds.class_to_idx)
    assert train_ds.class_to_idx == {k: v for k, v in REQUIRED_CLASS_TO_IDX.items()
                                      if k in train_ds.class_to_idx}, \
        "Class mapping mismatch! Check your data/ folder names."

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    return train_loader, val_loader, train_ds.class_to_idx

# ---------------------------------------------------------------------------
# Transfer learning: warm-start from a full-width pretrained MobileNetV2
# ---------------------------------------------------------------------------

def build_model_with_pretrained():
    """
    1. Load the official pretrained MobileNetV2 (full width).
    2. Build our StudentMobileNetV2 (width_mult=0.5).
    3. Copy over layers whose shapes match (most of the early conv layers 
       will not match due to channel differences, but the approach still
       helps initialise the batch-norm statistics slightly better).
    4. Replace the classifier head for 5 classes (already done in StudentMobileNetV2).
    """
    student = StudentMobileNetV2(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT)

    try:
        # Try to load from torchvision pretrained
        pretrained = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        pretrained_sd = pretrained.state_dict()
        student_sd = student.state_dict()
        # Only copy the keys that match in both name and shape
        matched = {k: v for k, v in pretrained_sd.items()
                   if k in student_sd and student_sd[k].shape == v.shape}
        student_sd.update(matched)
        student.load_state_dict(student_sd)
        print(f"  Warm-started {len(matched)}/{len(student_sd)} layers from pretrained MobileNetV2")
    except Exception as e:
        print(f"  Could not load pretrained weights: {e}. Training from scratch.")

    return student

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        use_mixup = random.random() < MIXUP_PROB and images.size(0) > 1
        if use_mixup:
            lam = random.betavariate(MIXUP_ALPHA, MIXUP_ALPHA)
            perm = torch.randperm(images.size(0), device=device)
            mixed_images = lam * images + (1.0 - lam) * images[perm]
            outputs = model(mixed_images)
            loss = lam * criterion(outputs, labels) + (1.0 - lam) * criterion(outputs, labels[perm])
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total   += images.size(0)

    return running_loss / total, correct / total


def predict_with_tta(model, images):
    logits = model(images)
    flipped_logits = model(torch.flip(images, dims=[3]))
    return (logits + flipped_logits) / 2.0


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = predict_with_tta(model, images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total   += images.size(0)
    return running_loss / total, correct / total


def check_model_size(path):
    size_mb = os.path.getsize(path) / 1e6
    flag = "✓" if size_mb < 5.0 else "✗ TOO BIG"
    print(f"\nModel size: {size_mb:.3f} MB  {flag}")
    return size_mb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMG_SIZE}x{IMG_SIZE}, Batch: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}")

    train_loader, val_loader, class_to_idx = build_dataloaders()
    print(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    model = build_model_with_pretrained()
    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Two-phase training: first train only the new head, then fine-tune all layers
    # ── Phase 1: head only (5 epochs) ──────────────────────────────────────────
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    print("\n── Phase 1: Classifier head warm-up (5 epochs) ──")
    for epoch in range(5):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        va_loss, va_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        print(f"  Epoch {epoch+1:2d}/5 | "
              f"train loss {tr_loss:.4f} acc {tr_acc*100:.1f}% | "
              f"val loss {va_loss:.4f} acc {va_acc*100:.1f}% | "
              f"{time.time()-t0:.1f}s")

    # ── Phase 2: fine-tune entire network ─────────────────────────────────────
    for param in model.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=LR / 5, weight_decay=WEIGHT_DECAY)
    remaining = NUM_EPOCHS - 5
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining, eta_min=1e-5)

    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print(f"\n── Phase 2: Full fine-tuning ({remaining} epochs) ──")
    for epoch in range(remaining):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        va_loss, va_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        is_best = va_acc > best_val_acc
        if is_best:
            best_val_acc = va_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f"  Epoch {epoch+1:2d}/{remaining} | "
              f"train loss {tr_loss:.4f} acc {tr_acc*100:.1f}% | "
              f"val loss {va_loss:.4f} acc {va_acc*100:.1f}%"
              f"{'  ← best' if is_best else ''} | "
              f"{time.time()-t0:.1f}s")

    # Save best checkpoint
    torch.save(best_weights, MODEL_OUT)
    size_mb = check_model_size(MODEL_OUT)
    print(f"Best val accuracy: {best_val_acc*100:.2f}%")
    print(f"Saved → {MODEL_OUT}")

    if size_mb >= 5.0:
        print("\n⚠  Model exceeds 5 MB!  Consider reducing WIDTH_MULT further.")

    return best_val_acc


if __name__ == "__main__":
    main()
