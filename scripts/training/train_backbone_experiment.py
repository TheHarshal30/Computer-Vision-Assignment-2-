"""
train_backbone_experiment.py
----------------------------
Parallel training script for trying alternate backbones without modifying the
current main training flow or checkpoint.

Example:
  BACKBONE=mobilenet_v3_small ./.venv/bin/python train_backbone_experiment.py
"""

from __future__ import annotations

import copy
import os
import random
import sys
import time
import warnings
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import timm
from PIL import ImageFile
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student_model_backbones import build_experiment_model
from src.project_paths import EXPERIMENT_RUNS_DIR, PROCESSED_DATA_DIR


warnings.filterwarnings("ignore", message="Palette images with Transparency")
ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_DIR = PROCESSED_DATA_DIR
RUNS_DIR = EXPERIMENT_RUNS_DIR
BACKBONE = os.environ.get("BACKBONE", "mobilenet_v3_small")
MODEL_OUT = RUNS_DIR / f"{BACKBONE}.pth"
NUM_CLASSES = 5
IMG_SIZE = 256
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "40"))
LR = float(os.environ.get("LR", "3e-3"))
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
SEED = 42
MIXUP_PROB = 0.3
MIXUP_ALPHA = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

RUNS_DIR.mkdir(exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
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

REQUIRED_CLASS_TO_IDX = {
    "Bus": 0,
    "Truck": 1,
    "Car": 2,
    "Bike": 3,
    "None": 4,
}


class OrderedImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        classes = [d.name for d in os.scandir(directory) if d.is_dir()]
        present = [c for c in REQUIRED_CLASS_TO_IDX if c in classes]
        class_to_idx = {c: REQUIRED_CLASS_TO_IDX[c] for c in present}
        return present, class_to_idx


def build_dataloaders():
    train_ds = OrderedImageFolder(DATA_DIR / "train", transform=train_transform)
    val_ds = OrderedImageFolder(DATA_DIR / "val", transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader


def maybe_load_pretrained(model, backbone_name: str):
    try:
        if backbone_name == "mobilenet_v3_small":
            pretrained = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        elif backbone_name == "mobilenet_v3_large":
            pretrained = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        elif backbone_name == "shufflenet_v2_x0_5":
            pretrained = models.shufflenet_v2_x0_5(weights=models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1)
        elif backbone_name == "shufflenet_v2_x1_0":
            pretrained = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        elif backbone_name == "squeezenet1_1":
            pretrained = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1)
        elif backbone_name == "efficientnet_lite0":
            pretrained = timm.create_model("efficientnet_lite0", pretrained=True, num_classes=NUM_CLASSES)
        elif backbone_name == "ghostnet_100":
            pretrained = timm.create_model("ghostnet_100", pretrained=True, num_classes=NUM_CLASSES)
        else:
            return model

        model_sd = model.state_dict()
        pretrained_sd = pretrained.state_dict()
        matched = {k: v for k, v in pretrained_sd.items() if k in model_sd and model_sd[k].shape == v.shape}
        model_sd.update(matched)
        model.load_state_dict(model_sd)
        print(f"Warm-started {len(matched)}/{len(model_sd)} tensors from pretrained {backbone_name}")
    except Exception as e:
        print(f"Could not load pretrained weights for {backbone_name}: {e}")
    return model


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()

        use_mixup = random.random() < MIXUP_PROB and images.size(0) > 1
        if use_mixup:
            lam = random.betavariate(MIXUP_ALPHA, MIXUP_ALPHA)
            perm = torch.randperm(images.size(0), device=DEVICE)
            mixed = lam * images + (1.0 - lam) * images[perm]
            outputs = model(mixed)
            loss = lam * criterion(outputs, labels) + (1.0 - lam) * criterion(outputs, labels[perm])
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def predict_with_tta(model, images):
    logits = model(images)
    flipped_logits = model(torch.flip(images, dims=[3]))
    return (logits + flipped_logits) / 2.0


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = predict_with_tta(model, images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def main():
    print(f"Backbone: {BACKBONE}")
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMG_SIZE}x{IMG_SIZE}, Batch: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}")

    train_loader, val_loader = build_dataloaders()
    print(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    model = build_experiment_model(BACKBONE, num_classes=NUM_CLASSES)
    model = maybe_load_pretrained(model, BACKBONE)
    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        marker = " <- best" if va_acc > best_acc else ""
        if va_acc > best_acc:
            best_acc = va_acc
            best_weights = copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch + 1:2d}/{NUM_EPOCHS} | "
            f"train loss {tr_loss:.4f} acc {tr_acc*100:.1f}% | "
            f"val loss {va_loss:.4f} acc {va_acc*100:.1f}% | "
            f"{time.time()-t0:.1f}s{marker}"
        )

    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), MODEL_OUT)
    size_mb = MODEL_OUT.stat().st_size / 1e6
    print(f"\nSaved best checkpoint to {MODEL_OUT}")
    print(f"Best val accuracy: {best_acc*100:.2f}%")
    print(f"Checkpoint size: {size_mb:.3f} MB")


if __name__ == "__main__":
    main()
