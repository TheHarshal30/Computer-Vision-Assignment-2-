"""
report_backbone_sizes.py
------------------------
Report parameter count and checkpoint size for experiment backbones without
touching the current main model files.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student_model_backbones import (
    SUPPORTED_BACKBONES,
    build_experiment_model,
)


def main():
    requested = [
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "shufflenet_v2_x0_5",
        "shufflenet_v2_x1_0",
        "squeezenet1_1",
        "efficientnet_lite0",
        "ghostnet_100",
    ]

    for name in requested:
        model = build_experiment_model(name, num_classes=5)
        params = sum(p.numel() for p in model.parameters())
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            torch.save(model.state_dict(), f.name)
            size_mb = os.path.getsize(f.name) / 1e6
        os.unlink(f.name)
        print(f"{name:20s} params={params:>10,d}  size={size_mb:>6.3f} MB")


if __name__ == "__main__":
    main()
