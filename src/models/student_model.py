"""
student_model.py
----------------
Defines StudentMobileNetV2 – a lightweight MobileNetV2 variant that stays
well under the 5 MB model-size budget – and the helper load_compact_state_dict.
"""

import torch
import torch.nn as nn
from torchvision.models import MobileNetV2


class StudentMobileNetV2(nn.Module):
    """
    A width-reduced MobileNetV2 for 5-class vehicle classification.

    Args:
        num_classes (int): number of output classes (default 5)
        width_mult  (float): channel multiplier (0.5 keeps size well below 5 MB)
    """

    def __init__(self, num_classes: int = 5, width_mult: float = 0.5):
        super().__init__()

        # Build a standard MobileNetV2 with the requested width multiplier.
        # We intentionally do NOT pass pretrained=True here; weights are
        # loaded separately so we can take advantage of transfer learning
        # even with the non-standard width.
        backbone = MobileNetV2(width_mult=width_mult)

        # All conv/BN layers except the final classifier
        self.features = backbone.features

        # Global average pool
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Replace the head: input channels depend on width_mult
        # Standard MobileNetV2 last-feature channels = 1280 * width_mult
        # but torchvision clamps to a minimum; we query it dynamically.
        last_channel = backbone.last_channel

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# Weight loading helper
# ---------------------------------------------------------------------------

def load_compact_state_dict(model: nn.Module, state_dict: dict) -> None:
    """
    Load a state_dict into *model*, tolerating minor key mismatches
    (e.g. missing keys in the new head when fine-tuning from a checkpoint
    saved with a different number of output classes).

    Parameters
    ----------
    model      : the StudentMobileNetV2 instance
    state_dict : dict loaded from torch.load(...)
    """
    model_state = model.state_dict()

    # Filter to only the keys that exist in both and have matching shapes
    compatible = {
        k: v
        for k, v in state_dict.items()
        if k in model_state and model_state[k].shape == v.shape
    }

    missing = set(model_state.keys()) - set(compatible.keys())
    unexpected = set(state_dict.keys()) - set(compatible.keys())

    if missing:
        print(f"[load_compact_state_dict] Missing keys (will use random init): {missing}")
    if unexpected:
        print(f"[load_compact_state_dict] Unexpected keys (ignored): {unexpected}")

    model_state.update(compatible)
    model.load_state_dict(model_state)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os, tempfile

    model = StudentMobileNetV2(num_classes=5, width_mult=0.5)
    model.eval()

    dummy = torch.randn(1, 3, 256, 256)
    out = model(dummy)
    assert out.shape == (1, 5), f"Unexpected output shape: {out.shape}"
    print(f"Output shape: {out.shape}  ✓")

    # Check size estimate
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        torch.save(model.state_dict(), f.name)
        size_mb = os.path.getsize(f.name) / 1e6
        os.unlink(f.name)

    print(f"Estimated model size: {size_mb:.2f} MB  {'✓' if size_mb < 5 else '✗ (TOO BIG!)'}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
