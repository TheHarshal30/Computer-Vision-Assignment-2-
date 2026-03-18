"""
student_model_backbones.py
--------------------------
Parallel model factory for backbone experiments.

This file does not modify the current working MobileNetV2 pipeline. It exists
only to let us compare other backbones side-by-side with separate training and
evaluation scripts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
import timm


SUPPORTED_BACKBONES = {
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "shufflenet_v2_x0_5",
    "shufflenet_v2_x1_0",
    "squeezenet1_1",
    "efficientnet_lite0",
    "ghostnet_100",
}


class BackboneClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 5):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "mobilenet_v3_small":
            net = models.mobilenet_v3_small(weights=None)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)
            self.model = net
        elif backbone_name == "mobilenet_v3_large":
            net = models.mobilenet_v3_large(weights=None)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)
            self.model = net
        elif backbone_name == "shufflenet_v2_x0_5":
            net = models.shufflenet_v2_x0_5(weights=None)
            in_features = net.fc.in_features
            net.fc = nn.Linear(in_features, num_classes)
            self.model = net
        elif backbone_name == "shufflenet_v2_x1_0":
            net = models.shufflenet_v2_x1_0(weights=None)
            in_features = net.fc.in_features
            net.fc = nn.Linear(in_features, num_classes)
            self.model = net
        elif backbone_name == "squeezenet1_1":
            net = models.squeezenet1_1(weights=None)
            net.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
            self.model = net
        elif backbone_name == "efficientnet_lite0":
            self.model = timm.create_model("efficientnet_lite0", pretrained=False, num_classes=num_classes)
        elif backbone_name == "ghostnet_100":
            self.model = timm.create_model("ghostnet_100", pretrained=False, num_classes=num_classes)
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. "
                f"Supported: {sorted(SUPPORTED_BACKBONES)}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_experiment_model(backbone_name: str, num_classes: int = 5) -> nn.Module:
    return BackboneClassifier(backbone_name=backbone_name, num_classes=num_classes)
