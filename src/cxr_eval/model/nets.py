"""Model factory: ImageNet-pretrained DenseNet-121 / ResNet-50 with a single-logit head."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

ARCHS = ("densenet121", "resnet50")


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "densenet121":
        weights = tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif arch == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    else:
        raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
    return model


def gradcam_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional block. For DenseNet this is denseblock4 (norm5 is followed by an
    in-place ReLU, which would overwrite the stored activations)."""
    if arch == "densenet121":
        return model.features.denseblock4
    if arch == "resnet50":
        return model.layer4
    raise ValueError(arch)


def load_checkpoint(path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Load a checkpoint written by the train stage. weights_only=True refuses pickled code,
    so a tampered or foreign .pt file raises instead of executing."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
