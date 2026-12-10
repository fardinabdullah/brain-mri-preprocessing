"""The 4 models (ImageNet-pretrained, from timm) with support for N input channels.

For N != 3 channels the first layer gets N input channels. Each new channel's
weights start as the AVERAGE of the pretrained R, G, B weights, scaled by 3 / N
so the layer's output keeps about the same size as with 3 channels.
"""

from __future__ import annotations

import timm
import torch
from torch import nn

from brain_mri_preprocessing.predictor import CLASSES

# Short name -> timm weights (same as configs/train.yaml).
MODELS: dict[str, str] = {
    "resnet50": "resnet50.a1_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k",
}


def create_model(
    name: str,
    in_channels: int = 3,
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    weights: str | None = None,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    """Create one of the 4 models with a new classifier head and ``in_channels`` inputs.

    ``drop_rate``: dropout before the classifier. ``drop_path_rate``: stochastic depth
    (randomly skips residual blocks while training; not available for DenseNet).
    """
    timm_name = weights or MODELS[name]
    extra = {"drop_rate": drop_rate} if drop_rate else {}
    if drop_path_rate:
        if name == "densenet121":
            raise ValueError("DenseNet121 has no drop_path_rate (stochastic depth)")
        extra["drop_path_rate"] = drop_path_rate
    model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, **extra)
    if in_channels != 3:
        set_input_channels(model, in_channels)
    return model


def first_conv(model: nn.Module) -> tuple[nn.Module, str, nn.Conv2d]:
    """Return (parent module, attribute name, layer) of the model's first convolution."""
    path = model.pretrained_cfg["first_conv"]  # e.g. "conv1", "patch_embed.proj"
    parent_path, _, attr = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    return parent, attr, getattr(parent, attr)


def set_input_channels(model: nn.Module, in_channels: int) -> None:
    """Replace the first conv with one that takes ``in_channels`` inputs (average init)."""
    parent, attr, old = first_conv(model)
    new = nn.Conv2d(
        in_channels,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
        padding_mode=old.padding_mode,
    )
    with torch.no_grad():
        mean_weight = old.weight.mean(dim=1, keepdim=True)  # average over R, G, B
        new.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1) * (3.0 / in_channels))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    setattr(parent, attr, new)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
