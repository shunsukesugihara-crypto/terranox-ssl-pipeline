"""
SimCLR encoder for multi-spectral geospatial tiles.

Architecture:
    ResNet-50 backbone (first conv patched for N input channels)
    → global average pool
    → projection head (2-layer MLP, output dim = 128)

The backbone weights can be initialised from ImageNet if in_channels == 3,
otherwise the patch re-initialises the first conv and the rest is random.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as tvm


class ProjectionHead(nn.Module):
    """2-layer MLP projection head as in the original SimCLR paper."""

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimCLR(nn.Module):
    """
    SimCLR model.

    Args:
        in_channels:  Number of spectral bands in the input tiles.
        backbone:     ResNet variant – 'resnet18', 'resnet34', 'resnet50' (default).
        proj_dim:     Dimensionality of the contrastive projection space.
        pretrained:   Load ImageNet weights (only valid when in_channels == 3).
    """

    def __init__(
        self,
        in_channels: int = 3,
        backbone: str = "resnet50",
        proj_dim: int = 128,
        pretrained: bool = False,
    ):
        super().__init__()

        weights = None
        if pretrained and in_channels == 3:
            weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if backbone == "resnet50" else None

        builder = getattr(tvm, backbone)
        resnet = builder(weights=weights)

        # patch first conv for arbitrary number of input channels
        if in_channels != 3:
            old = resnet.conv1
            resnet.conv1 = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            nn.init.kaiming_normal_(resnet.conv1.weight, mode="fan_out", nonlinearity="relu")

        feat_dim: int = resnet.fc.in_features

        # remove the classification head – we only want the feature extractor
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # → (B, feat_dim, 1, 1)
        self.projector = ProjectionHead(feat_dim, hidden_dim=feat_dim, out_dim=proj_dim)

        self.feat_dim = feat_dim
        self.proj_dim = proj_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone features (B, feat_dim) – useful after pre-training."""
        h = self.backbone(x)
        return h.flatten(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (features, projections) for a single view."""
        h = self.encode(x)
        z = self.projector(h)
        return h, z
