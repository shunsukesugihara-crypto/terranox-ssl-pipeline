"""
SSL augmentation pipeline for multi-spectral satellite tiles.

Satellite imagery lacks the RGB-colour semantics assumed by standard
torchvision transforms, so augmentations are implemented band-agnostically
over the spatial dimensions only (no hue/saturation shifts).
"""

import random
from typing import Tuple

import torch
import torch.nn.functional as F


class RandomCropResize:
    """Randomly crop a fraction of the tile then resize back to original size."""

    def __init__(self, scale: Tuple[float, float] = (0.2, 1.0), ratio: Tuple[float, float] = (0.75, 1.33)):
        self.scale = scale
        self.ratio = ratio

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w = x.shape
        area = h * w

        for _ in range(10):
            target_area = random.uniform(*self.scale) * area
            aspect = random.uniform(*self.ratio)
            crop_h = int(round((target_area / aspect) ** 0.5))
            crop_w = int(round((target_area * aspect) ** 0.5))

            if crop_h <= h and crop_w <= w:
                top = random.randint(0, h - crop_h)
                left = random.randint(0, w - crop_w)
                x = x[:, top : top + crop_h, left : left + crop_w]
                x = F.interpolate(x.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
                return x

        # fallback: center crop
        x = x[:, (h - min(h, w)) // 2 : (h + min(h, w)) // 2, (w - min(h, w)) // 2 : (w + min(h, w)) // 2]
        return F.interpolate(x.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return x.flip(-1)
        return x


class RandomVerticalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return x.flip(-2)
        return x


class RandomRotation90:
    """Rotate by a random multiple of 90° — preserves geospatial pixel integrity."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        k = random.randint(0, 3)
        return torch.rot90(x, k, dims=(-2, -1))


class SpectralJitter:
    """
    Per-band multiplicative and additive noise to simulate sensor variation
    and atmospheric differences between acquisition dates.
    """

    def __init__(self, brightness: float = 0.3, noise_std: float = 0.02):
        self.brightness = brightness
        self.noise_std = noise_std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[0]
        # per-band brightness scaling
        scale = 1.0 + (torch.rand(c, 1, 1) * 2 - 1) * self.brightness
        x = x * scale
        # additive Gaussian noise
        x = x + torch.randn_like(x) * self.noise_std
        return x.clamp(0.0, 1.0)


class RandomGaussianBlur:
    """Apply Gaussian blur with a random kernel size from {3, 5, 7}."""

    def __init__(self, p: float = 0.5, sigma: Tuple[float, float] = (0.1, 2.0)):
        self.p = p
        self.sigma = sigma

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        sigma = random.uniform(*self.sigma)
        kernel_size = random.choice([3, 5, 7])
        # build separable 1-D Gaussian kernel
        coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        kernel_2d = g.outer(g)  # (k, k)
        c = x.shape[0]
        kernel = kernel_2d.expand(c, 1, kernel_size, kernel_size)
        pad = kernel_size // 2
        x = F.conv2d(x.unsqueeze(0), kernel, padding=pad, groups=c).squeeze(0)
        return x.clamp(0.0, 1.0)


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


def build_ssl_transform() -> Compose:
    """Standard SimCLR-style augmentation adapted for multi-spectral imagery."""
    return Compose(
        [
            RandomCropResize(scale=(0.2, 1.0)),
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
            RandomRotation90(),
            SpectralJitter(brightness=0.3, noise_std=0.02),
            RandomGaussianBlur(p=0.5, sigma=(0.1, 2.0)),
        ]
    )
