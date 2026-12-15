"""PyTorch dataset over the uint8 image cache, with train augmentation and test-time perturbations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    """x: (1, H, W) in [0, 1] -> (1, size, size)."""
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x[None], size=(size, size), mode="bilinear", align_corners=False, antialias=True)[0]


def add_gaussian_noise(x: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    return (x + sigma * torch.randn(x.shape, generator=generator)).clamp(0, 1)


def scale_contrast(x: torch.Tensor, factor: float) -> torch.Tensor:
    mean = x.mean()
    return (mean + factor * (x - mean)).clamp(0, 1)


def to_model_input(x: torch.Tensor) -> torch.Tensor:
    """(1, H, W) in [0, 1] -> (3, H, W) ImageNet-normalised."""
    return (x.expand(3, -1, -1) - IMAGENET_MEAN) / IMAGENET_STD


def augment(x: torch.Tensor, size: int, rng: np.random.Generator, noise_sigma_max: float = 0.0,
            noise_prob: float = 0.5) -> torch.Tensor:
    """Mild, anatomy-preserving augmentation: random crop/scale, small rotation and shift,
    brightness/contrast jitter and, if noise_sigma_max > 0, Gaussian noise (sigma uniform in
    [0, noise_sigma_max]) with probability noise_prob. No horizontal flip (it would move the heart
    to the right)."""
    _, h, w = x.shape
    scale = rng.uniform(0.85, 1.0)
    ratio = math.exp(rng.uniform(math.log(0.9), math.log(1.1)))
    ch = min(h, int(round(h * math.sqrt(scale / ratio))))
    cw = min(w, int(round(w * math.sqrt(scale * ratio))))
    top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    x = resize(x[:, top:top + ch, left:left + cw], size)

    angle = math.radians(rng.uniform(-7, 7))
    tx, ty = rng.uniform(-0.03, 0.03) * 2, rng.uniform(-0.03, 0.03) * 2
    theta = torch.tensor([[math.cos(angle), -math.sin(angle), tx],
                          [math.sin(angle), math.cos(angle), ty]], dtype=torch.float32)
    grid = F.affine_grid(theta[None], (1, 1, size, size), align_corners=False)
    x = F.grid_sample(x[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]

    x = x * rng.uniform(0.9, 1.1)                       # brightness
    x = scale_contrast(x.clamp(0, 1), rng.uniform(0.9, 1.1))  # contrast
    if noise_sigma_max > 0 and rng.uniform() < noise_prob:
        sigma = rng.uniform(0, noise_sigma_max)
        x = x + torch.from_numpy(sigma * rng.standard_normal(x.shape).astype(np.float32))
    return x.clamp(0, 1)


class CXRDataset(Dataset):
    """Rows of the image cache. perturb: None, ("noise", sigma) or ("contrast", factor)."""

    def __init__(self, cache_path: str | Path, cache_rows: np.ndarray, labels: np.ndarray, image_size: int,
                 train: bool = False, perturb: tuple[str, float] | None = None, seed: int = 42,
                 noise_sigma_max: float = 0.0, noise_prob: float = 0.5):
        self.cache_path = str(cache_path)
        self.cache_rows = np.asarray(cache_rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.image_size = image_size
        self.train = train
        self.perturb = perturb
        self.seed = seed
        self.noise_sigma_max = noise_sigma_max  # training-time noise augmentation (train=True only)
        self.noise_prob = noise_prob
        self.epoch = 0
        self._cache = None  # opened lazily so each DataLoader worker gets its own memmap

    def __len__(self) -> int:
        return len(self.cache_rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def unit_image(self, i: int) -> torch.Tensor:
        """Resized [0, 1] image before normalisation, with any perturbation applied."""
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        row = int(self.cache_rows[i])
        x = torch.from_numpy(np.asarray(self._cache[row], dtype=np.float32) / 255.0)[None]
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, row])
            x = augment(x, self.image_size, rng, self.noise_sigma_max, self.noise_prob)
        else:
            x = resize(x, self.image_size)
        if self.perturb is not None:
            kind, value = self.perturb
            if kind == "noise":
                x = add_gaussian_noise(x, value, torch.Generator().manual_seed(self.seed * 1_000_003 + row))
            elif kind == "contrast":
                x = scale_contrast(x, value)
            else:
                raise ValueError(f"unknown perturbation {kind!r}")
        return x

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return to_model_input(self.unit_image(i)), torch.tensor(self.labels[i])
