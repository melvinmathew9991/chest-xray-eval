"""Grad-CAM (Selvaraju et al., 2017) for a single-logit classifier, plus the pointing game."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.activations = output
        output.register_hook(lambda grad: setattr(self, "gradients", grad))

    def close(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """x: (B, 3, H, W). Returns CAMs (B, H, W) scaled to [0, 1] per image, and logits (B,)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(False)
            logits = self.model(x).squeeze(1)
            logits.sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
        cam = ((flat - lo) / (hi - lo).clamp_min(1e-8)).view_as(cam)
        return cam.detach().cpu().numpy(), logits.detach().cpu().numpy()


def peak_in_original(cam: np.ndarray, rows: int, cols: int) -> tuple[float, float]:
    """(x, y) of the CAM maximum in original-image pixel coordinates (whole-image resize, no crop)."""
    i, j = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return (j + 0.5) * cols / cam.shape[1], (i + 0.5) * rows / cam.shape[0]


def point_in_boxes(x: float, y: float, boxes: Iterable[Sequence[float]]) -> bool:
    return any(bx <= x <= bx + bw and by <= y <= by + bh for bx, by, bw, bh in boxes)


def box_area_fraction(boxes: Iterable[Sequence[float]], rows: int, cols: int) -> float:
    """Share of the image covered by the union of boxes: the hit rate of a uniformly random point."""
    mask = np.zeros((rows, cols), dtype=bool)
    for bx, by, bw, bh in boxes:
        mask[int(max(by, 0)):int(min(by + bh, rows)), int(max(bx, 0)):int(min(bx + bw, cols))] = True
    return float(mask.mean())


def border_mass(cam: np.ndarray, frac: float = 0.125) -> float:
    """Share of CAM mass in the outer border band, where film markers and burned-in text usually sit."""
    h, w = cam.shape
    bh, bw = max(1, int(h * frac)), max(1, int(w * frac))
    inner = cam[bh:h - bh, bw:w - bw].sum()
    total = cam.sum()
    return float((total - inner) / total) if total > 0 else float("nan")


def summarise_border_mass(values: list[float]) -> tuple[float | None, int]:
    """Mean border share over non-empty CAMs, and how many CAMs were empty (no positive activation).

    An all-zero CAM has no border share (border_mass returns NaN); it is counted, not averaged.
    Returns (None, n_empty) when no CAM had any activation.
    """
    finite = [v for v in values if np.isfinite(v)]
    mean = float(np.mean(finite)) if finite else None
    return mean, len(values) - len(finite)
