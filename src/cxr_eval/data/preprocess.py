"""DICOM -> normalised grayscale -> fixed-size uint8 cache (one memory-mapped .npy for all images).

Decoding 1024 px JPEG-compressed DICOMs every epoch is the training bottleneck, so each
image is decoded once, scaled to [0, 1] by its own min/max (MONOCHROME1 inverted),
resized to `preprocess.cache_size` and stored as uint8.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from tqdm import tqdm


def load_dicom_unit(path: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
    """Return the image scaled to [0, 1] (float32) and its original (rows, cols)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Invalid value for VR AS")
        ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        img = img.max() - img
    lo, hi = float(img.min()), float(img.max())
    unit = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    return unit, img.shape


def to_cache(path: str | Path, size: int) -> np.ndarray:
    unit, _ = load_dicom_unit(path)
    image = Image.fromarray(np.round(unit * 255).astype(np.uint8))
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def build_cache(paths: list[Path], out_path: Path, size: int, workers: int, show_progress: bool = True) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(len(paths), size, size))
    workers = max(1, min(workers, os.cpu_count() or 1))
    fn = partial(to_cache, size=size)
    if workers == 1:
        iterator = map(fn, paths)
        for i, arr in enumerate(tqdm(iterator, total=len(paths), disable=not show_progress, desc="cache")):
            cache[i] = arr
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(fn, paths, chunksize=32)
            for i, arr in enumerate(tqdm(iterator, total=len(paths), disable=not show_progress, desc="cache")):
                cache[i] = arr
    cache.flush()
    del cache
