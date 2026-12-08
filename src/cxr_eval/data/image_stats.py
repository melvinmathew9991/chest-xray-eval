"""Per-image pixel statistics and an exact-duplicate hash (reads pixel data)."""

from __future__ import annotations

import hashlib
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm


def image_stats(path: str | Path) -> dict:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Invalid value for VR AS")
        ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    flat = pixels.astype(np.float64).ravel()
    p1, p99 = np.percentile(flat, [1, 99])
    max_value = float(2 ** int(ds.BitsStored) - 1)
    return {
        "patientId": Path(path).stem,
        "pixel_md5": hashlib.md5(np.ascontiguousarray(pixels).tobytes()).hexdigest(),
        "px_rows": int(pixels.shape[0]),
        "px_cols": int(pixels.shape[1]),
        "bits_stored": int(ds.BitsStored),
        "photometric": str(ds.PhotometricInterpretation),
        "transfer_syntax": str(ds.file_meta.TransferSyntaxUID),
        "px_mean": float(flat.mean()),
        "px_std": float(flat.std()),
        "px_p01": float(p1),
        "px_p99": float(p99),
        "frac_black": float((flat == 0).mean()),
        "frac_white": float((flat == max_value).mean()),
    }


def compute_image_stats(paths: list[Path], workers: int, show_progress: bool = True) -> pd.DataFrame:
    workers = max(1, min(workers, os.cpu_count() or 1))
    if workers == 1:
        rows = [image_stats(p) for p in tqdm(paths, disable=not show_progress, desc="pixels")]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(tqdm(pool.map(image_stats, paths, chunksize=64), total=len(paths),
                             disable=not show_progress, desc="pixels"))
    return pd.DataFrame(rows).sort_values("patientId").reset_index(drop=True)
