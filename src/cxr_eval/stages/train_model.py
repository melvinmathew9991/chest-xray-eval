"""Stage: train one architecture -> models/<arch>/best.pt, val predictions, training history."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cxr_eval.config import load_params, resolve
from cxr_eval.model.train import train_model


def paths_for(params: dict, arch: str, root: str | Path = ".") -> dict[str, Path]:
    root = Path(root)
    return {"ckpt": root / "models" / arch / "best.pt",
            "val_pred": root / "data" / "processed" / "predictions" / f"val_{arch}.parquet",
            "test_pred": root / "data" / "processed" / "predictions" / f"test_{arch}.parquet",
            "history": root / "reports" / "training" / f"history_{arch}.json"}


def run(params: dict, arch: str, root: str | Path = ".", show_progress: bool = True) -> dict:
    splits = pd.read_parquet(resolve(params, "splits", root))
    cache_index = pd.read_parquet(resolve(params, "image_cache_index", root))
    p = paths_for(params, arch, root)
    return train_model(arch, splits, cache_index, params, Path(root), p["ckpt"], p["val_pred"], p["history"],
                       show_progress=show_progress)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    summary = run(load_params(args.params), args.arch, args.root)
    print(f"{args.arch}: best val AUROC {summary['best_val_auroc_intended_use']} at epoch {summary['best_epoch']}")


if __name__ == "__main__":
    main()
