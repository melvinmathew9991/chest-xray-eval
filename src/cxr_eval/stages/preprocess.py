"""Stage: decode all labelled DICOMs once -> data/processed/image_cache.npy + row index."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.data.preprocess import build_cache


def run(params: dict, root: str | Path = ".", show_progress: bool = True) -> int:
    splits = pd.read_parquet(resolve(params, "splits", root), columns=["patientId", "image_path"])
    splits = splits.sort_values("patientId").reset_index(drop=True)
    rsna_dir = resolve(params, "rsna_dir", root)
    paths = [rsna_dir / p for p in splits["image_path"]]
    cfg = params["preprocess"]
    build_cache(paths, resolve(params, "image_cache", root), cfg["cache_size"], cfg["workers"], show_progress)
    splits[["patientId"]].assign(cache_row=range(len(splits))).to_parquet(
        resolve(params, "image_cache_index", root), index=False)
    return len(splits)


def main() -> None:
    args = cli_args(__doc__)
    print(f"cached {run(load_params(args.params), args.root)} images")


if __name__ == "__main__":
    main()
