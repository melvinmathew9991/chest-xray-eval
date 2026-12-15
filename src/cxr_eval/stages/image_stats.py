"""Stage: decode every training DICOM -> data/interim/image_stats.parquet."""

from __future__ import annotations

from pathlib import Path

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.data.image_stats import compute_image_stats
from cxr_eval.data.rsna import IMAGES_DIR
from cxr_eval.stages.common import ensure_parent


def run(params: dict, root: str | Path = ".", show_progress: bool = True) -> int:
    paths = sorted((resolve(params, "rsna_dir", root) / IMAGES_DIR).glob("*.dcm"))
    if not paths:
        raise FileNotFoundError("no DICOMs found; run scripts/download_data.py first")
    stats = compute_image_stats(paths, params["image_stats"]["workers"], show_progress)
    stats.to_parquet(ensure_parent(resolve(params, "image_stats", root)), index=False)
    return len(stats)


def main() -> None:
    args = cli_args(__doc__)
    print(f"image stats: {run(load_params(args.params), args.root)} images")


if __name__ == "__main__":
    main()
