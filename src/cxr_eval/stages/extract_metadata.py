"""Stage: RSNA labels + DICOM headers -> data/interim/metadata.parquet."""

from __future__ import annotations

from pathlib import Path

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.data.rsna import build_metadata
from cxr_eval.stages.common import ensure_parent, write_json


def run(params: dict, root: str | Path = ".", show_progress: bool = True) -> dict:
    meta = build_metadata(resolve(params, "rsna_dir", root), show_progress=show_progress)
    meta.to_parquet(ensure_parent(resolve(params, "metadata", root)), index=False)
    summary = {
        "images": len(meta),
        "positives": int((meta["label"] == 1).sum()),
        "negatives": int((meta["label"] == 0).sum()),
        "rsna_class_counts": meta["rsna_class"].value_counts().to_dict(),
        "sex_counts": meta["sex"].value_counts(dropna=False).to_dict(),
        "view_counts": meta["view"].value_counts(dropna=False).to_dict(),
        "age_missing": int(meta["age"].isna().sum()),
    }
    write_json(summary, resolve(params, "reports_dir", root) / "metadata_summary.json")
    return summary


def main() -> None:
    args = cli_args(__doc__)
    summary = run(load_params(args.params), args.root)
    print(f"metadata: {summary['images']} images, {summary['positives']} positive")


if __name__ == "__main__":
    main()
