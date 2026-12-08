"""Run every stage in order in-process (used by the smoke test and CI; `dvc repro` is the normal way)."""

from __future__ import annotations

from pathlib import Path

from cxr_eval.stages import (
    annotation_quality,
    assess_data_risk,
    build_nih_map,
    evaluate,
    extract_metadata,
    failure_modes,
    gradcam_check,
    image_stats,
    make_splits,
    predict_test,
    preprocess,
    report,
    select_and_freeze,
    train_model,
)


def run_all(params: dict, root: str | Path, show_progress: bool = False) -> dict:
    root = Path(root)
    extract_metadata.run(params, root, show_progress=show_progress)
    build_nih_map.run(params, root)
    image_stats.run(params, root, show_progress=show_progress)
    make_splits.run(params, root)
    assess_data_risk.run(params, root)
    annotation_quality.run(params, root)
    preprocess.run(params, root, show_progress=show_progress)
    for arch in params["train"]["archs"]:
        train_model.run(params, arch, root, show_progress=show_progress)
    select_and_freeze.run(params, root)
    predict_test.run(params, root)
    evaluate.run(params, root)
    gradcam_check.run(params, root)
    failure_modes.run(params, root)
    return report.run(params, root)
