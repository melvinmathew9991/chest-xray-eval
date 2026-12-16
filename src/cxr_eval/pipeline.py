"""Run every stage in order in-process (used by the smoke test and CI; `dvc repro` is the normal way)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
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

StageCall = Callable[[dict, Path, bool], object]


def stage_calls(params: dict) -> list[tuple[str, StageCall]]:
    """Every stage as (name in dvc.yaml, call(params, root, show_progress)), in pipeline order."""
    calls: list[tuple[str, StageCall]] = [
        ("extract_metadata", lambda p, r, s: extract_metadata.run(p, r, show_progress=s)),
        ("build_nih_map", lambda p, r, s: build_nih_map.run(p, r)),
        ("image_stats", lambda p, r, s: image_stats.run(p, r, show_progress=s)),
        ("make_splits", lambda p, r, s: make_splits.run(p, r)),
        ("assess_data_risk", lambda p, r, s: assess_data_risk.run(p, r)),
        ("annotation_quality", lambda p, r, s: annotation_quality.run(p, r)),
        ("preprocess", lambda p, r, s: preprocess.run(p, r, show_progress=s)),
    ]
    for arch in params["train"]["archs"]:
        calls.append((f"train@{arch}", lambda p, r, s, arch=arch: train_model.run(p, arch, r, show_progress=s)))
    calls += [
        ("select_and_freeze", lambda p, r, s: select_and_freeze.run(p, r)),
        ("predict_test", lambda p, r, s: predict_test.run(p, r)),
        ("evaluate", lambda p, r, s: evaluate.run(p, r)),
        ("gradcam_check", lambda p, r, s: gradcam_check.run(p, r)),
        ("failure_modes", lambda p, r, s: failure_modes.run(p, r)),
        ("report", lambda p, r, s: report.run(p, r)),
    ]
    return calls


def run_all(params: dict, root: str | Path, show_progress: bool = False,
            stage_hook: Callable[[str, dict], tuple[dict, AbstractContextManager]] | None = None) -> dict:
    """Run every stage; returns the report stage's acceptance verdicts.

    stage_hook(name, params) -> (params for that stage, context to run it in) lets a test observe what each
    stage reads; by default every stage gets params unchanged.
    """
    root = Path(root)
    result: object = None
    for name, call in stage_calls(params):
        stage_params, context = stage_hook(name, params) if stage_hook else (params, nullcontext())
        with context:
            result = call(stage_params, root, show_progress)
    if not isinstance(result, dict):
        raise TypeError("the report stage did not return the acceptance verdicts")
    return result
