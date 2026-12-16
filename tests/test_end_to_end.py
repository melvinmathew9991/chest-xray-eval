"""Whole pipeline on synthetic data: every stage runs, the test set is scored after freezing,
the report is generated from outputs only and passes the verifier."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cxr_eval.config import load_params
from cxr_eval.pipeline import run_all
from cxr_eval.smoke import smoke_params

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    from make_synthetic import make_synthetic

    root = tmp_path_factory.mktemp("e2e")
    make_synthetic(root / "data" / "raw", n_patients=200, seed=1)
    params = smoke_params(load_params(ROOT / "params.yaml"))
    (root / "params_smoke.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    return root, run_all(params, root)


def test_every_criterion_has_a_status(smoke_run):
    _, acceptance = smoke_run
    assert [r["id"] for r in acceptance["criteria"]] == [f"AC-{i}" for i in range(1, 10)]
    assert all(r["status"] in {"pass", "fail", "not evaluated"} for r in acceptance["criteria"])


def test_frozen_operating_point_written_before_test_scoring(smoke_run):
    root, _ = smoke_run
    frozen = root / "reports" / "frozen" / "operating_point.json"
    test_pred = root / "data" / "processed" / "predictions" / "test_densenet121.parquet"
    assert frozen.stat().st_mtime <= test_pred.stat().st_mtime
    op = json.loads(frozen.read_text())
    assert op["val_specificity_at_threshold"] >= op["target_specificity"]


def test_report_is_labelled_and_verifies(smoke_run):
    root, _ = smoke_run
    text = (root / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert text.splitlines()[2].startswith("> **Research use only")
    assert "SMOKE TEST ON SYNTHETIC" in text
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_report.py"), "--root", str(root),
                             "--params", str(root / "params_smoke.yaml")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


def test_private_outputs_stay_private(smoke_run):
    root, _ = smoke_run
    committed = [p for p in (root / "reports").rglob("*") if p.is_file() and "private" not in p.parts]
    assert not any(p.suffix == ".png" and "gradcam" in p.name for p in committed)
    gitignore = (ROOT / ".gitignore").read_text()
    assert "reports/private/" in gitignore


def test_text_outputs_use_lf_line_endings(smoke_run):
    # dvc.lock hashes exact bytes; CRLF written on Windows would not match a checkout with LF.
    root, _ = smoke_run
    text = [p for p in (root / "reports").rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".md"}]
    assert text
    assert [str(p.relative_to(root)) for p in text if b"\r\n" in p.read_bytes()] == []


def test_stages_list_shared_helpers_as_dvc_deps():
    # A stage that imports cxr_eval.stages.common must be invalidated when that file changes.
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    missing = []
    for name, stage in stages.items():
        stage = stage.get("do", stage)
        module = stage["cmd"].split("-m ")[1].split()[0]
        source = (ROOT / "src" / Path(*module.split("."))).with_suffix(".py").read_text(encoding="utf-8")
        if "cxr_eval.stages.common" in source and "src/cxr_eval/stages/common.py" not in stage["deps"]:
            missing.append(name)
    assert missing == []
