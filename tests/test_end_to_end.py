"""Whole pipeline on synthetic data: every stage runs, the test set is scored after freezing,
the report is generated from outputs only and passes the verifier."""

from __future__ import annotations

import ast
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
    # Unfilled manual review sheets are reported as not evaluated, never as a result.
    assert "Manual review of random Grad-CAM maps: not evaluated (review sheet not filled)." in text
    assert "Manual review of the most confident misses: not evaluated (review sheet not filled)." in text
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


def _module_file(name: str) -> Path | None:
    base = ROOT / "src" / Path(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def _imported_files(path: Path, seen: set[Path]) -> set[Path]:
    """Project source files imported by path, directly or through other project modules."""
    if path in seen:
        return seen
    seen.add(path)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names: list[str] = []
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cxr_eval"):
            names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names if alias.name.startswith("cxr_eval")]
        for name in names:
            if (found := _module_file(name)) is not None:
                _imported_files(found, seen)
    return seen


def test_stages_list_every_imported_module_as_dvc_dep():
    # A stage must be invalidated when any project file its code imports changes.
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    missing = []
    for name, stage in stages.items():
        stage = stage.get("do", stage)
        module = _module_file(stage["cmd"].split("-m ")[1].split()[0])
        for path in _imported_files(module, set()):
            rel = path.relative_to(ROOT).as_posix()
            covered = any(rel == dep or rel.startswith(dep.rstrip("/") + "/") for dep in stage["deps"])
            if path.name != "__init__.py" and not covered:
                missing.append(f"{name}: {rel}")
    assert missing == []
