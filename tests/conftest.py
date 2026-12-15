from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from make_synthetic import make_synthetic  # noqa: E402

from cxr_eval.config import load_params  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("project")
    make_synthetic(root / "data" / "raw", n_patients=120, seed=0)
    return root


@pytest.fixture()
def params() -> dict:
    return copy.deepcopy(load_params(ROOT / "params.yaml"))
