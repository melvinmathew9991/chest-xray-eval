"""Load params.yaml and resolve paths relative to a project root."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    _validate(params)
    return params


def resolve(params: dict[str, Any], key: str, root: str | Path = ".") -> Path:
    """Return params['paths'][key] as a path under root."""
    return Path(root) / params["paths"][key]


def _validate(params: dict[str, Any]) -> None:
    split = params["split"]
    total = split["train"] + split["val"] + split["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {total}")
    for name in ("train", "val", "test"):
        if round(split[name] * 20) != split[name] * 20:
            raise ValueError("split fractions must be multiples of 0.05 (20-fold grouping)")
    if split["group_key"] not in {"nih_patient_id", "rsna_patient_id"}:
        raise ValueError(f"unknown group_key {split['group_key']!r}")


def cli_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--root", default=".", help="project root that data paths are relative to")
    return parser.parse_args()
