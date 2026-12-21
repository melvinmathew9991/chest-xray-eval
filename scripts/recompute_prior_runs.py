"""Recompute the headline test metrics of earlier runs at full precision, for the report's prior-run section.

The saved snapshots in reports/runs/ hold values rounded to 4 decimals. Rounding those again to 3 decimals for the
report can give the wrong third decimal (v1's specificity CI bound 0.719463 was stored as 0.7195 and printed as
0.720). This script recomputes the same numbers from that run's own test predictions with the pipeline's own code
and the snapshot's own settings, and writes reports/runs/<run>/overall_full_precision.json beside the snapshot.
The snapshot files themselves are never changed.

Fails loudly unless every input matches the snapshot's dvc.lock by MD5 (the split file and the run's test
predictions, which DVC keeps in its cache) and every recomputed value equals the stored one at 4 decimals.

Usage: python scripts/recompute_prior_runs.py [--root .] [--cache <DVC cache dir>]
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cxr_eval.config import load_params  # noqa: E402
from cxr_eval.eval import bench  # noqa: E402
from cxr_eval.report.render import FULL_PRECISION_FILE, check_full_precision  # noqa: E402
from cxr_eval.stages.common import write_json  # noqa: E402

SPLITS = "data/processed/splits.parquet"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_dir(root: Path) -> Path:
    """DVC cache directory from .dvc/config.local, then .dvc/config; default .dvc/cache."""
    for name in ("config.local", "config"):
        cfg = configparser.ConfigParser()
        cfg.read(root / ".dvc" / name)
        if cfg.has_option("cache", "dir"):
            return Path(cfg.get("cache", "dir"))
    return root / ".dvc" / "cache"


def locked_md5(lock: dict, stage: str, path: str) -> str:
    for out in lock["stages"][stage]["outs"]:
        if out["path"] == path:
            return out["md5"]
    raise KeyError(f"{path} is not an output of stage {stage} in the snapshot's dvc.lock")


def recompute(root: Path, rel: str, cache: Path) -> dict:
    run = root / rel
    op = json.loads((run / "operating_point.json").read_text(encoding="utf-8"))
    stored = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))["overall"]
    params = yaml.safe_load((run / "params.yaml").read_text(encoding="utf-8"))
    lock = yaml.safe_load((run / "dvc.lock").read_text(encoding="utf-8"))
    if op.get("threshold_mode", "global") != "global":
        raise ValueError(f"{rel}: only runs with a single global threshold are supported")

    splits_md5 = locked_md5(lock, "make_splits", SPLITS)
    if md5(root / SPLITS) != splits_md5:
        raise ValueError(f"{rel}: {SPLITS} differs from the split this run was scored on")
    arch = op["selected_arch"]
    pred_rel = f"data/processed/predictions/test_{arch}.parquet"
    pred_md5 = locked_md5(lock, "predict_test", pred_rel)
    pred_path = cache / "files" / "md5" / pred_md5[:2] / pred_md5[2:]
    if not pred_path.exists():
        raise FileNotFoundError(f"{rel}: {pred_rel} ({pred_md5}) is not in the DVC cache at {cache}")
    if md5(pred_path) != pred_md5:
        raise ValueError(f"{rel}: cached {pred_rel} does not match its MD5")

    splits = pd.read_parquet(root / SPLITS)
    test = splits[(splits["split"] == "test") & splits["in_intended_use"]]
    frame = test.merge(pd.read_parquet(pred_path), on="patientId", validate="one_to_one").reset_index(drop=True)
    cfg = params["eval"]
    full = bench.headline(frame, "logit_clean", op["temperature"], op["threshold_probability"], cfg["n_boot"],
                          params["seed"], cfg["ece_bins"])
    if full["confusion"] != stored["confusion"]:
        raise ValueError(f"{rel}: confusion matrix {full['confusion']} != stored {stored['confusion']}")
    result = {
        "note": "Full-precision recomputation of this run's headline test metrics; evaluation.json is unchanged.",
        "method": "cxr_eval.eval.bench.headline on the run's own test predictions, temperature, threshold, "
                  "seed, n_boot and ece_bins",
        "inputs": {SPLITS: splits_md5, pred_rel: pred_md5},
        "overall": {k: full[k] for k in stored if isinstance(stored[k], dict) and "point" in stored[k]},
    }
    check_full_precision(stored, result["overall"], rel)  # every value must round to the stored one
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--cache", default=None, help="DVC cache directory (default: from .dvc/config.local or config)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    cache = Path(args.cache) if args.cache else cache_dir(root)
    for rel in load_params(root / "params.yaml")["report"]["prior_test_runs"]:
        result = recompute(root, rel, cache)
        write_json(result, root / rel / FULL_PRECISION_FILE)
        print(f"{rel}: {len(result['overall'])} metrics recomputed; all match the snapshot at 4 decimals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
