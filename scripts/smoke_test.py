"""End-to-end smoke test on SYNTHETIC random-noise DICOMs (CPU, about a minute).

Proves every stage runs and the report verifies. The numbers it produces are meaningless as model
performance and are labelled as such in the generated report.

Usage: python scripts/smoke_test.py [--out /tmp/cxr-smoke]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests" / "fixtures"))

from make_synthetic import make_synthetic  # noqa: E402

from cxr_eval.config import load_params  # noqa: E402
from cxr_eval.pipeline import run_all  # noqa: E402
from cxr_eval.smoke import smoke_params  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="working folder (default: a new temp folder)")
    parser.add_argument("--patients", type=int, default=300)
    args = parser.parse_args()
    root = Path(args.out or tempfile.mkdtemp(prefix="cxr-smoke-"))
    root.mkdir(parents=True, exist_ok=True)

    make_synthetic(root / "data" / "raw", n_patients=args.patients, seed=0)
    params = smoke_params(load_params(REPO / "params.yaml"))
    params_path = root / "params_smoke.yaml"
    params_path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8", newline="\n")

    acceptance = run_all(params, root)
    print(f"smoke pipeline finished in {root}; verdict on noise images: {acceptance['primary_verdict']}")
    check = subprocess.run([sys.executable, str(REPO / "scripts" / "verify_report.py"), "--root", str(root),
                            "--params", str(params_path)], check=False)
    return check.returncode


if __name__ == "__main__":
    sys.exit(main())
