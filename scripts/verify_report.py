"""Check that REPORT.md, MODEL_CARD.md and acceptance.json match the pipeline outputs exactly.

Re-renders all three from the JSON files the stages wrote and compares them with what is on disk.
Also checks that the acceptance thresholds in params.yaml still equal the locked document.
Exit code 0 = everything matches.

Usage: python scripts/verify_report.py [--root .] [--params params.yaml]
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cxr_eval.config import load_params  # noqa: E402
from cxr_eval.report.criteria_lock import check_locked  # noqa: E402
from cxr_eval.report.render import load_context, render_model_card, render_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    root = Path(args.root)
    params = load_params(args.params)
    ok = True

    problems = check_locked(params, Path(__file__).resolve().parents[1] / "docs" / "ACCEPTANCE_CRITERIA.md")
    for p in problems:
        print(f"CRITERIA DRIFT: {p}")
    ok &= not problems

    ctx = load_context(params, root)
    expected = {"reports/REPORT.md": render_report(ctx), "reports/MODEL_CARD.md": render_model_card(ctx),
                "reports/eval/acceptance.json": json.dumps(ctx["acceptance"], indent=2, sort_keys=True) + "\n"}
    for rel, text in expected.items():
        path = root / rel
        if not path.exists():
            print(f"MISSING: {rel}")
            ok = False
            continue
        actual = path.read_text(encoding="utf-8")
        if actual != text:
            ok = False
            print(f"MISMATCH: {rel}")
            sys.stdout.writelines(difflib.unified_diff(actual.splitlines(True), text.splitlines(True),
                                                       "on disk", "re-rendered", n=1))
        else:
            print(f"OK: {rel} matches the pipeline outputs")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
