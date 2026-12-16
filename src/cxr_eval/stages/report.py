"""Stage: acceptance verdicts + REPORT.md + MODEL_CARD.md, rendered from pipeline outputs only."""

from __future__ import annotations

from pathlib import Path

from cxr_eval.config import cli_args, load_params
from cxr_eval.report.render import load_context, render_model_card, render_report
from cxr_eval.stages.common import write_json


def run(params: dict, root: str | Path = ".") -> dict:
    root = Path(root)
    ctx = load_context(params, root)
    write_json(ctx["acceptance"], root / "reports" / "eval" / "acceptance.json")
    (root / "reports" / "REPORT.md").write_text(render_report(ctx), encoding="utf-8", newline="\n")
    (root / "reports" / "MODEL_CARD.md").write_text(render_model_card(ctx), encoding="utf-8", newline="\n")
    return ctx["acceptance"]


def main() -> None:
    args = cli_args(__doc__)
    acc = run(load_params(args.params), args.root)
    for r in acc["criteria"]:
        print(f"{r['id']}: {r['status']}  {r['result']}")
    print(f"=> {acc['primary_verdict']}")
    if "original_rule" in acc:
        print(f"=> original single-threshold rule: {acc['original_rule']['primary_verdict']}")


if __name__ == "__main__":
    main()
