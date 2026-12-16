"""Stage: false-negative review on the intended-use test cohort.

Each test positive gets pre-declared candidate-cause tags. For every tag we compare how common it is
among false negatives vs true positives. A tag that is much more common among misses is a likely
failure mode. Tags are hypotheses for manual review, not confirmed causes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cxr_eval import viz
from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.eval.gradcam import box_area_fraction
from cxr_eval.eval.metrics import sigmoid
from cxr_eval.eval.operating_point import row_thresholds
from cxr_eval.stages.common import write_json
from cxr_eval.stages.evaluate import load_test_frame

TAG_DESCRIPTIONS = {
    "small_opacity": "radiologist boxes cover less than the 25th percentile of box area among test positives",
    "single_box": "only one radiologist box",
    "nih_not_pneumonia_like": "NIH text-mined label is not pneumonia-like (label disagreement, Sprint 4)",
    "view_pa": "PA view (lower prior of pneumonia than AP, see data risk R8)",
    "age_80_plus": "patient aged 80-100",
    "low_contrast": "pixel standard deviation in the lowest 10% of the test cohort",
}


def tag_positives(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    pos = frame[frame["label"] == 1].copy()
    pos["box_fraction"] = [box_area_fraction([list(b) for b in boxes], int(r), int(c))
                           for boxes, r, c in zip(pos["boxes"], pos["rows"], pos["cols"], strict=True)]
    small_cut = np.percentile(pos["box_fraction"], cfg["small_opacity_percentile"]) if len(pos) else 0
    contrast_cut = np.percentile(frame["px_std"], cfg["low_contrast_percentile"]) if len(frame) else 0
    pos["small_opacity"] = pos["box_fraction"] < small_cut
    pos["single_box"] = pos["n_boxes"] == 1
    if "nih_pneumonia_like" in pos and pos["nih_pneumonia_like"].notna().any():
        pos["nih_not_pneumonia_like"] = pos["nih_pneumonia_like"] == 0
    pos["view_pa"] = pos["view"] == "PA"
    pos["age_80_plus"] = pos["age"] >= 80
    pos["low_contrast"] = pos["px_std"] < contrast_cut
    return pos


def enrichment(pos: pd.DataFrame) -> list[dict]:
    fn, tp = pos[pos["pred"] == 0], pos[pos["pred"] == 1]
    rows = []
    for tag, desc in TAG_DESCRIPTIONS.items():
        if tag not in pos:
            rows.append({"tag": tag, "description": desc, "status": "not evaluated (input unavailable)"})
            continue
        fn_share = float(fn[tag].mean()) if len(fn) else float("nan")
        tp_share = float(tp[tag].mean()) if len(tp) else float("nan")
        ratio = fn_share / tp_share if tp_share and np.isfinite(tp_share) and tp_share > 0 else float("nan")
        rows.append({"tag": tag, "description": desc, "fn_count": int(fn[tag].sum()), "fn_share": round(fn_share, 4),
                     "tp_share": round(tp_share, 4), "enrichment_fn_over_tp": round(ratio, 3)})
    return rows


def run(params: dict, root: str | Path = ".") -> dict:
    viz.apply_style()
    root = Path(root)
    op = json.loads((root / "reports" / "frozen" / "operating_point.json").read_text())
    frame = load_test_frame(params, op["selected_arch"], root)
    stats = pd.read_parquet(resolve(params, "image_stats", root), columns=["patientId", "px_std"])
    frame = frame.merge(stats, on="patientId", how="left", validate="one_to_one")
    agreement_path = resolve(params, "annotation_agreement", root)
    if agreement_path.exists():
        agree = pd.read_parquet(agreement_path)
        if "nih_pneumonia_like" in agree:
            frame = frame.merge(agree[["patientId", "nih_pneumonia_like"]], on="patientId", how="left")
    frame["pred"] = (sigmoid(frame["logit_clean"].to_numpy() / op["temperature"])
                     >= row_thresholds(frame, op)).astype(int)

    pos = tag_positives(frame, params["failure"])
    rows = enrichment(pos)
    fn = pos[pos["pred"] == 0]
    tag_cols = [t for t in TAG_DESCRIPTIONS if t in pos]
    result = {
        "selected_arch": op["selected_arch"],
        "test_positives": len(pos),
        "false_negatives": len(fn),
        "false_negatives_with_no_tag": int((~fn[tag_cols].any(axis=1)).sum()) if len(fn) else 0,
        "tags": rows,
        "note": ("Tags are candidate causes for manual review; enrichment > 1 means the tag is more common "
                 "among misses."),
    }
    out = root / "reports" / "failure"
    write_json(result, out / "failure_modes.json")
    pd.DataFrame(rows).to_csv(out / "failure_tags.csv", index=False, lineterminator="\n")

    private = root / "reports" / "private" / "false_negatives"
    private.mkdir(parents=True, exist_ok=True)
    review = fn.sort_values("logit_clean").head(params["failure"]["review_sheet_size"])
    sheet = review[["patientId", "logit_clean", *tag_cols]].assign(reviewer_cause="", notes="")
    sheet_path = private / "false_negative_review.csv"
    if not sheet_path.exists():
        sheet.to_csv(sheet_path, index=False, lineterminator="\n")
    return result


def main() -> None:
    args = cli_args(__doc__)
    r = run(load_params(args.params), args.root)
    print(f"{r['false_negatives']} false negatives of {r['test_positives']} test positives")


if __name__ == "__main__":
    main()
