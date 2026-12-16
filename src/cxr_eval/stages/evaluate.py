"""Stage: bench tests for AC-1..AC-8 on the intended-use test cohort -> reports/eval/evaluation.json + figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cxr_eval import viz
from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.eval import bench
from cxr_eval.eval import metrics as m
from cxr_eval.eval.operating_point import ORIGINAL, row_thresholds, uses_deviation
from cxr_eval.stages.common import write_json
from cxr_eval.stages.predict_test import conditions
from cxr_eval.stages.train_model import paths_for


def load_test_frame(params: dict, arch: str, root: str | Path) -> pd.DataFrame:
    splits = pd.read_parquet(resolve(params, "splits", root))
    test = splits[(splits["split"] == "test") & splits["in_intended_use"]]
    preds = pd.read_parquet(paths_for(params, arch, root)["test_pred"])
    return test.merge(preds, on="patientId", validate="one_to_one").reset_index(drop=True)


def fig_roc(curves: dict[str, pd.DataFrame], op: tuple[float, float], path: Path) -> None:
    fig, ax = viz.plt.subplots(figsize=(4.6, 4.2))
    for (name, curve), color in zip(curves.items(), (viz.BLUE, viz.ORANGE), strict=False):
        ax.plot(curve["fpr"], curve["tpr"], color=color, linewidth=2, label=name)
    ax.plot([0, 1], [0, 1], color=viz.GRID, linewidth=1, linestyle="--")
    ax.scatter([op[0]], [op[1]], s=60, color=viz.TEXT, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(f"Frozen threshold\nsens {op[1]:.2f}, spec {1 - op[0]:.2f}", op, xytext=(12, -28),
                textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("False-positive rate (1 − specificity)")
    ax.set_ylabel("Sensitivity")
    ax.set_title("ROC on held-out test (intended-use cohort)")
    ax.grid(True, axis="both")
    ax.legend(loc="lower right")
    viz.save(fig, path)


def fig_reliability(raw: list[dict], scaled: list[dict], path: Path) -> None:
    fig, ax = viz.plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.GRID, linewidth=1, linestyle="--", label="Perfect calibration")
    for rows, name, color in ((raw, "Raw", viz.ORANGE), (scaled, "Temperature-scaled", viz.BLUE)):
        ax.plot([r["mean_predicted"] for r in rows], [r["observed_rate"] for r in rows], marker="o", markersize=5,
                linewidth=2, color=color, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability (bin)")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("Reliability diagram (test)")
    ax.grid(True, axis="both")
    ax.legend(loc="upper left")
    viz.save(fig, path)


def fig_subgroups(rows: list[dict], overall: float, gap: float, path: Path) -> None:
    rows = [r for r in rows if r["evaluable"]]
    if not rows:
        return
    fig, ax = viz.plt.subplots(figsize=(6.0, 0.42 * len(rows) + 1.2))
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows, strict=True):
        s = r["sensitivity"]
        ax.plot([s["ci_lower"], s["ci_upper"]], [y, y], color=viz.BLUE, linewidth=2)
        ax.scatter([s["point"]], [y], s=40, color=viz.BLUE if r["ac4_pass"] else viz.ORANGE, zorder=5,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"{s['point']:.2f}" + ("" if r["ac4_pass"] else "  below limit"), (s["ci_upper"], y),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.axvline(overall, color=viz.TEXT_2, linewidth=1)
    ax.axvline(overall - gap, color=viz.TEXT_2, linewidth=1, linestyle="--")
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.text(overall, -0.85, " overall", fontsize=8, color=viz.TEXT_2)
    ax.text(overall - gap, -0.85, "limit (overall − 0.05) ", fontsize=8, color=viz.TEXT_2, ha="right")
    ax.set_yticks(ys, [r["subgroup"] for r in rows])
    ax.set_xlabel("Sensitivity at frozen threshold (95% CI)")
    ax.set_title("Subgroup sensitivity (AC-4)")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    viz.save(fig, path)


def run(params: dict, root: str | Path = ".") -> dict:
    viz.apply_style()
    root = Path(root)
    op = json.loads((root / "reports" / "frozen" / "operating_point.json").read_text())
    cfg, crit = params["eval"], params["eval"]["criteria"]
    arch, temp = op["selected_arch"], op["temperature"]
    frame = load_test_frame(params, arch, root)
    thr = row_thresholds(frame, op)
    seed, n_boot = params["seed"], cfg["n_boot"]

    overall = bench.headline(frame, "logit_clean", temp, thr, n_boot, seed, cfg["ece_bins"])
    groups = bench.subgroups(frame, "logit_clean", temp, thr, params["cohorts"], overall, crit["subgroup_max_gap"],
                             n_boot, seed)
    conds = list(conditions(params))
    robust = bench.robustness(frame, conds, temp, thr, crit["robust_sensitivity_drop_max"],
                              crit["robust_auroc_drop_max"], n_boot, seed)

    original = None
    if uses_deviation(op):  # the change rule requires the original single-threshold criteria to be reported too
        thr0 = row_thresholds(frame, op, ORIGINAL)
        overall0 = bench.headline(frame, "logit_clean", temp, thr0, n_boot, seed, cfg["ece_bins"])
        original = {
            "rule": "single global threshold (original section 4)",
            "threshold_probability": op["threshold_probability"],
            "overall": overall0,
            "subgroups": bench.subgroups(frame, "logit_clean", temp, thr0, params["cohorts"], overall0,
                                         crit["subgroup_max_gap"], n_boot, seed),
            "robustness": bench.robustness(frame, conds, temp, thr0, crit["robust_sensitivity_drop_max"],
                                           crit["robust_auroc_drop_max"], n_boot, seed),
        }

    secondary = {}
    for other in op["secondary_archs"]:
        f2 = load_test_frame(params, other, root)
        y2 = f2["label"].to_numpy()
        secondary[other] = {"auroc": bench._ci(lambda w, y2=y2, f2=f2: m.auroc(y2, f2["logit_clean"].to_numpy(), w),
                                               f2["group_id"].to_numpy(), n_boot, seed),
                            "note": "reported only; not used for any decision"}

    splits = pd.read_parquet(resolve(params, "splits", root))
    result = {
        "selected_arch": arch, "temperature": temp, "threshold_mode": op.get("threshold_mode", "global"),
        "threshold_probability": op["threshold_probability"], "threshold_by_view": op.get("threshold_by_view"),
        "cohort": "test split, intended-use (age 18-100, PA/AP)",
        "overall": overall,
        "subgroups": groups,
        "robustness": robust,
        "false_positive_rate_by_negative_class": bench.false_positive_by_negative_class(frame, "logit_clean", temp,
                                                                                      thr),
        "metadata_only_baseline_test": bench.metadata_baseline_auroc(splits, params["cohorts"]["views"], "test"),
        "secondary_models": secondary,
    }
    if original is not None:
        result["original_rule"] = original

    out = root / "reports" / "eval"
    write_json(result, out / "evaluation.json")
    figs = root / "reports" / "figures" / "eval"
    y = frame["label"].to_numpy()
    prob = m.sigmoid(frame["logit_clean"].to_numpy() / temp)
    curves = {arch: bench.roc_points(y, prob)}
    for other in op["secondary_archs"]:
        f2 = load_test_frame(params, other, root)
        curves[other] = bench.roc_points(f2["label"].to_numpy(), m.sigmoid(f2["logit_clean"].to_numpy()))
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, curve in curves.items():
        curve.to_csv(tables / f"roc_{name}.csv", index=False, lineterminator="\n")
    fig_roc(curves, (1 - overall["specificity"]["point"], overall["sensitivity"]["point"]), figs / "roc.png")
    raw_tab = m.reliability_table(y, m.sigmoid(frame["logit_clean"].to_numpy()), cfg["ece_bins"])
    scaled_tab = m.reliability_table(y, prob, cfg["ece_bins"])
    pd.DataFrame(raw_tab).assign(kind="raw").pipe(lambda d: pd.concat([d, pd.DataFrame(scaled_tab).assign(
        kind="temperature_scaled")])).to_csv(tables / "reliability.csv", index=False, lineterminator="\n")
    fig_reliability(raw_tab, scaled_tab, figs / "reliability.png")
    fig_subgroups(groups, overall["sensitivity"]["point"], crit["subgroup_max_gap"], figs / "subgroup_sensitivity.png")
    pd.DataFrame([{k: (v["point"] if isinstance(v, dict) else v) for k, v in r.items()} for r in groups]).to_csv(
        tables / "subgroups.csv", index=False, lineterminator="\n")
    pd.DataFrame(robust).to_csv(tables / "robustness.csv", index=False, lineterminator="\n")
    return result


def main() -> None:
    args = cli_args(__doc__)
    r = run(load_params(args.params), args.root)
    o = r["overall"]
    print(f"{r['selected_arch']}: AUROC {o['auroc']['point']} sens {o['sensitivity']['point']} "
          f"spec {o['specificity']['point']}")


if __name__ == "__main__":
    main()
