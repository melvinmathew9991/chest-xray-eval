"""Turn evaluation outputs into pass / fail / not-evaluated verdicts for AC-1..AC-9.

A criterion is never marked as passed when its input is missing.
"""

from __future__ import annotations

PASS, FAIL, NOT_EVALUATED = "pass", "fail", "not evaluated"


def _status(ok: bool | None) -> str:
    return NOT_EVALUATED if ok is None else (PASS if ok else FAIL)


def verdicts(evaluation: dict | None, gradcam: dict | None, crit: dict) -> dict:
    rows = []

    def add(ac: str, name: str, kind: str, target: str, result: str, ok: bool | None) -> None:
        rows.append({"id": ac, "criterion": name, "type": kind, "target": target, "result": result,
                     "status": _status(ok)})

    if evaluation is None:
        for ac, name, kind in (("AC-1", "Sensitivity", "Primary"), ("AC-2", "Specificity", "Primary"),
                               ("AC-3", "AUROC", "Secondary"), ("AC-4", "Subgroup sensitivity", "Primary"),
                               ("AC-5", "Subgroup AUROC", "Secondary"), ("AC-6", "Calibration (ECE)", "Secondary"),
                               ("AC-7", "Robustness: noise", "Secondary"), ("AC-8", "Robustness: contrast", "Secondary")):
            add(ac, name, kind, "", "no evaluation output", None)
    else:
        o = evaluation["overall"]
        s, sp, au, ece = o["sensitivity"], o["specificity"], o["auroc"], o["ece_temperature_scaled"]
        add("AC-1", "Sensitivity at frozen threshold", "Primary",
            f"≥ {crit['sensitivity_min']} and CI lower ≥ {crit['sensitivity_ci_lower_min']}",
            f"{s['point']:.3f} (95% CI {s['ci_lower']:.3f}–{s['ci_upper']:.3f})",
            s["point"] >= crit["sensitivity_min"] and s["ci_lower"] >= crit["sensitivity_ci_lower_min"])
        add("AC-2", "Specificity at frozen threshold", "Primary", f"≥ {crit['specificity_min']}",
            f"{sp['point']:.3f} (95% CI {sp['ci_lower']:.3f}–{sp['ci_upper']:.3f})",
            sp["point"] >= crit["specificity_min"])
        add("AC-3", "AUROC", "Secondary", f"≥ {crit['auroc_min']}",
            f"{au['point']:.3f} (95% CI {au['ci_lower']:.3f}–{au['ci_upper']:.3f})", au["point"] >= crit["auroc_min"])

        evaluable = [g for g in evaluation["subgroups"] if g["evaluable"]]
        for ac, key, gap_key, name, kind in (("AC-4", "ac4_pass", "sensitivity_gap", "Subgroup sensitivity", "Primary"),
                                             ("AC-5", "ac5_pass", "auroc_gap", "Subgroup AUROC", "Secondary")):
            if not evaluable:
                add(ac, name, kind, f"each ≥ overall − {crit['subgroup_max_gap']}", "no evaluable subgroup", None)
                continue
            worst = min(evaluable, key=lambda g, gk=gap_key: g[gk])
            failing = [g["subgroup"] for g in evaluable if not g[key]]
            result = f"worst gap {worst[gap_key]:+.3f} ({worst['subgroup']}); {len(evaluable)} evaluable"
            if failing:
                result += f"; below limit: {', '.join(failing)}"
            add(ac, name, kind, f"each ≥ overall − {crit['subgroup_max_gap']}", result, not failing)

        add("AC-6", "Calibration (ECE, temperature-scaled)", "Secondary", f"≤ {crit['ece_max']}",
            f"{ece['point']:.3f} (95% CI {ece['ci_lower']:.3f}–{ece['ci_upper']:.3f})", ece["point"] <= crit["ece_max"])

        robust = {r["condition"]: r for r in evaluation["robustness"]}
        noise = [r for c, r in robust.items() if c.startswith("noise")]
        contrast = [r for c, r in robust.items() if c.startswith("contrast")]
        target = f"sens drop ≤ {crit['robust_sensitivity_drop_max']}, AUROC drop ≤ {crit['robust_auroc_drop_max']}"
        for ac, name, rs in (("AC-7", "Robustness: Gaussian noise", noise), ("AC-8", "Robustness: contrast", contrast)):
            if not rs:
                add(ac, name, "Secondary", target, "not run", None)
                continue
            result = "; ".join(f"{r['condition']}: sens drop {r['sensitivity_drop']:+.3f}, "
                               f"AUROC drop {r['auroc_drop']:+.3f}" for r in rs)
            add(ac, name, "Secondary", target, result, all(r["pass"] for r in rs))

    if gradcam is None or gradcam.get("pointing_game_hit_rate") is None:
        add("AC-9", "Grad-CAM pointing game", "Secondary", f"≥ {crit['pointing_game_min']}",
            "no Grad-CAM output", None)
    else:
        hit = gradcam["pointing_game_hit_rate"]
        add("AC-9", "Grad-CAM pointing game", "Secondary", f"≥ {crit['pointing_game_min']}",
            f"{hit:.3f} on {gradcam['true_positives_with_boxes']} true positives "
            f"(random-point chance {gradcam['pointing_game_chance_rate']:.3f})", hit >= crit["pointing_game_min"])

    primary = [r for r in rows if r["type"] == "Primary"]
    if any(r["status"] == NOT_EVALUATED for r in primary):
        overall = "incomplete: a primary criterion was not evaluated"
    elif all(r["status"] == PASS for r in primary):
        overall = "meets primary criteria"
    else:
        overall = "does not meet primary criteria"
    return {"criteria": rows, "primary_verdict": overall}
