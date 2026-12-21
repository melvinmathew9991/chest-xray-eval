"""Render reports/REPORT.md and reports/MODEL_CARD.md from the pipeline's JSON outputs only.

Every number in both documents is read from a file written by a pipeline stage. Nothing is typed in
by hand, so `scripts/verify_report.py` can re-render and compare.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from cxr_eval.report.acceptance import verdicts

DISCLAIMER = "> **Research use only. Not a medical device. Not for clinical decision-making.**"

SOURCES = {
    "split": "reports/data/split_summary.json",
    "risk": "reports/data/risk_assessment.json",
    "mapping": "reports/data/nih_mapping_check.json",
    "annotation": "reports/annotation/annotation_quality.json",
    "op": "reports/frozen/operating_point.json",
    "evaluation": "reports/eval/evaluation.json",
    "gradcam": "reports/eval/gradcam.json",
    "failure": "reports/failure/failure_modes.json",
}


def _load(root: Path, rel: str) -> dict | None:
    path = root / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_context(params: dict, root: Path) -> dict:
    ctx: dict = {k: _load(root, v) for k, v in SOURCES.items()}
    ctx["histories"] = {a: _load(root, f"reports/training/history_{a}.json") for a in params["train"]["archs"]}
    ctx["acceptance"] = verdicts(ctx["evaluation"], ctx["gradcam"], params["eval"]["criteria"])
    ev, gc = ctx["evaluation"], ctx["gradcam"]
    if ev and "original_rule" in ev:  # deviation D-1: the original criteria are still reported as pass/fail
        ev0 = {**ev, **{k: ev["original_rule"][k] for k in ("overall", "subgroups", "robustness")}}
        gc0 = {**gc, **gc["original_rule"]} if gc and "original_rule" in gc else None
        original = verdicts(ev0, gc0, params["eval"]["criteria"])
        original["rule"] = ev["original_rule"]["rule"]
        ctx["acceptance"]["original_rule"] = original
    ctx["review"] = manual_review_counts(root)
    ctx["fn_review"] = manual_review_counts(root, REVIEW_SHEETS["false_negatives"])
    ctx["prior_runs"] = load_prior_runs(root, params["report"]["prior_test_runs"])
    ctx["params"] = params
    return ctx


# Full-precision recomputation of an earlier run's headline metrics, beside its snapshot (see load_prior_runs).
FULL_PRECISION_FILE = "overall_full_precision.json"


def load_prior_runs(root: Path, folders: list[str]) -> list[dict]:
    """Saved results of earlier runs that scored the same test split, oldest first. A missing file is an error:
    the report must never claim a single test scoring because a snapshot went missing."""
    runs = []
    for rel in folders:
        files = {name: root / rel / f"{name}.json" for name in ("evaluation", "acceptance")}
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"prior test run {rel}: missing {', '.join(missing)}")
        run = {"name": Path(rel).name, "path": rel,
               **{k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items()}}
        full_path = root / rel / FULL_PRECISION_FILE
        if full_path.exists():  # written by scripts/recompute_prior_runs.py; the snapshot itself is unchanged
            full = json.loads(full_path.read_text(encoding="utf-8"))["overall"]
            check_full_precision(run["evaluation"]["overall"], full, rel)
            run["evaluation"] = {**run["evaluation"], "overall": {**run["evaluation"]["overall"], **full}}
        runs.append(run)
    return runs


def check_full_precision(stored: dict, full: dict, rel: str) -> None:
    """Every full-precision value must round to the snapshot's stored 4-decimal value; anything else is an error."""
    for metric, d in full.items():
        if metric not in stored:
            raise ValueError(f"{rel}: {FULL_PRECISION_FILE} has {metric}, which the snapshot does not")
        for key in ("point", "ci_lower", "ci_upper"):
            if round(d[key], 4) != stored[metric][key]:
                raise ValueError(f"{rel}: {metric}.{key} {d[key]} does not round to the stored "
                                 f"{stored[metric][key]}")


def _prior_runs_section(prior: list[dict], ev: dict | None) -> list[str]:
    """Report subsection: the pre-registered run's test results, then every scoring of the same test split."""
    first = prior[0]
    o, acc = first["evaluation"]["overall"], first["acceptance"]
    L = [f"### Pre-registered run ({first['name']}): first scoring of the test split", "",
         f"Trained and frozen under the original plan, with the original single threshold, and scored before any test "
         f"result had been seen, so this is the unbiased test estimate. Model {first['evaluation']['selected_arch']}: "
         f"AUROC {ci(o['auroc'])}, sensitivity {ci(o['sensitivity'])}, specificity {ci(o['specificity'])}, "
         f"ECE (temperature-scaled) {ci(o['ece_temperature_scaled'])}. Verdict: {acc['primary_verdict']}"
         f"{_failed_text(acc['criteria'])}. Saved in `{first['path']}/`.", "",
         "Every scoring of the same test split (each run's own decision rule):", "",
         "| Run | Model | AUROC (95% CI) | Sensitivity | Specificity | Criteria not met |", "|---|---|---|---|---|---|"]
    rows = [(r["name"], r["evaluation"], r["acceptance"]) for r in prior]
    if ev:
        rows.append(("this run", ev, None))
    for name, e, a in rows:
        failed = ", ".join(c["id"] for c in a["criteria"] if c["status"] == "fail") if a else "see table above"
        L.append(f"| {name} | {e['selected_arch']} | {ci(e['overall']['auroc'])} | "
                 f"{f(e['overall']['sensitivity']['point'])} | {f(e['overall']['specificity']['point'])} | "
                 f"{failed or 'none'} |")
    return L + [""]


def _prior_runs_sentence(prior: list[dict]) -> str:
    """Methods sentence on how often the test split was scored."""
    if not prior:
        return "The test set was scored once after freezing."
    names = ", ".join(r["name"] for r in prior)
    return (f"This model's test predictions were made once, after freezing. The same test split had already been "
            f"scored for {len(prior)} earlier run(s) ({names}), and the training changes in this run were chosen after "
            f"seeing those results, so its test estimates are somewhat optimistic. The pre-registered run "
            f"({prior[0]['name']}) was frozen and scored before any test result was seen; its results are in §4.")


# Owner-filled review sheets (private): path relative to the root, and the column the reviewer fills.
REVIEW_SHEETS = {
    "gradcam": ("reports/private/gradcam_review.csv", "category"),
    "false_negatives": ("reports/private/false_negatives/false_negative_review.csv", "reviewer_cause"),
}


def manual_review_counts(root: Path, sheet_spec: tuple[str, str] = REVIEW_SHEETS["gradcam"]) -> dict:
    """Counts from a manual review sheet. An unfilled sheet is "not evaluated", never a result."""
    rel, column = sheet_spec
    path = root / rel
    if not path.exists():
        return {"status": "not run"}
    sheet = pd.read_csv(path, dtype=str).fillna("")
    if column not in sheet.columns:
        raise ValueError(f"review sheet {path} has no '{column}' column")
    filled = sheet[sheet[column].str.strip() != ""]
    if filled.empty:
        return {"status": "not evaluated (review sheet not filled)", "sample_size": len(sheet)}
    return {"status": "done", "reviewed": len(filled), "sample_size": len(sheet),
            "counts": filled[column].str.strip().value_counts().to_dict()}


def f(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def ci(d: dict | None, digits: int = 3) -> str:
    if not d:
        return "—"
    return f"{d['point']:.{digits}f} ({d['ci_lower']:.{digits}f}–{d['ci_upper']:.{digits}f})"


def _threshold_text(op: dict) -> str:
    """The frozen decision rule, in words."""
    by_view = op.get("threshold_by_view") if op["threshold_mode"] == "per_view" else None
    if not by_view:
        return f"probability ≥ {f(op['threshold_probability'], 4)}"
    return ("per-view thresholds (deviation D-1): " + ", ".join(f"{v} ≥ {f(t, 4)}" for v, t in by_view.items())
            + f"; original single threshold {f(op['threshold_probability'], 4)}")


def _view_threshold_ratio(op: dict | None) -> tuple[str, float] | None:
    """For the per-view rule: ('AP ≥ 0.4036 vs PA ≥ 0.0504', ratio of the highest to the lowest threshold)."""
    by_view = op.get("threshold_by_view") if op and op["threshold_mode"] == "per_view" else None
    if not by_view or len(by_view) < 2 or min(by_view.values()) <= 0:
        return None
    hi, lo = max(by_view, key=by_view.get), min(by_view, key=by_view.get)
    return f"{hi} ≥ {f(by_view[hi], 4)} vs {lo} ≥ {f(by_view[lo], 4)}", by_view[hi] / by_view[lo]


def _view_tag_caveat(op: dict | None) -> str | None:
    """Deviation D-1 needs a correct view label for every image at use; say so, with the size of the threshold gap."""
    vt = _view_threshold_ratio(op)
    if vt is None:
        return None
    text, ratio = vt
    return (f"The per-view rule (deviation D-1) needs a correct view label (PA/AP, from the DICOM header) for every image "
            f"at use: the thresholds differ about {ratio:.0f}-fold ({text}), so a wrong label applies the wrong threshold, "
            "and an image without a valid label cannot be scored.")


def prevalence(counts: dict) -> float | None:
    """Prevalence from the split counts, not the stored 4-decimal value, so it is rounded only once when printed
    (3,907 / 17,722 = 0.22046 is stored as 0.2205, which would print as 0.221)."""
    return counts["positives"] / counts["images"] if counts.get("images") else counts.get("prevalence")


def predictive_values(sens: float, spec: float, prevalence: float) -> tuple[float, float]:
    """(PPV, NPV) at a given prevalence, by Bayes' rule from sensitivity and specificity."""
    tp, fp = sens * prevalence, (1 - spec) * (1 - prevalence)
    tn, fn = spec * (1 - prevalence), (1 - sens) * prevalence
    return tp / (tp + fp), tn / (tn + fn)


def _predictive_text(o: dict, prevalences: list[float]) -> str:
    """Measured PPV/NPV at the test prevalence, then PPV/NPV at the illustrative prevalences in params."""
    text = (f"At the test prevalence ({f(o['positives'] / o['n'])}): PPV {ci(o['ppv'])}, NPV {ci(o['npv'])}."
            if "ppv" in o else "")
    if prevalences:
        sens, spec = o["sensitivity"]["point"], o["specificity"]["point"]
        parts = []
        for prev in prevalences:
            ppv, npv = predictive_values(sens, spec, prev)
            parts.append(f"at {prev:.0%}: PPV {f(ppv)}, NPV {f(npv)}")
        text += (" With the same sensitivity and specificity at an assumed worklist prevalence (Bayes' rule, "
                 "illustrative): " + "; ".join(parts) + ".")
    return text.strip()


def _gap_ci(g: dict, key: str) -> str:
    """'-0.029 (-0.081–0.020)' when the paired CI is present, else the point gap."""
    lo, hi = g.get(f"{key}_ci_lower"), g.get(f"{key}_ci_upper")
    if lo is None or hi is None:
        return f"{g[key]:+.3f}"
    return f"{g[key]:+.3f} ({lo:+.3f} to {hi:+.3f})"


def _unsettled_checks(ev: dict, crit: dict) -> list[str]:
    """Subgroup gaps and robustness drops whose paired 95% CI includes the criterion's limit."""
    out = []
    gap = crit["subgroup_max_gap"]
    for g in ev["subgroups"]:
        if not g["evaluable"]:
            continue
        for ac, key in (("AC-4", "sensitivity_gap"), ("AC-5", "auroc_gap")):
            lo, hi = g.get(f"{key}_ci_lower"), g.get(f"{key}_ci_upper")
            if lo is not None and hi is not None and lo < -gap < hi:
                out.append(f"{ac} {g['subgroup']}")
    limits = {"sensitivity_drop": crit["robust_sensitivity_drop_max"], "auroc_drop": crit["robust_auroc_drop_max"]}
    for r in ev["robustness"]:
        ac = "AC-7" if r["condition"].startswith("noise") else "AC-8"
        for key, limit in limits.items():
            lo, hi = r.get(f"{key}_ci_lower"), r.get(f"{key}_ci_upper")
            if lo is not None and hi is not None and lo < limit < hi:
                out.append(f"{ac} {r['condition']} {key.replace('_', ' ')}")
    return out


def _status_word(s: str) -> str:
    return {"pass": "**PASS**", "fail": "**FAIL**"}.get(s, "not evaluated")


def _loss_text(history: dict) -> str:
    """Loss, sampling and noise-augmentation settings of a training run, as one clause."""
    pw = history.get("pos_weight")
    parts = [f"BCE with pos_weight {pw}" if pw is not None else "unweighted BCE"]
    if history.get("view_balanced_sampling"):
        parts.append("view-balanced sampling (P(label) / P(label | view))")
    if history.get("noise_aug_max_sigma"):
        parts.append(f"Gaussian-noise augmentation (σ ≤ {history['noise_aug_max_sigma']})")
    return ", ".join(parts)


def render_report(ctx: dict) -> str:
    p, split, risk, ann, op = ctx["params"], ctx["split"], ctx["risk"], ctx["annotation"], ctx["op"]
    ev, gc, fm, acc = ctx["evaluation"], ctx["gradcam"], ctx["failure"], ctx["acceptance"]
    label = p.get("run_label") or ""
    L = ["# Scientific Evaluation Report: Chest X-ray Pneumonia Triage Model", "", DISCLAIMER, ""]
    if label:
        L += [f"> ⚠️ **{label}**", ""]
    L += ["Every number below is read from the pipeline's output files (`scripts/verify_report.py` re-checks this). "
          "Acceptance criteria were fixed and committed before training (`docs/ACCEPTANCE_CRITERIA.md` v1.0).", ""]

    L += ["## 1. Intended use", "",
          "Research prototype of a triage aid: from one frontal chest X-ray (PA or AP) of an adult (18–100), output a "
          "probability of lung opacity suggestive of pneumonia and a \"review sooner\" flag at a fixed threshold. "
          "Not for diagnosis, children, lateral views or any clinical use. Reference label: RSNA radiologist class "
          "`Lung Opacity` (not a confirmed clinical diagnosis).", ""]

    L += ["## 2. Data and cohorts", ""]
    if split:
        g = split["group_key_used"]
        L += [f"RSNA Pneumonia Detection Challenge training images, split 70/15/15 by **{g}**"
              + (" (pre-declared fallback; patient leakage cannot be ruled out)" if split["fallback_used"] else
                 " via RSNA's RSNA→NIH mapping") + f"; leakage check {split['leakage_check']}; "
              f"{split['groups_merged_for_duplicate_images']} patient groups merged because of identical images.", "",
              "| Split | Images (all) | Intended-use images | Positives (intended use) | Prevalence |", "|---|---|---|---|---|"]
        for s in ("train", "val", "test"):
            a, i = split["all_images"].get(s, {}), split["intended_use_cohort"].get(s, {})
            L.append(f"| {s} | {a.get('images', '—'):,} | {i.get('images', '—'):,} | {i.get('positives', '—'):,} "
                     f"| {f(prevalence(i))} |")
        L.append("")
    else:
        L += ["Data stages not run.", ""]
    if risk:
        vc, base = risk["view_confounding"], risk["metadata_only_baseline"]
        by_view = ", ".join(f"{v} {f(r)}" for v, r in vc["prevalence_by_view"].items())
        L += [f"**View confounding:** positive rate {by_view} (AP/PA ratio "
              f"{f(vc.get('prevalence_ratio_ap_over_pa'), 2)}, Cramér's V {f(vc['cramers_v'])}). A predictor using only "
              f"view reaches validation AUROC {f(base.get('val_auroc_view_only'))}; view + sex + age band "
              f"{f(base.get('val_auroc_view_sex_ageband'))}. Ages > 100: {risk['age_outliers']['age_over_max']} images "
              f"(excluded from evaluation). Exact duplicate groups: {risk['duplicates']['duplicate_groups']}.", ""]

    L += ["## 3. Methods", ""]
    hist = {a: h for a, h in ctx["histories"].items() if h}
    if hist:
        any_h = next(iter(hist.values()))
        init = "ImageNet-pretrained" if p["train"]["pretrained"] else "Randomly initialised"
        L += [f"{init} {', '.join(hist)} fine-tuned at {p['train']['image_size']} px "
              f"(PyTorch {any_h['torch_version']}, device {any_h['device']}, mixed precision {any_h['amp']}, "
              f"seed {p['seed']}), {_loss_text(any_h)}, AdamW lr {p['train']['lr']}, "
              f"up to {p['train']['epochs']} epochs with early stopping on validation AUROC. "
              f"Experiment tracking: {any_h['tracking']} (Azure ML not used).", ""]
        if split:
            n_all = split["all_images"].get("train", {}).get("images", 0)
            n_iu = split["intended_use_cohort"].get("train", {}).get("images", 0)
            if n_all > n_iu:
                c = p["cohorts"]
                L += [f"Training used all {n_all:,} train-split images, including {n_all - n_iu:,} outside the "
                      f"intended-use cohort (age outside {c['min_age']}–{c['max_age']} or view not "
                      f"{'/'.join(c['views'])}). Early stopping, model selection, temperature, thresholds and every "
                      "reported result use the intended-use cohort only.", ""]
    if op:
        cands = ", ".join(f"{a} {f(v, 4)}" for a, v in op["candidates_val_auroc"].items())
        L += [f"Model selected on validation AUROC ({cands}) → **{op['selected_arch']}**. "
              f"Temperature scaling fitted on validation (T = {f(op['temperature'])}). Decision rule frozen on validation "
              f"({_threshold_text(op)}) at target specificity {op['target_specificity']} "
              f"(validation specificity {f(op['val_specificity_at_threshold'])}, "
              f"sensitivity {f(op['val_sensitivity_at_threshold'])}). {_prior_runs_sentence(ctx['prior_runs'])} "
              f"95% CIs: patient-level percentile bootstrap, {p['eval']['n_boot']} resamples.", ""]
    else:
        L += ["Training not run.", ""]

    L += ["## 4. Results against acceptance criteria (test set, intended-use cohort)", ""]
    if ev:
        o = ev["overall"]
        L += [f"n = {o['n']:,} ({o['positives']:,} positive). Confusion at frozen threshold: TP {o['confusion']['tp']}, "
              f"FN {o['confusion']['fn']}, FP {o['confusion']['fp']}, TN {o['confusion']['tn']}. "
              + _predictive_text(o, p["report"]["ppv_prevalences"]), ""]
    L += ["| ID | Criterion | Target | Result | Status |", "|---|---|---|---|---|"]
    for r in acc["criteria"]:
        L.append(f"| {r['id']} | {r['criterion']} ({r['type'].lower()}) | {r['target']} | {r['result']} "
                 f"| {_status_word(r['status'])} |")
    L += ["", f"**Overall: {acc['primary_verdict']}.**", ""]
    if "original_rule" in acc:
        orig = acc["original_rule"]
        L += ["### Original rule (single threshold), reported as the change rule requires", "",
              "Deviation D-1 (`docs/ACCEPTANCE_CRITERIA.md` §9) replaced the single threshold with one per view after "
              "test results had been seen. The table below applies the original, locked rule to the same predictions.",
              "", "| ID | Criterion | Result | Status |", "|---|---|---|---|"]
        for r in orig["criteria"]:
            L.append(f"| {r['id']} | {r['criterion']} | {r['result']} | {_status_word(r['status'])} |")
        L += ["", f"**Overall under the original rule: {orig['primary_verdict']}.**", ""]
    if ctx["prior_runs"]:
        L += _prior_runs_section(ctx["prior_runs"], ev)

    if ev:
        L += ["### Subgroups", "",
              "Gap = subgroup minus overall; its 95% CI is paired (subgroup and overall recomputed on each resample). "
              "The verdicts use the point gap, as the locked criteria define.", "",
              "| Subgroup | n (pos) | Sensitivity (95% CI) | AUROC (95% CI) | Sensitivity gap (95% CI) | AUROC gap (95% CI) |",
              "|---|---|---|---|---|---|"]
        for g in ev["subgroups"]:
            if g["evaluable"]:
                L.append(f"| {g['subgroup']} | {g['n']:,} ({g['positives']:,}) | {ci(g['sensitivity'])} | {ci(g['auroc'])} "
                         f"| {_gap_ci(g, 'sensitivity_gap')} | {_gap_ci(g, 'auroc_gap')} |")
            else:
                lim = f"{p['cohorts']['min_pos_for_evaluable']} pos / {p['cohorts']['min_neg_for_evaluable']} neg"
                L.append(f"| {g['subgroup']} | {g['n']:,} ({g['positives']:,}) | not evaluable (< {lim}) | — | — | — |")
        mb = ev["metadata_only_baseline_test"]
        L += ["", f"Within-view AUROC (view cannot help inside a view) is the `view=` rows above. Metadata-only "
              f"baseline on test: view only {f(mb.get('auroc_view_only'))}, view + sex + age band "
              f"{f(mb.get('auroc_view_sex_ageband'))}. False-positive rate by negative class: "
              + ", ".join(f"{r['rsna_class']} {f(r['false_positive_rate'])}"
                          for r in ev["false_positive_rate_by_negative_class"]) + ".", ""]
        o = ev["overall"]
        L += ["### Calibration and robustness", "",
              f"ECE raw {f(o['ece_raw'])} → temperature-scaled {ci(o['ece_temperature_scaled'])}; Brier raw "
              f"{f(o['brier_raw'])} → {f(o['brier_temperature_scaled'])}. Robustness (same threshold): "
              + "; ".join(f"{r['condition']} sens {f(r['sensitivity'])}, spec {f(r['specificity'])}, AUROC {f(r['auroc'])}"
                          for r in ev["robustness"])
              + ".", ""]
        drops = [r for r in ev["robustness"] if "sensitivity_drop_ci_lower" in r]
        if drops:
            L += ["Drops from clean with paired 95% CIs (the verdicts use the point drops): "
                  + "; ".join(f"{r['condition']} sens drop {_gap_ci(r, 'sensitivity_drop')}, AUROC drop "
                              f"{_gap_ci(r, 'auroc_drop')}" for r in drops) + ".", ""]
        for name, sec in ev["secondary_models"].items():
            L += [f"Secondary model {name} (reported only): test AUROC {ci(sec['auroc'])}.", ""]

    L += ["## 5. Explainability", ""]
    if gc:
        border = gc.get("border_cam_mass_mean")
        empty = gc.get("empty_cams", 0)
        border_text = (f(border) if border is not None
                       else "not available (no Grad-CAM map had any positive activation)")
        text = (f"Grad-CAM peak inside a radiologist box for {f(gc['pointing_game_hit_rate'])} of "
                f"{gc['true_positives_with_boxes']} test true positives (a random point would hit "
                f"{f(gc['pointing_game_chance_rate'])}). Mean share of Grad-CAM mass in the outer image border "
                f"(where markers and text sit): {border_text}.")
        if empty:
            text += (f" {empty} of {gc['true_positives_with_boxes']} maps were empty (no positive activation); "
                     "they count as misses in the pointing game and are left out of the border share.")
        L += [text, ""]
    rv = ctx["review"]
    if rv["status"] == "done":
        L += [f"Manual review of {rv['reviewed']} random Grad-CAM maps: {rv['counts']}.", ""]
    else:
        L += [f"Manual review of random Grad-CAM maps: {rv['status']}.", ""]

    L += ["## 6. Annotation quality", ""]
    if ann and ann.get("status") == "ok":
        pr = ann["primary_pneumonia_like"]
        L += [f"RSNA radiologist label vs NIH text-mined label (Pneumonia/Consolidation/Infiltration) on "
              f"{pr['n_images']:,} images: disagreement {ci(pr['disagreement_rate'])}, Cohen's kappa "
              f"{ci(pr['cohen_kappa'])}. RSNA chose these images using the NIH labels, so this is not a "
              "population rate.", ""]
    else:
        L += [f"Not evaluated ({(ann or {}).get('reason', 'stage not run')}).", ""]

    L += ["## 7. Failure modes", ""]
    if fm:
        tags = [t for t in fm["tags"] if "enrichment_fn_over_tp" in t]
        def _rank(t: dict) -> float:
            e = t["enrichment_fn_over_tp"]
            return e if e == e else -1.0  # NaN (no true positives with the tag) ranks last

        top = sorted(tags, key=_rank, reverse=True)[:3]
        L += [f"{fm['false_negatives']} false negatives of {fm['test_positives']} test positives. Candidate causes most "
              "over-represented among misses (share among FN vs TP): "
              + "; ".join(f"{t['tag']} {f(t['fn_share'], 2)} vs {f(t['tp_share'], 2)}" for t in top)
              + f". {fm['false_negatives_with_no_tag']} misses carry no tag. Tags are hypotheses for manual review.", ""]
        fr = ctx["fn_review"]
        if fr["status"] == "done":
            L += [f"Manual review of {fr['reviewed']} most confident misses (reviewer's cause): {fr['counts']}.", ""]
        else:
            L += [f"Manual review of the most confident misses: {fr['status']}.", ""]
    else:
        L += ["Not run.", ""]

    L += ["## 8. Limitations and residual risks", ""]
    failed = [r["id"] for r in acc["criteria"] if r["status"] == "fail"]
    not_eval = [r["id"] for r in acc["criteria"] if r["status"] == "not evaluated"]
    failed0: list[str] = []
    if "original_rule" in acc:
        failed0 = [r["id"] for r in acc["original_rule"]["criteria"] if r["status"] == "fail"]
        L.append(f"- Criteria not met with deviation D-1: {', '.join(failed) or 'none'}; under the original "
                 f"single-threshold rule: {', '.join(failed0) or 'none'}. The decision rule (not the acceptance "
                 "thresholds) was changed after test results had been seen (`docs/ACCEPTANCE_CRITERIA.md` §9), so "
                 "test estimates are somewhat optimistic.")
    elif failed:
        L.append(f"- Criteria not met: {', '.join(failed)}. Reported as not met; criteria were not changed after results.")
    if not_eval:
        L.append(f"- Criteria not evaluated: {', '.join(not_eval)}.")
    prior = ctx["prior_runs"]
    if prior:
        L.append(f"- The test split was scored for {len(prior) + 1} training runs; every change after "
                 f"{prior[0]['name']} was chosen with earlier test results in view, so this run's test estimates are "
                 f"somewhat optimistic. {prior[0]['name']} (§4) is the unbiased estimate; an unbiased estimate for this "
                 "model needs a test set it has never been scored on, ideally from another institution.")
    L.append("- Validation data were used for early stopping, model selection, temperature and thresholds, so the "
             "validation figures in §3 are optimistic; only test figures are reported as results.")
    L += ["- Single public dataset from one institution (NIH Clinical Center); no external validation.",
          "- Reference standard is an image-only radiologist read of possible pneumonia, not a clinical diagnosis.",
          "- RSNA prevalence is enriched by design, so positive predictive value in a real worklist would be lower "
          "(§4 gives PPV at assumed lower prevalences).",
          "- View position (AP vs PA) is a known shortcut; see within-view results and the metadata-only baseline.",
          "- Exact-hash duplicate detection misses near-duplicates.",
          "- Grad-CAM shows where the model's evidence is, not why; the pointing game uses boxes only on positives."]
    view_tag = _view_tag_caveat(op)
    if view_tag:
        L.append(f"- {view_tag}")
    if op and len(op["candidates_val_auroc"]) > 1:
        aucs = sorted(op["candidates_val_auroc"].values())
        text = (f"- Each architecture was trained once (seed {p['seed']}); seed-to-seed variation was not measured. "
                f"The architectures' validation AUROCs differ by {f(aucs[-1] - aucs[0], 4)}")
        if prior and ev:
            text += (f", and test AUROC is {f(prior[0]['evaluation']['overall']['auroc']['point'])} for "
                     f"{prior[0]['name']} vs {f(ev['overall']['auroc']['point'])} here")
        L.append(text + "; differences of that size may be within training noise.")
    if ev:
        unsettled = _unsettled_checks(ev, p["eval"]["criteria"])
        if unsettled:
            L.append("- AC-4, AC-5, AC-7 and AC-8 compare point estimates with their limits, as locked. For "
                     f"{len(unsettled)} of these checks the paired 95% CI includes the limit ({'; '.join(unsettled)}), so "
                     "their pass or fail is not settled at this sample size.")
        views = [g for g in ev["subgroups"] if g["evaluable"] and g["subgroup"].startswith("view=")]
        both_rules_fail = "original_rule" in acc and failed and failed0
        if views and both_rules_fail:
            within = ", ".join(f"{g['subgroup'].removeprefix('view=')} {f(g['auroc']['point'])}" for g in views)
            L.append(f"- Discrimination within each view (AUROC {within}) is the limit: neither the single threshold "
                     f"nor per-view thresholds meet every primary criterion. Input was {p['train']['image_size']} px; "
                     "a higher input resolution (e.g. "
                     "512 px, to help with small opacities) is future work. It would need the model, temperature and "
                     "threshold frozen on validation first, and a fresh or explicitly disclosed reuse of the test split.")
        clean_spec = ev["overall"]["specificity"]["point"]
        for r in ev["robustness"]:
            if r["condition"] != "clean" and clean_spec - r["specificity"] > 0.05:
                L.append(f"- Under {r['condition']}, specificity at the frozen rule falls from {f(clean_spec)} to "
                         f"{f(r['specificity'])}: the ranking may hold while the operating point moves. AC-7/AC-8 "
                         "check only sensitivity and AUROC.")
        trained_sigma = (ctx["histories"].get(op["selected_arch"]) or {}).get("noise_aug_max_sigma") if op else None
        test_sigma = p["eval"]["noise_sigma"]
        if trained_sigma and test_sigma <= trained_sigma:
            L.append(f"- AC-7 tests Gaussian noise (σ = {test_sigma}) of the same type, and within the range, used in "
                     f"training augmentation (σ ≤ {trained_sigma}). A pass shows robustness to that noise, not general "
                     "robustness to image degradation.")
    L.append("")
    L += ["## 9. Reproducibility", "",
          "`dvc repro` rebuilds every number from the raw download (README §2–3). Source files: "
          + ", ".join(f"`{v}`" for v in SOURCES.values()) + ".", ""]
    return "\n".join(L)


def _negative_class_text(ev: dict) -> str | None:
    """How often each RSNA negative class is flagged, when the classes differ markedly."""
    rows = ev.get("false_positive_rate_by_negative_class") or []
    if len(rows) < 2:
        return None
    hi = max(rows, key=lambda r: r["false_positive_rate"])
    lo = min(rows, key=lambda r: r["false_positive_rate"])
    if hi["false_positive_rate"] < 2 * lo["false_positive_rate"]:
        return None
    return (f"False-positive rate is {f(hi['false_positive_rate'])} on '{hi['rsna_class']}' negatives vs "
            f"{f(lo['false_positive_rate'])} on '{lo['rsna_class']}': the flag responds to abnormal lungs in "
            "general, not only to opacity suggestive of pneumonia.")


def _failed_text(criteria: list[dict]) -> str:
    """'; AC-1 not met' for the failed criteria, or '' when none failed."""
    failed = [r["id"] for r in criteria if r["status"] == "fail"]
    return f"; {', '.join(failed)} not met" if failed else ""


def render_model_card(ctx: dict) -> str:
    p, op, ev, acc, split = ctx["params"], ctx["op"], ctx["evaluation"], ctx["acceptance"], ctx["split"]
    label = p.get("run_label") or ""
    arch = op["selected_arch"] if op else "not trained"
    L = ["# Model Card: Chest X-ray Pneumonia Triage (research prototype)", "", DISCLAIMER, ""]
    if label:
        L += [f"> ⚠️ **{label}**", ""]
    L += ["## Model details", "",
          f"- Architecture: {arch} ({'ImageNet-pretrained' if p['train']['pretrained'] else 'randomly initialised'}, "
          f"single-logit head), input {p['train']['image_size']} px grayscale "
          "replicated to 3 channels.",
          f"- Output: probability after temperature scaling (T = {f(op['temperature']) if op else '—'}); flag when "
          f"{_threshold_text(op) if op else '—'} (frozen on validation at specificity "
          f"{p['eval']['target_specificity']}).",
          "- Version: see git history; trained by `dvc repro` with `params.yaml`.", "",
          "## Intended use", "",
          "- Research on triage-style prioritisation of adult frontal chest X-rays for possible pneumonia.",
          "- **Out of scope:** clinical use, diagnosis, children, lateral views, other modalities, localisation.", "",
          "## Training and evaluation data", "",
          "- RSNA Pneumonia Detection Challenge (2018) training images (subset of NIH ChestX-ray14), labels from "
          "radiologist reads (`Lung Opacity` = positive).",
          f"- Patient-level 70/15/15 split ({split['group_key_used'] if split else '—'}); evaluation on the held-out "
          "test split, adults 18–100, PA/AP.", "",
          "## Performance (held-out test, intended-use cohort)", ""]
    if ev:
        o = ev["overall"]
        L += [f"- AUROC {ci(o['auroc'])}", f"- Sensitivity {ci(o['sensitivity'])}, specificity {ci(o['specificity'])} "
              "at the frozen threshold", f"- ECE (temperature-scaled) {ci(o['ece_temperature_scaled'])}",
              f"- Acceptance verdict: {acc['primary_verdict']}{_failed_text(acc['criteria'])}"
              + (f" (with deviation D-1; under the original single-threshold rule: "
                 f"{acc['original_rule']['primary_verdict']}{_failed_text(acc['original_rule']['criteria'])})"
                 if "original_rule" in acc else "")]
        weakest = [g for g in ev["subgroups"] if g["evaluable"]]
        if weakest:
            w = min(weakest, key=lambda g: g["sensitivity_gap"])
            L.append(f"- Weakest subgroup by sensitivity: {w['subgroup']} ({ci(w['sensitivity'])})")
        L.append(f"- Predictive values: {_predictive_text(o, p['report']['ppv_prevalences'])}")
        prior = ctx["prior_runs"]
        if prior:
            first = prior[0]
            po, pa = first["evaluation"]["overall"], first["acceptance"]
            L.append(f"- Test-split reuse: the same test split was scored for {len(prior)} earlier run(s), which "
                     "informed this model, so the figures above are somewhat optimistic. Pre-registered run "
                     f"({first['name']}, scored first): AUROC {ci(po['auroc'])}, sensitivity "
                     f"{f(po['sensitivity']['point'])}, specificity {f(po['specificity']['point'])}; "
                     f"{pa['primary_verdict']}{_failed_text(pa['criteria'])}.")
    else:
        L.append("- Not evaluated.")
    L += ["", "## Caveats and ethical considerations", "",
          "- Not validated outside one institution; performance may differ by scanner, population and prevalence.",
          "- May use view position (AP/PA) as a shortcut; results are reported within each view.",
          *([f"- {_view_tag_caveat(op)}"] if _view_tag_caveat(op) else []),
          *([f"- {_negative_class_text(ev)}"] if ev and _negative_class_text(ev) else []),
          "- Labels are radiologist image reads, not confirmed diagnoses; NIH and RSNA labels disagree on a measurable "
          "share of images (see report §6).",
          "- Do not use to rule out pneumonia or to delay care.",
          "- Full details: `reports/REPORT.md`.", ""]
    return "\n".join(L)
