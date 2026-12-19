"""Bench tests on the held-out test set: headline metrics with patient-bootstrap CIs, subgroups,
calibration, robustness and per-negative-class false-positive rates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr_eval.data.cohorts import subgroup_masks
from cxr_eval.eval import metrics as m
from cxr_eval.stats.bootstrap import cluster_bootstrap


def _rows(threshold, n: int) -> np.ndarray:
    """A single threshold or one per row -> array of length n."""
    return np.broadcast_to(np.asarray(threshold, dtype=np.float64), (n,))


def _ci(stat, groups, n_boot, seed) -> dict:
    return cluster_bootstrap(stat, groups, n_boot=n_boot, seed=seed).as_dict()


def _bounds(prefix: str, stat, groups, n_boot: int, seed: int) -> dict:
    """{prefix}_ci_lower / {prefix}_ci_upper of a paired patient-bootstrap CI, as flat keys (CSV-friendly)."""
    r = cluster_bootstrap(stat, groups, n_boot=n_boot, seed=seed).as_dict()
    return {f"{prefix}_ci_lower": r["ci_lower"], f"{prefix}_ci_upper": r["ci_upper"]}


def ppv(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    """Positive predictive value at the study's own prevalence."""
    w = np.ones(len(y)) if w is None else w
    flagged = np.asarray(pred) == 1
    denom = w[flagged].sum()
    return float(w[flagged & (np.asarray(y) == 1)].sum() / denom) if denom else float("nan")


def npv(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    """Negative predictive value at the study's own prevalence."""
    w = np.ones(len(y)) if w is None else w
    cleared = np.asarray(pred) == 0
    denom = w[cleared].sum()
    return float(w[cleared & (np.asarray(y) == 0)].sum() / denom) if denom else float("nan")


def headline(frame: pd.DataFrame, logit_col: str, temperature: float, threshold: float | np.ndarray, n_boot: int,
             seed: int, ece_bins: int) -> dict:
    y = frame["label"].to_numpy()
    logit = frame[logit_col].to_numpy()
    prob = m.sigmoid(logit / temperature)
    pred = (prob >= _rows(threshold, len(frame))).astype(int)
    g = frame["group_id"].to_numpy()
    return {
        "n": len(frame), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "auroc": _ci(lambda w: m.auroc(y, prob, w), g, n_boot, seed),
        "sensitivity": _ci(lambda w: m.sensitivity(y, pred, w), g, n_boot, seed),
        "specificity": _ci(lambda w: m.specificity(y, pred, w), g, n_boot, seed),
        "ppv": _ci(lambda w: ppv(y, pred, w), g, n_boot, seed),
        "npv": _ci(lambda w: npv(y, pred, w), g, n_boot, seed),
        "ece_temperature_scaled": _ci(lambda w: m.expected_calibration_error(y, prob, ece_bins, w), g, n_boot, seed),
        "ece_raw": round(m.expected_calibration_error(y, m.sigmoid(logit), ece_bins), 4),
        "brier_temperature_scaled": round(m.brier(y, prob), 4),
        "brier_raw": round(m.brier(y, m.sigmoid(logit)), 4),
        "confusion": {"tp": int(((pred == 1) & (y == 1)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
                      "fp": int(((pred == 1) & (y == 0)).sum()), "tn": int(((pred == 0) & (y == 0)).sum())},
    }


def subgroups(frame: pd.DataFrame, logit_col: str, temperature: float, threshold: float | np.ndarray,
              cohort_cfg: dict, overall: dict, max_gap: float, n_boot: int, seed: int) -> list[dict]:
    """Per-subgroup metrics and gaps to the overall value. The gap CIs are paired: each resample of patients
    recomputes both the subgroup and the overall value, so they show how well the data pin down the gap.
    The verdicts (ac4_pass, ac5_pass) use the point gaps, as the locked criteria define them."""
    rows = []
    thr = _rows(threshold, len(frame))
    y_all = frame["label"].to_numpy()
    prob_all = m.sigmoid(frame[logit_col].to_numpy() / temperature)
    pred_all = (prob_all >= thr).astype(int)
    g_all = frame["group_id"].to_numpy()
    for name, mask in subgroup_masks(frame, cohort_cfg).items():
        sub = frame[mask.to_numpy()]
        y = sub["label"].to_numpy()
        n_pos, n_neg = int(y.sum()), int((y == 0).sum())
        evaluable = n_pos >= cohort_cfg["min_pos_for_evaluable"] and n_neg >= cohort_cfg["min_neg_for_evaluable"]
        row = {"subgroup": name, "n": len(sub), "positives": n_pos, "negatives": n_neg, "evaluable": evaluable}
        if row["evaluable"]:
            prob = m.sigmoid(sub[logit_col].to_numpy() / temperature)
            pred = (prob >= thr[mask.to_numpy()]).astype(int)
            g = sub["group_id"].to_numpy()
            row["sensitivity"] = _ci(lambda w, y=y, pred=pred: m.sensitivity(y, pred, w), g, n_boot, seed)
            row["specificity"] = _ci(lambda w, y=y, pred=pred: m.specificity(y, pred, w), g, n_boot, seed)
            row["auroc"] = _ci(lambda w, y=y, prob=prob: m.auroc(y, prob, w), g, n_boot, seed)
            row["sensitivity_gap"] = round(row["sensitivity"]["point"] - overall["sensitivity"]["point"], 4)
            row["auroc_gap"] = round(row["auroc"]["point"] - overall["auroc"]["point"], 4)
            k = mask.to_numpy()
            row.update(_bounds("sensitivity_gap", lambda w, k=k: m.sensitivity(y_all[k], pred_all[k], w[k])
                               - m.sensitivity(y_all, pred_all, w), g_all, n_boot, seed))
            row.update(_bounds("auroc_gap", lambda w, k=k: m.auroc(y_all[k], prob_all[k], w[k])
                               - m.auroc(y_all, prob_all, w), g_all, n_boot, seed))
            row["ac4_pass"] = bool(row["sensitivity_gap"] >= -max_gap)
            row["ac5_pass"] = bool(row["auroc_gap"] >= -max_gap)
        rows.append(row)
    return rows


def robustness(frame: pd.DataFrame, conditions: list[str], temperature: float, threshold: float | np.ndarray,
               sens_drop_max: float, auroc_drop_max: float, n_boot: int, seed: int) -> list[dict]:
    """Metrics under each test-time perturbation and the drop from clean. Drop CIs are paired (clean and perturbed
    recomputed on the same resample of patients); the pass flags use the point drops, as the locked criteria define."""
    y = frame["label"].to_numpy()
    g = frame["group_id"].to_numpy()
    threshold = _rows(threshold, len(frame))
    clean_prob = m.sigmoid(frame["logit_clean"].to_numpy() / temperature)
    clean_sens = m.sensitivity(y, (clean_prob >= threshold).astype(int))
    clean_auroc = m.auroc(y, clean_prob)
    rows = []
    for cond in conditions:
        prob = m.sigmoid(frame[f"logit_{cond}"].to_numpy() / temperature)
        pred = (prob >= threshold).astype(int)
        sens, spec, auc = m.sensitivity(y, pred), m.specificity(y, pred), m.auroc(y, prob)
        row = {"condition": cond, "sensitivity": round(sens, 4), "specificity": round(spec, 4),
               "auroc": round(auc, 4), "sensitivity_drop": round(clean_sens - sens, 4),
               "auroc_drop": round(clean_auroc - auc, 4)}
        if cond != "clean":
            clean_pred = (clean_prob >= threshold).astype(int)
            row.update(_bounds("sensitivity_drop", lambda w, pred=pred, cp=clean_pred: m.sensitivity(y, cp, w)
                               - m.sensitivity(y, pred, w), g, n_boot, seed))
            row.update(_bounds("auroc_drop", lambda w, prob=prob: m.auroc(y, clean_prob, w) - m.auroc(y, prob, w),
                               g, n_boot, seed))
            row["pass"] = bool(row["sensitivity_drop"] <= sens_drop_max and row["auroc_drop"] <= auroc_drop_max)
        rows.append(row)
    return rows


def false_positive_by_negative_class(frame: pd.DataFrame, logit_col: str, temperature: float,
                                     threshold: float | np.ndarray) -> list[dict]:
    is_neg = (frame["label"] == 0).to_numpy()
    neg = frame[is_neg]
    pred = m.sigmoid(neg[logit_col].to_numpy() / temperature) >= _rows(threshold, len(frame))[is_neg]
    out = []
    for cls in sorted(neg["rsna_class"].unique()):
        mask = (neg["rsna_class"] == cls).to_numpy()
        out.append({"rsna_class": cls, "n": int(mask.sum()), "false_positive_rate": round(float(pred[mask].mean()), 4)})
    return out


def metadata_baseline_auroc(splits: pd.DataFrame, views: list[str], eval_split: str) -> dict:
    """View-only and view+sex+age-band logistic baselines, fitted on train, scored on eval_split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    sub = splits[splits["in_intended_use"] & splits["sex"].notna() & splits["age_band"].notna()
                 & splits["view"].isin(views)]
    train, ev = sub[sub["split"] == "train"], sub[sub["split"] == eval_split]
    if train["label"].nunique() < 2 or ev["label"].nunique() < 2:
        return {"note": "not computable: one class only"}
    enc = OneHotEncoder(handle_unknown="ignore")
    model = LogisticRegression(max_iter=1000).fit(enc.fit_transform(train[["view", "sex", "age_band"]]),
                                                  train["label"])
    scores = model.predict_proba(enc.transform(ev[["view", "sex", "age_band"]]))[:, 1]
    return {"auroc_view_only": round(m.auroc(ev["label"], (ev["view"] == "AP").astype(float)), 4),
            "auroc_view_sex_ageband": round(m.auroc(ev["label"], scores), 4), "n": len(ev)}


def roc_points(y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, prob)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
