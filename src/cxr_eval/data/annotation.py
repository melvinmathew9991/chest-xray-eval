"""Compare RSNA radiologist labels with NIH ChestX-ray14 text-mined labels for the same images.

Definitions are fixed in docs/ANNOTATION_QUALITY.md before the comparison is run:
  * NIH "pneumonia-like" = Finding Labels contains any of params annotation.nih_positive_findings
    (default Pneumonia, Consolidation, Infiltration).
  * NIH category: "No Finding", "Pneumonia-like", or "Other findings".
  * Primary comparison: RSNA label (Lung Opacity = 1) vs NIH pneumonia-like.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr_eval.stats.bootstrap import cluster_bootstrap

NIH_CATEGORIES = ("No Finding", "Pneumonia-like", "Other findings")


def nih_labels(data_entry: pd.DataFrame, positive_findings: list[str]) -> pd.DataFrame:
    """One row per NIH image: finding set, pneumonia-like flag, strict 'Pneumonia' flag, category."""
    findings = data_entry["Finding Labels"].fillna("").str.split("|")
    wanted = set(positive_findings)
    out = pd.DataFrame({"nih_image": data_entry["Image Index"]})
    out["nih_findings"] = data_entry["Finding Labels"].fillna("")
    out["nih_pneumonia_like"] = findings.map(lambda f: int(bool(wanted & set(f))))
    out["nih_pneumonia_strict"] = findings.map(lambda f: int("Pneumonia" in f))
    out["nih_category"] = np.select(
        [out["nih_pneumonia_like"] == 1, out["nih_findings"] == "No Finding"],
        ["Pneumonia-like", "No Finding"], default="Other findings")
    return out


def _confusion(y_ref: np.ndarray, y_other: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float]:
    tp = float(w[(y_ref == 1) & (y_other == 1)].sum())
    fn = float(w[(y_ref == 1) & (y_other == 0)].sum())
    fp = float(w[(y_ref == 0) & (y_other == 1)].sum())
    tn = float(w[(y_ref == 0) & (y_other == 0)].sum())
    return tp, fn, fp, tn


def disagreement_rate(y_ref: np.ndarray, y_other: np.ndarray, w: np.ndarray) -> float:
    tp, fn, fp, tn = _confusion(y_ref, y_other, w)
    n = tp + fn + fp + tn
    return (fn + fp) / n if n else float("nan")


def cohen_kappa(y_ref: np.ndarray, y_other: np.ndarray, w: np.ndarray) -> float:
    tp, fn, fp, tn = _confusion(y_ref, y_other, w)
    n = tp + fn + fp + tn
    if not n:
        return float("nan")
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def nih_sensitivity(y_ref: np.ndarray, y_other: np.ndarray, w: np.ndarray) -> float:
    """Share of RSNA positives that NIH also calls positive."""
    tp, fn, _, _ = _confusion(y_ref, y_other, w)
    return tp / (tp + fn) if tp + fn else float("nan")


def nih_specificity(y_ref: np.ndarray, y_other: np.ndarray, w: np.ndarray) -> float:
    """Share of RSNA negatives that NIH also calls negative."""
    _, _, fp, tn = _confusion(y_ref, y_other, w)
    return tn / (tn + fp) if tn + fp else float("nan")


METRICS = {"disagreement_rate": disagreement_rate, "cohen_kappa": cohen_kappa,
           "nih_agrees_on_rsna_positives": nih_sensitivity, "nih_agrees_on_rsna_negatives": nih_specificity}


def agreement_with_ci(frame: pd.DataFrame, nih_col: str, n_boot: int, seed: int) -> dict:
    y_ref = frame["label"].to_numpy()
    y_other = frame[nih_col].to_numpy()
    groups = frame["group_id"].to_numpy()
    out = {"n_images": len(frame), "n_groups": int(frame["group_id"].nunique())}
    for name, fn in METRICS.items():
        result = cluster_bootstrap(lambda w, fn=fn: fn(y_ref, y_other, w), groups, n_boot=n_boot, seed=seed)
        out[name] = result.as_dict()
    return out


def crosstab(frame: pd.DataFrame) -> pd.DataFrame:
    """RSNA class (rows) x NIH category (columns), counts."""
    table = pd.crosstab(frame["rsna_class"], frame["nih_category"])
    return table.reindex(columns=list(NIH_CATEGORIES), fill_value=0)


def subgroup_rates(frame: pd.DataFrame, by: str, nih_col: str) -> pd.DataFrame:
    rows = []
    for value, sub in frame.groupby(by, dropna=True):
        w = np.ones(len(sub))
        y, z = sub["label"].to_numpy(), sub[nih_col].to_numpy()
        rows.append({by: value, "n": len(sub), "disagreement_rate": round(disagreement_rate(y, z, w), 4),
                     "cohen_kappa": round(cohen_kappa(y, z, w), 4)})
    return pd.DataFrame(rows)
