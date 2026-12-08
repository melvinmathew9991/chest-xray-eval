"""Cohort and subgroup definitions used everywhere in evaluation.

Definitions mirror docs/ACCEPTANCE_CRITERIA.md sections 1 and 7.
"""

from __future__ import annotations

import math

import pandas as pd


def age_band(age: float, bands: list[list[int]]) -> str | None:
    if pd.isna(age):
        return None
    age = math.floor(age)  # ages are whole years; 39.5 belongs to 18-39
    for low, high in bands:
        if low <= age <= high:
            return f"{low}-{high}"
    return None


def add_cohort_columns(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add age_band, age_valid, view_valid and in_intended_use flags."""
    out = frame.copy()
    out["age_band"] = out["age"].map(lambda a: age_band(a, cfg["age_bands"]))
    out["age_valid"] = out["age"].between(cfg["min_age"], cfg["max_age"])
    out["view_valid"] = out["view"].isin(cfg["views"])
    out["in_intended_use"] = out["age_valid"] & out["view_valid"]
    return out


def subgroup_masks(frame: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    """Boolean masks for every subgroup in the acceptance criteria, keyed 'attribute=value'."""
    masks: dict[str, pd.Series] = {}
    for sex in ("F", "M"):
        masks[f"sex={sex}"] = frame["sex"] == sex
    for low, high in cfg["age_bands"]:
        masks[f"age_band={low}-{high}"] = frame["age_band"] == f"{low}-{high}"
    for view in cfg["views"]:
        masks[f"view={view}"] = frame["view"] == view
    return masks


def evaluability(frame: pd.DataFrame, cfg: dict, label_col: str = "label") -> pd.DataFrame:
    """Positive/negative counts per subgroup and whether it meets the evaluable minimums."""
    rows = []
    for name, mask in subgroup_masks(frame, cfg).items():
        sub = frame[mask]
        n_pos = int((sub[label_col] == 1).sum())
        n_neg = int((sub[label_col] == 0).sum())
        rows.append({
            "subgroup": name,
            "n": len(sub),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "evaluable": n_pos >= cfg["min_pos_for_evaluable"] and n_neg >= cfg["min_neg_for_evaluable"],
        })
    return pd.DataFrame(rows)
