"""Decision thresholds of the frozen operating point, per test row.

Two rules exist (ACCEPTANCE_CRITERIA.md section 4 and deviation D-1):
- "global": one threshold for every image (the original, locked rule);
- "per_view": one threshold per view position (PA / AP), each frozen on validation at the same target
  specificity. A view without validation negatives falls back to the global threshold.

The original rule is always computed as well, because the change rule requires the original criteria to keep
being reported as pass/fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr_eval.eval import metrics as m

GLOBAL, PER_VIEW = "global", "per_view"
ORIGINAL, ACTIVE = "original", "active"


def freeze_thresholds(y: np.ndarray, prob: np.ndarray, views: np.ndarray, target: float, mode: str,
                      view_names: list[str]) -> dict:
    """Thresholds for operating_point.json: the global one always, per-view ones when mode is per_view."""
    if mode not in (GLOBAL, PER_VIEW):
        raise ValueError(f"unknown eval.threshold_mode {mode!r}; use {GLOBAL!r} or {PER_VIEW!r}")
    y, prob, views = np.asarray(y), np.asarray(prob, dtype=np.float64), np.asarray(views)
    global_t = m.threshold_for_specificity(y, prob, target)
    out: dict = {"threshold_mode": mode, "threshold_probability": float(global_t)}
    if mode == PER_VIEW:
        by_view, fallback = {}, []
        for view in view_names:
            mask = views == view
            if (y[mask] == 0).sum() == 0:
                by_view[view] = float(global_t)
                fallback.append(view)
            else:
                by_view[view] = float(m.threshold_for_specificity(y[mask], prob[mask], target))
        out["threshold_by_view"] = by_view
        out["views_using_global_threshold"] = fallback
    return out


def row_thresholds(frame: pd.DataFrame, op: dict, rule: str = ACTIVE) -> np.ndarray:
    """Threshold for each row of frame. rule='original' always gives the single global threshold."""
    if rule not in (ACTIVE, ORIGINAL):
        raise ValueError(rule)
    if rule == ORIGINAL or op.get("threshold_mode", GLOBAL) == GLOBAL:
        return np.full(len(frame), float(op["threshold_probability"]))
    by_view = op["threshold_by_view"]
    views = frame["view"].to_numpy()
    unknown = sorted({str(v) for v in views if v not in by_view})
    if unknown:
        raise ValueError(f"no frozen threshold for view(s) {unknown}")
    return np.array([by_view[v] for v in views], dtype=np.float64)


def uses_deviation(op: dict) -> bool:
    return op.get("threshold_mode", GLOBAL) == PER_VIEW
