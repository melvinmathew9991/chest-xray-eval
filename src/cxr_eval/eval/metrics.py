"""Metrics used for selection, the operating point and the bench tests. All accept sample weights
so they can be bootstrapped by patient (cxr_eval.stats.bootstrap)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def auroc(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    y = np.asarray(y)
    if w is not None:
        keep = w > 0
        y, score, w = y[keep], np.asarray(score)[keep], w[keep]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score, sample_weight=w))


def sensitivity(y, pred, w=None) -> float:
    w = np.ones(len(y)) if w is None else w
    pos = np.asarray(y) == 1
    denom = w[pos].sum()
    return float(w[pos & (np.asarray(pred) == 1)].sum() / denom) if denom else float("nan")


def specificity(y, pred, w=None) -> float:
    w = np.ones(len(y)) if w is None else w
    neg = np.asarray(y) == 0
    denom = w[neg].sum()
    return float(w[neg & (np.asarray(pred) == 0)].sum() / denom) if denom else float("nan")


def threshold_for_specificity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Smallest threshold t (predict positive when score >= t) whose specificity is >= target.

    Smallest such t gives the highest sensitivity, i.e. specificity as close to the target as
    possible without going below it (ACCEPTANCE_CRITERIA.md section 4).
    """
    y, score = np.asarray(y), np.asarray(score, dtype=np.float64)
    neg = np.sort(score[y == 0])
    if len(neg) == 0:
        raise ValueError("no negatives to set a specificity threshold")
    candidates = np.unique(np.concatenate([score, [np.nextafter(score.max(), np.inf)]]))
    spec = np.searchsorted(neg, candidates, side="left") / len(neg)  # share of negatives strictly below t
    ok = candidates[spec >= target]
    return float(ok.min())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature T > 0 minimising the binary NLL of sigmoid(logits / T) (Guo et al., 2017)."""
    logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def nll(log_t: float) -> float:
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def expected_calibration_error(y, prob, n_bins: int = 15, w=None) -> float:
    y, prob = np.asarray(y, dtype=np.float64), np.asarray(prob, dtype=np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    total = w.sum()
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        wb = w[m].sum()
        if wb > 0:
            ece += wb / total * abs(np.average(y[m], weights=w[m]) - np.average(prob[m], weights=w[m]))
    return float(ece)


def brier(y, prob, w=None) -> float:
    return float(np.average((np.asarray(prob) - np.asarray(y)) ** 2, weights=w))


def reliability_table(y, prob, n_bins: int = 15) -> list[dict]:
    y, prob = np.asarray(y, dtype=np.float64), np.asarray(prob, dtype=np.float64)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": b, "bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "n": int(m.sum()),
                         "mean_predicted": float(prob[m].mean()), "observed_rate": float(y[m].mean())})
    return rows
