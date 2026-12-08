"""Cluster (patient-level) percentile bootstrap.

Resampling whole patients keeps correlated images together, as required by
ACCEPTANCE_CRITERIA.md section 6. A resample is represented as integer weights
per row (how many times that row's patient was drawn), so any statistic that
accepts sample weights can be bootstrapped without copying data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    point: float
    lower: float
    upper: float
    n_boot: int
    n_valid: int  # resamples where the statistic was defined (e.g. both classes present)

    def as_dict(self, digits: int = 4) -> dict:
        return {"point": round(self.point, digits), "ci_lower": round(self.lower, digits),
                "ci_upper": round(self.upper, digits), "n_boot": self.n_boot, "n_valid": self.n_valid}


def cluster_bootstrap(stat: Callable[[np.ndarray], float], groups: np.ndarray, n_boot: int = 2000,
                      seed: int = 42, alpha: float = 0.05) -> BootstrapResult:
    """stat(weights) -> float, where weights has one entry per row. Returns a percentile CI."""
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(codes.max()) + 1
    point = float(stat(np.ones(len(codes))))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        group_weights = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups))
        value = stat(group_weights[codes].astype(float))
        if value is not None and np.isfinite(value):
            draws.append(value)
    if not draws:
        return BootstrapResult(point, float("nan"), float("nan"), n_boot, 0)
    lower, upper = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapResult(point, float(lower), float(upper), n_boot, len(draws))
