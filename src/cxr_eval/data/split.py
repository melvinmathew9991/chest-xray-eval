"""Patient-level, label-stratified train/validation/test split with a leakage check."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS = 20  # 5% per fold; split fractions must be multiples of 0.05


class LeakageError(AssertionError):
    """A patient appears in more than one split."""


def assign_splits(frame: pd.DataFrame, group_col: str, fractions: dict, seed: int,
                  label_col: str = "label") -> pd.Series:
    """Return a 'train'/'val'/'test' Series aligned with frame.index."""
    if frame[group_col].isna().any():
        raise ValueError(f"{int(frame[group_col].isna().sum())} rows have no {group_col}")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=frame.index)
    for k, (_, test_idx) in enumerate(sgkf.split(frame, frame[label_col], frame[group_col])):
        fold.iloc[test_idx] = k
    n_train = round(fractions["train"] * N_FOLDS)
    n_val = round(fractions["val"] * N_FOLDS)
    split = pd.Series("test", index=frame.index)
    split[fold < n_train] = "train"
    split[(fold >= n_train) & (fold < n_train + n_val)] = "val"
    return split


def merge_duplicate_groups(frame: pd.DataFrame, group_col: str, hash_col: str) -> pd.Series:
    """Union patients that share an identical image, so duplicates always land in one split.

    Returns a component ID per row. Rows without a hash keep their own group.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    groups = "g:" + frame[group_col].astype(str)
    for group, digest in zip(groups, frame[hash_col], strict=True):
        find(group)
        if isinstance(digest, str):
            union(group, "h:" + digest)
    return groups.map(find)


def assert_no_patient_leakage(frame: pd.DataFrame, group_col: str, split_col: str = "split") -> None:
    per_patient = frame.groupby(group_col)[split_col].nunique()
    leaked = per_patient[per_patient > 1]
    if len(leaked):
        raise LeakageError(f"{len(leaked)} patients appear in more than one split")


def split_summary(frame: pd.DataFrame, group_col: str, split_col: str = "split") -> dict:
    out = {}
    for name, sub in frame.groupby(split_col):
        out[name] = {
            "images": len(sub),
            "patients": int(sub[group_col].nunique()),
            "positives": int((sub["label"] == 1).sum()),
            "negatives": int((sub["label"] == 0).sum()),
            "prevalence": round(float(sub["label"].mean()), 4),
        }
    return out
