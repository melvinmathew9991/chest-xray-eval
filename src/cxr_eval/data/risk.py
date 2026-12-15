"""Data risk checks: class balance, missing values, outliers, duplicates, view confounding.

Every function returns plain numbers or small aggregate tables (no per-patient rows),
so the outputs are safe to commit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

SPLITS = ("train", "val", "test")


def class_balance(frame: pd.DataFrame) -> dict:
    out = {}
    for split in SPLITS:
        sub = frame[frame["split"] == split]
        out[split] = {
            "images": len(sub),
            "positives": int(sub["label"].sum()),
            "prevalence": round(float(sub["label"].mean()), 4) if len(sub) else None,
            "rsna_class": sub["rsna_class"].value_counts().to_dict(),
        }
    train = frame[frame["split"] == "train"]
    n_pos = int(train["label"].sum())
    out["train_pos_weight"] = round((len(train) - n_pos) / n_pos, 4) if n_pos else None
    return out


def missing_values(frame: pd.DataFrame, views: list[str]) -> dict:
    return {
        "sex_missing_or_other": int(frame["sex"].isna().sum()),
        "age_unparseable": int(frame["age"].isna().sum()),
        "view_not_pa_ap": int((~frame["view"].isin(views)).sum()),
        "view_values": frame["view"].value_counts(dropna=False).to_dict(),
    }


def age_outliers(frame: pd.DataFrame, min_age: int, max_age: int) -> dict:
    over = frame[frame["age"] > max_age]
    return {
        "age_over_max": len(over),
        "age_over_max_raw_values": sorted(over["age_raw"].unique().tolist()),
        "age_over_max_by_split": over["split"].value_counts().to_dict(),
        "age_under_min": int((frame["age"] < min_age).sum()),
        "age_min": float(frame["age"].min()),
        "age_max": float(frame["age"].max()),
        "age_median": float(frame["age"].median()),
    }


def duplicate_images(frame: pd.DataFrame) -> dict:
    """Exact pixel duplicates: how many, across splits, across patients, with conflicting labels."""
    groups = frame.groupby("pixel_md5")
    sizes = groups.size()
    dup_hashes = sizes[sizes > 1].index
    dups = frame[frame["pixel_md5"].isin(dup_hashes)].groupby("pixel_md5")
    return {
        "duplicate_groups": len(dup_hashes),
        "images_in_duplicate_groups": int(sizes[sizes > 1].sum()),
        "groups_spanning_splits": int((dups["split"].nunique() > 1).sum()),
        "groups_spanning_patients": int((dups["patient_key"].nunique() > 1).sum()),
        "groups_with_conflicting_labels": int((dups["label"].nunique() > 1).sum()),
    }


def image_properties(frame: pd.DataFrame) -> dict:
    return {
        "sizes": frame.groupby(["px_rows", "px_cols"]).size().rename("n").reset_index()
        .astype(int).to_dict("records"),
        "bits_stored": frame["bits_stored"].value_counts().to_dict(),
        "photometric": frame["photometric"].value_counts().to_dict(),
        "transfer_syntax": frame["transfer_syntax"].value_counts().to_dict(),
        "near_blank_images": int((frame["px_std"] < 5).sum()),
    }


def intensity_by_view(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame.groupby("view")[["px_mean", "px_std", "frac_black", "frac_white"]]
            .median().round(4).reset_index())


def prevalence_table(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    table = frame.groupby(by, dropna=False)["label"].agg(n="size", positives="sum", prevalence="mean")
    return table.reset_index().assign(prevalence=lambda t: t["prevalence"].round(4))


def view_confounding(frame: pd.DataFrame, views: list[str]) -> dict:
    """How strongly view position alone predicts the label (shortcut risk)."""
    sub = frame[frame["view"].isin(views)]
    table = pd.crosstab(sub["view"], sub["label"])
    chi2, p_value, _, _ = chi2_contingency(table)
    cramers_v = float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))
    prev = sub.groupby("view")["label"].mean()
    out = {
        "prevalence_by_view": prev.round(4).to_dict(),
        "counts_by_view": table.to_dict(),
        "chi2": round(float(chi2), 2),
        "p_value": float(p_value),
        "cramers_v": round(cramers_v, 4),
    }
    if {"AP", "PA"} <= set(prev.index) and prev["PA"] > 0:
        out["prevalence_ratio_ap_over_pa"] = round(float(prev["AP"] / prev["PA"]), 3)
    return out


def metadata_only_baseline(frame: pd.DataFrame, views: list[str]) -> dict:
    """AUROC on the validation split of shortcut predictors that never look at the lungs.

    A trained image model should beat these comfortably; the gap is reported in Sprint 6.
    Only train and val are used. The test split is not touched.
    """
    sub = frame[frame["view"].isin(views) & frame["sex"].notna() & frame["age_band"].notna()]
    train, val = sub[sub["split"] == "train"], sub[sub["split"] == "val"]
    out: dict = {"n_train": len(train), "n_val": len(val)}
    if val["label"].nunique() < 2 or train["label"].nunique() < 2:
        out["note"] = "not computable: a split has only one class"
        return out
    out["val_auroc_view_only"] = round(float(roc_auc_score(val["label"], val["view"] == "AP")), 4)
    features = ["view", "sex", "age_band"]
    encoder = OneHotEncoder(handle_unknown="ignore")
    model = LogisticRegression(max_iter=1000)
    model.fit(encoder.fit_transform(train[features]), train["label"])
    scores = model.predict_proba(encoder.transform(val[features]))[:, 1]
    out["val_auroc_view_sex_ageband"] = round(float(roc_auc_score(val["label"], scores)), 4)
    return out


def images_per_patient(frame: pd.DataFrame) -> dict:
    counts = frame.groupby("group_id").size()
    return {
        "patients": len(counts),
        "max_images_per_patient": int(counts.max()),
        "patients_with_multiple_images": int((counts > 1).sum()),
        "distribution": counts.value_counts().sort_index().astype(int).to_dict(),
    }


def box_stats(frame: pd.DataFrame) -> dict:
    pos = frame[frame["label"] == 1]
    areas = [w * h for boxes in pos["boxes"] for (_, _, w, h) in boxes]
    return {
        "boxes_per_positive": pos["n_boxes"].value_counts().sort_index().astype(int).to_dict(),
        "box_area_px_median": float(np.median(areas)) if areas else None,
        "box_area_px_p05": float(np.percentile(areas, 5)) if areas else None,
        "box_area_px_p95": float(np.percentile(areas, 95)) if areas else None,
    }
