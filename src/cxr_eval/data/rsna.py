"""Read RSNA labels and DICOM header metadata into one row per image."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm

LABELS_CSV = "stage_2_train_labels.csv"
CLASS_CSV = "stage_2_detailed_class_info.csv"
IMAGES_DIR = "stage_2_train_images"

DICOM_FIELDS = ("PatientSex", "PatientAge", "ViewPosition", "Rows", "Columns")


def parse_age(value: object) -> float:
    """Parse a DICOM PatientAge ('51', '051Y', '6M') to years. Unparseable -> NaN."""
    if value is None:
        return np.nan
    text = str(value).strip().upper()
    match = re.fullmatch(r"0*(\d{1,3})\s*([YMWD]?)", text)
    if not match:
        return np.nan
    number, unit = int(match.group(1)), match.group(2) or "Y"
    divisor = {"Y": 1, "M": 12, "W": 52.1775, "D": 365.25}[unit]
    return number / divisor


def load_labels(rsna_dir: Path) -> pd.DataFrame:
    """One row per image: patientId, label, rsna_class, n_boxes, boxes (list of [x, y, w, h])."""
    boxes = pd.read_csv(rsna_dir / LABELS_CSV)
    classes = pd.read_csv(rsna_dir / CLASS_CSV).drop_duplicates("patientId")

    def _collect(group: pd.DataFrame) -> pd.Series:
        targets = group["Target"].unique()
        if len(targets) != 1:
            raise ValueError(f"inconsistent Target for {group.name}: {targets}")
        rows = group.dropna(subset=["x"])
        box_list = rows[["x", "y", "width", "height"]].to_numpy().tolist()
        return pd.Series({"label": int(targets[0]), "n_boxes": len(box_list), "boxes": box_list})

    per_image = boxes.groupby("patientId").apply(_collect, include_groups=False).reset_index()
    out = per_image.merge(classes, on="patientId", how="left", validate="one_to_one")
    out = out.rename(columns={"class": "rsna_class"})
    if out["rsna_class"].isna().any():
        raise ValueError("some images have no entry in the detailed class file")
    bad = out[(out["label"] == 1) != (out["rsna_class"] == "Lung Opacity")]
    if len(bad):
        raise ValueError(f"{len(bad)} images where Target and class disagree")
    return out


def read_dicom_header(path: Path) -> dict:
    with warnings.catch_warnings():
        # RSNA stores PatientAge as e.g. "51" instead of DICOM's "051Y"; parse_age handles both.
        warnings.filterwarnings("ignore", message="Invalid value for VR AS")
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    row = {field: getattr(ds, field, None) for field in DICOM_FIELDS}
    row["patientId"] = path.stem
    return row


def load_dicom_metadata(images_dir: Path, show_progress: bool = True) -> pd.DataFrame:
    paths = sorted(images_dir.glob("*.dcm"))
    if not paths:
        raise FileNotFoundError(f"no .dcm files found in {images_dir}")
    rows = [read_dicom_header(p) for p in tqdm(paths, disable=not show_progress, desc="DICOM headers")]
    meta = pd.DataFrame(rows)
    meta["age_raw"] = meta["PatientAge"].astype(str)
    meta["age"] = meta["PatientAge"].map(parse_age)
    meta["sex"] = meta["PatientSex"].astype(str).str.upper().where(
        meta["PatientSex"].astype(str).str.upper().isin(["M", "F"])
    )
    meta["view"] = meta["ViewPosition"].astype(str).str.upper()
    meta["image_path"] = [f"{IMAGES_DIR}/{p.name}" for p in paths]
    meta = meta.rename(columns={"Rows": "rows", "Columns": "cols"})
    return meta[["patientId", "sex", "age", "age_raw", "view", "rows", "cols", "image_path"]]


def build_metadata(rsna_dir: Path, show_progress: bool = True) -> pd.DataFrame:
    labels = load_labels(rsna_dir)
    meta = load_dicom_metadata(rsna_dir / IMAGES_DIR, show_progress=show_progress)
    merged = labels.merge(meta, on="patientId", how="inner", validate="one_to_one")
    missing = set(labels["patientId"]) ^ set(meta["patientId"])
    if missing:
        raise ValueError(f"{len(missing)} images present in labels or DICOMs but not both")
    return merged.sort_values("patientId").reset_index(drop=True)
