"""Map RSNA image IDs to original NIH ChestX-ray14 images and patients.

The mapping comes only from RSNA's published file
(pneumonia-challenge-dataset-mappings_2018.json). This module never infers a
mapping. It only detects which JSON fields hold the RSNA ID and the NIH image
name, checks those values against strict formats, and stops if anything is
ambiguous or inconsistent.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RSNA_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
NIH_IMAGE_RE = re.compile(r"^(\d{8})_(\d{3})(\.png)?$")


class MappingError(RuntimeError):
    """The mapping file is missing, ambiguous or inconsistent."""


def _records(obj: object) -> list[dict]:
    """Accept a list of dicts, or a dict whose values are dicts or lists of dicts."""
    if isinstance(obj, list) and all(isinstance(r, dict) for r in obj):
        return obj
    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, list) and value and all(isinstance(r, dict) for r in value):
                return value
        if all(isinstance(v, dict) for v in obj.values()):
            return [{"__key__": k, **v} for k, v in obj.items()]
    raise MappingError("unrecognised JSON structure; expected a list of records, or an object holding one")


def _match_rate(values: pd.Series, pattern: re.Pattern) -> float:
    text = values.dropna().astype(str).str.strip()
    return float(text.map(lambda s: bool(pattern.match(s))).mean()) if len(text) else 0.0


def detect_columns(frame: pd.DataFrame) -> tuple[str, str]:
    """Return (rsna_col, nih_col): the single column fully matching each ID format."""
    rsna_cols = [c for c in frame.columns if _match_rate(frame[c], RSNA_ID_RE) == 1.0]
    nih_cols = [c for c in frame.columns if _match_rate(frame[c], NIH_IMAGE_RE) == 1.0]
    if len(rsna_cols) != 1 or len(nih_cols) != 1:
        raise MappingError(
            f"expected exactly one RSNA-ID field and one NIH-image field, found "
            f"RSNA={rsna_cols} NIH={nih_cols}; compare its fields with "
            "RSNA_ID_RE and NIH_IMAGE_RE in cxr_eval/data/nih_mapping.py"
        )
    return rsna_cols[0], nih_cols[0]


def load_mapping(path: Path) -> pd.DataFrame:
    """Return patientId, nih_image, nih_patient_id plus any other fields in the file."""
    if not path.exists():
        raise MappingError(f"mapping file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        frame = pd.DataFrame(_records(json.load(fh)))
    rsna_col, nih_col = detect_columns(frame)
    out = frame.rename(columns={rsna_col: "patientId", nih_col: "nih_image"})
    out["patientId"] = out["patientId"].astype(str).str.strip()
    out["nih_image"] = out["nih_image"].astype(str).str.strip()
    out.loc[~out["nih_image"].str.endswith(".png"), "nih_image"] += ".png"
    out["nih_patient_id"] = out["nih_image"].str.slice(0, 8).astype(int)

    dup_rsna = out["patientId"].duplicated(keep=False)
    if dup_rsna.any():
        conflicting = out[dup_rsna].groupby("patientId")["nih_image"].nunique()
        if (conflicting > 1).any():
            raise MappingError(f"{int((conflicting > 1).sum())} RSNA IDs map to more than one NIH image")
        out = out.drop_duplicates("patientId")
    if out["nih_image"].duplicated().any():
        raise MappingError("some NIH images are mapped from more than one RSNA ID")
    return out


def check_against_data_entry(mapping: pd.DataFrame, data_entry_csv: Path) -> dict:
    """Cross-check patient IDs derived from NIH file names with NIH's own Data_Entry_2017.csv."""
    if not data_entry_csv.exists():
        return {"data_entry_checked": False}
    entry = pd.read_csv(data_entry_csv, usecols=["Image Index", "Patient ID"])
    joined = mapping.merge(entry, left_on="nih_image", right_on="Image Index", how="left")
    found = joined["Patient ID"].notna()
    matched = joined[found]
    mismatched = int((matched["Patient ID"].astype(int) != matched["nih_patient_id"]).sum())
    if mismatched:
        raise MappingError(f"{mismatched} images whose file-name patient ID differs from Data_Entry_2017.csv")
    return {
        "data_entry_checked": True,
        "mapped_images_found_in_data_entry": int(found.sum()),
        "mapped_images_missing_from_data_entry": int((~found).sum()),
    }


def attach_mapping(metadata: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Left-join the mapping onto the labelled images and report coverage."""
    cols = ["patientId", "nih_image", "nih_patient_id"]
    merged = metadata.merge(mapping[cols], on="patientId", how="left", validate="one_to_one")
    covered = merged["nih_patient_id"].notna()
    stats = {
        "labelled_images": len(merged),
        "images_with_nih_mapping": int(covered.sum()),
        "images_without_nih_mapping": int((~covered).sum()),
        "unique_nih_patients": int(merged.loc[covered, "nih_patient_id"].nunique()),
    }
    return merged, stats
