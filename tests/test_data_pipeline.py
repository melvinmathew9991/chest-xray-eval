"""Tests for Sprint 2: metadata extraction, NIH mapping, patient-level split, cohorts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cxr_eval.data.cohorts import add_cohort_columns, age_band, evaluability
from cxr_eval.data.nih_mapping import MappingError, detect_columns, load_mapping
from cxr_eval.data.rsna import parse_age
from cxr_eval.data.split import LeakageError, assert_no_patient_leakage, assign_splits
from cxr_eval.stages import build_nih_map, extract_metadata, image_stats, make_splits


@pytest.mark.parametrize("raw,years", [("51", 51), ("051Y", 51), ("6M", 0.5), ("", np.nan), ("abc", np.nan)])
def test_parse_age(raw, years):
    result = parse_age(raw)
    assert (np.isnan(result) and np.isnan(years)) or result == pytest.approx(years)


def test_age_band_edges():
    bands = [[18, 39], [40, 59], [60, 79], [80, 100]]
    assert age_band(18, bands) == "18-39"
    assert age_band(39.5, bands) == "18-39"  # whole years, no gaps between bands
    assert age_band(100, bands) == "80-100"
    assert age_band(17, bands) is None
    assert age_band(150, bands) is None


def test_detect_columns_rejects_ambiguous():
    rid = "0004cfab-14fd-4e49-80ba-63a80b6bddd6"
    frame = pd.DataFrame({"a": [rid], "b": [rid], "c": ["00000001_000.png"]})
    with pytest.raises(MappingError):
        detect_columns(frame)


def test_load_mapping_rejects_conflicting_ids(tmp_path):
    rid = "0004cfab-14fd-4e49-80ba-63a80b6bddd6"
    path = tmp_path / "m.json"
    path.write_text(json.dumps([{"r": rid, "n": "00000001_000.png"}, {"r": rid, "n": "00000002_000.png"}]))
    with pytest.raises(MappingError):
        load_mapping(path)


def test_split_is_patient_level_and_deterministic():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"group_id": rng.integers(0, 400, 1200).astype(str),
                          "label": rng.integers(0, 2, 1200)})
    fractions = {"train": 0.7, "val": 0.15, "test": 0.15}
    first = assign_splits(frame, "group_id", fractions, seed=42)
    second = assign_splits(frame, "group_id", fractions, seed=42)
    assert first.equals(second)
    frame["split"] = first
    assert_no_patient_leakage(frame, "group_id")
    shares = first.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.05)
    assert shares["val"] == pytest.approx(0.15, abs=0.04)


def test_leakage_check_catches_shared_patient():
    frame = pd.DataFrame({"group_id": ["p1", "p1", "p2"], "split": ["train", "test", "val"]})
    with pytest.raises(LeakageError):
        assert_no_patient_leakage(frame, "group_id")


def test_cohort_flags(params):
    frame = pd.DataFrame({"age": [10, 30, 150, np.nan, 70], "view": ["PA", "AP", "PA", "AP", "LL"],
                          "sex": ["M", "F", "M", "F", "M"], "label": [0, 1, 0, 1, 0]})
    out = add_cohort_columns(frame, params["cohorts"])
    assert out["in_intended_use"].tolist() == [False, True, False, False, False]
    counts = evaluability(out, params["cohorts"])
    assert not counts["evaluable"].any()


def test_full_data_stages_on_synthetic(synthetic_root, params):
    extract_metadata.run(params, synthetic_root, show_progress=False)
    image_stats.run(params, synthetic_root, show_progress=False)
    report = build_nih_map.run(params, synthetic_root)
    assert report["status"] == "ok" and report["data_entry_checked"]
    summary = make_splits.run(params, synthetic_root)

    assert summary["group_key_used"] == "nih_patient_id"
    assert summary["fallback_used"] is False
    splits = pd.read_parquet(synthetic_root / params["paths"]["splits"])
    assert splits.groupby("nih_patient_id")["split"].nunique().max() == 1
    assert set(splits["split"]) == {"train", "val", "test"}
    assert not splits.loc[splits["age"] > 100, "in_intended_use"].any()


def test_missing_mapping_stops_without_fallback(synthetic_root, params, tmp_path):
    params["paths"]["mapping_json"] = str(tmp_path / "missing.json")
    with pytest.raises(MappingError):
        build_nih_map.run(params, synthetic_root)


def test_missing_mapping_falls_back_when_allowed(synthetic_root, params, tmp_path):
    params["paths"]["mapping_json"] = str(tmp_path / "missing.json")
    params["paths"]["nih_map"] = "data/interim/nih_map_fallback.parquet"
    params["paths"]["splits"] = "data/processed/splits_fallback.parquet"
    params["paths"]["reports_dir"] = "reports/data_fallback"
    params["split"]["allow_fallback"] = True
    params["paths"]["image_stats"] = "data/interim/image_stats_fallback.parquet"
    extract_metadata.run(params, synthetic_root, show_progress=False)
    image_stats.run(params, synthetic_root, show_progress=False)
    assert build_nih_map.run(params, synthetic_root)["status"] == "unavailable_fallback"
    summary = make_splits.run(params, synthetic_root)
    assert summary["group_key_used"] == "rsna_patient_id" and summary["fallback_used"] is True
