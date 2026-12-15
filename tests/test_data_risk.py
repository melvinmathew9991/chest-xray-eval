"""Tests for Sprint 3: duplicate grouping, risk checks and the assessment stage."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cxr_eval.data import risk
from cxr_eval.data.split import merge_duplicate_groups
from cxr_eval.stages import assess_data_risk, build_nih_map, extract_metadata, image_stats, make_splits


def test_merge_duplicate_groups_links_patients_through_shared_image():
    frame = pd.DataFrame({"patient": ["a", "a", "b", "c", "d"],
                          "md5": ["h1", "h2", "h2", "h3", None]})
    groups = merge_duplicate_groups(frame, "patient", "md5")
    assert groups[0] == groups[1] == groups[2]  # a and b share image h2
    assert len({groups[0], groups[3], groups[4]}) == 3


def test_view_confounding_detects_enriched_view():
    frame = pd.DataFrame({"view": ["AP"] * 100 + ["PA"] * 100,
                          "label": [1] * 60 + [0] * 40 + [1] * 10 + [0] * 90})
    out = risk.view_confounding(frame, ["PA", "AP"])
    assert out["prevalence_by_view"] == {"AP": 0.6, "PA": 0.1}
    assert out["prevalence_ratio_ap_over_pa"] == pytest.approx(6.0)
    assert out["p_value"] < 1e-6


def test_class_balance_pos_weight():
    frame = pd.DataFrame({"split": ["train"] * 4 + ["val", "test"], "label": [1, 0, 0, 0, 1, 0],
                          "rsna_class": ["Lung Opacity", "Normal", "Normal", "Normal", "Lung Opacity", "Normal"]})
    assert risk.class_balance(frame)["train_pos_weight"] == 3.0


@pytest.fixture(scope="module")
def risk_run(synthetic_root):
    from conftest import ROOT

    from cxr_eval.config import load_params

    params = load_params(ROOT / "params.yaml")
    params["image_stats"]["workers"] = 2  # exercise the process pool
    extract_metadata.run(params, synthetic_root, show_progress=False)
    image_stats.run(params, synthetic_root, show_progress=False)
    build_nih_map.run(params, synthetic_root)
    make_splits.run(params, synthetic_root)
    return params, assess_data_risk.run(params, synthetic_root)


def test_duplicates_never_cross_splits(risk_run, synthetic_root):
    params, result = risk_run
    assert result["duplicates"]["duplicate_groups"] >= 1
    assert result["duplicates"]["groups_spanning_splits"] == 0
    assert result["duplicates"]["groups_spanning_patients"] >= 1
    summary = json.loads((synthetic_root / "reports/data/split_summary.json").read_text())
    assert summary["groups_merged_for_duplicate_images"] >= 1


def test_assessment_outputs_exist_and_hold_only_aggregates(risk_run, synthetic_root):
    _, result = risk_run
    for rel in ("reports/data/risk_assessment.json", "reports/data/DATA_RISK_FINDINGS.md",
                "reports/figures/data/prevalence_by_view.png",
                "reports/figures/data/prevalence_by_age_and_view.png",
                "reports/figures/data/age_by_label.png",
                "reports/data/tables/prevalence_by_view.csv"):
        assert (synthetic_root / rel).exists(), rel
    text = (synthetic_root / "reports/data/risk_assessment.json").read_text()
    assert "pixel_md5" not in text and "-" * 4 not in text  # no hashes, no UUID-like IDs
    assert result["view_confounding"]["prevalence_by_view"]["AP"] > \
        result["view_confounding"]["prevalence_by_view"]["PA"]
    assert np.isfinite(result["metadata_only_baseline"]["val_auroc_view_only"])
