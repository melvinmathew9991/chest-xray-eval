"""Tests for Sprint 4: NIH label parsing, agreement metrics, cluster bootstrap, stage output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cxr_eval.data import annotation as ann
from cxr_eval.stages import (
    annotation_quality,
    build_nih_map,
    extract_metadata,
    image_stats,
    make_splits,
)
from cxr_eval.stats.bootstrap import cluster_bootstrap


def test_nih_labels_categories():
    entry = pd.DataFrame({"Image Index": ["a.png", "b.png", "c.png", "d.png"],
                          "Finding Labels": ["No Finding", "Infiltration|Effusion", "Effusion", "Pneumonia"]})
    out = ann.nih_labels(entry, ["Pneumonia", "Consolidation", "Infiltration"])
    assert out["nih_category"].tolist() == ["No Finding", "Pneumonia-like", "Other findings", "Pneumonia-like"]
    assert out["nih_pneumonia_strict"].tolist() == [0, 0, 0, 1]


def test_agreement_metrics_known_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    z = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    w = np.ones(8)
    assert ann.disagreement_rate(y, z, w) == pytest.approx(0.25)
    assert ann.cohen_kappa(y, z, w) == pytest.approx(0.5)
    assert ann.nih_sensitivity(y, z, w) == pytest.approx(0.75)
    assert ann.nih_specificity(y, z, w) == pytest.approx(0.75)


def test_kappa_matches_sklearn():
    from sklearn.metrics import cohen_kappa_score

    rng = np.random.default_rng(3)
    y, z = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    assert ann.cohen_kappa(y, z, np.ones(500)) == pytest.approx(cohen_kappa_score(y, z))


def test_cluster_bootstrap_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(0)
    values = rng.normal(size=300)
    groups = np.repeat(np.arange(100), 3)

    def mean(w):
        return float(np.average(values, weights=w))

    first = cluster_bootstrap(mean, groups, n_boot=500, seed=1)
    second = cluster_bootstrap(mean, groups, n_boot=500, seed=1)
    assert first == second
    assert first.lower <= first.point <= first.upper
    assert first.n_valid == 500


def test_cluster_bootstrap_wider_when_groups_are_correlated():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 6)
    values = np.repeat(rng.normal(size=50), 6)  # identical within a patient

    def mean(w):
        return float(np.average(values, weights=w))

    clustered = cluster_bootstrap(mean, groups, n_boot=500, seed=1)
    naive = cluster_bootstrap(mean, np.arange(300), n_boot=500, seed=1)
    assert (clustered.upper - clustered.lower) > 1.5 * (naive.upper - naive.lower)


def test_annotation_stage_on_synthetic(synthetic_root, params):
    params["annotation"]["n_boot"] = 200
    extract_metadata.run(params, synthetic_root, show_progress=False)
    image_stats.run(params, synthetic_root, show_progress=False)
    build_nih_map.run(params, synthetic_root)
    make_splits.run(params, synthetic_root)
    result = annotation_quality.run(params, synthetic_root)
    assert result["status"] == "ok"
    primary = result["primary_pneumonia_like"]
    assert 0 < primary["disagreement_rate"]["point"] < 0.5
    assert primary["disagreement_rate"]["ci_lower"] <= primary["disagreement_rate"]["point"]
    assert (synthetic_root / "reports/figures/annotation/agreement_matrix.png").exists()
    assert "Not evaluated" not in (synthetic_root / "reports/annotation/ANNOTATION_FINDINGS.md").read_text()


def test_annotation_stage_reports_not_evaluated_without_nih_file(synthetic_root, params, tmp_path):
    params["paths"]["nih_data_entry"] = str(tmp_path / "missing.csv")
    params["paths"]["annotation_agreement"] = "data/interim/annotation_missing.parquet"
    result = annotation_quality.run(params, synthetic_root)
    assert result["status"] == "not_evaluated"
