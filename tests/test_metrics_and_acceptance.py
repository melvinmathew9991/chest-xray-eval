"""Tests for evaluation metrics, the frozen operating point, acceptance verdicts and the criteria lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cxr_eval.config import load_params
from cxr_eval.eval import metrics as m
from cxr_eval.report.acceptance import FAIL, NOT_EVALUATED, PASS, verdicts
from cxr_eval.report.criteria_lock import check_locked
from cxr_eval.report.render import REVIEW_SHEETS, _failed_text, f, manual_review_counts

ROOT = Path(__file__).resolve().parents[1]


def test_threshold_meets_target_with_max_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    score = rng.normal(size=2000) + y
    t = m.threshold_for_specificity(y, score, 0.70)
    pred = (score >= t).astype(int)
    assert m.specificity(y, pred) >= 0.70
    lower = np.max(score[score < t])  # the next threshold down must break the target
    assert m.specificity(y, (score >= lower).astype(int)) < 0.70


def test_threshold_with_ties_never_goes_below_target():
    y = np.array([0, 0, 0, 0, 1, 1])
    score = np.array([0.1, 0.5, 0.5, 0.5, 0.5, 0.9])
    t = m.threshold_for_specificity(y, score, 0.70)
    assert m.specificity(y, (score >= t).astype(int)) >= 0.70


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    true_logit = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < m.sigmoid(true_logit)).astype(int)
    t = m.fit_temperature(true_logit * 3.0, y)  # over-confident by a factor of 3
    assert t == pytest.approx(3.0, rel=0.1)


def test_ece_and_brier():
    rng = np.random.default_rng(2)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    assert m.expected_calibration_error(y, p) < 0.01
    assert m.expected_calibration_error(y, np.clip(p + 0.2, 0, 1)) > 0.1
    assert m.brier(np.array([1, 0]), np.array([1.0, 0.0])) == 0


def test_weighted_auroc_equals_duplicated_rows():
    rng = np.random.default_rng(3)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    w = rng.integers(0, 3, 200).astype(float)
    assert m.auroc(y, s, w) == pytest.approx(roc_auc_score(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int))))


def test_sens_spec_nan_without_class():
    assert np.isnan(m.sensitivity(np.array([0, 0]), np.array([0, 1])))
    assert np.isnan(m.auroc(np.array([1, 1]), np.array([0.2, 0.3])))


def _ci(point, lo=None, hi=None):
    return {"point": point, "ci_lower": lo if lo is not None else point - 0.02,
            "ci_upper": hi if hi is not None else point + 0.02}


def _evaluation(sens=0.9, sens_lo=0.86, spec=0.7, auroc=0.9, ece=0.03, gap=-0.01, robust_ok=True):
    sub = {"subgroup": "view=AP", "evaluable": True, "sensitivity_gap": gap, "auroc_gap": gap,
           "ac4_pass": gap >= -0.05, "ac5_pass": gap >= -0.05}
    return {"overall": {"sensitivity": _ci(sens, sens_lo), "specificity": _ci(spec), "auroc": _ci(auroc),
                        "ece_temperature_scaled": _ci(ece)},
            "subgroups": [sub, {"subgroup": "view=PA", "evaluable": False}],
            "robustness": [{"condition": "clean", "sensitivity_drop": 0, "auroc_drop": 0},
                           {"condition": "noise_0.05", "sensitivity_drop": 0.01, "auroc_drop": 0.0, "pass": robust_ok},
                           {"condition": "contrast_0.8", "sensitivity_drop": 0.01, "auroc_drop": 0.0, "pass": True},
                           {"condition": "contrast_1.2", "sensitivity_drop": 0.01, "auroc_drop": 0.0, "pass": True}]}


@pytest.fixture()
def crit():
    return load_params(ROOT / "params.yaml")["eval"]["criteria"]


def test_all_pass(crit):
    out = verdicts(_evaluation(), {"pointing_game_hit_rate": 0.7, "true_positives_with_boxes": 100,
                                   "pointing_game_chance_rate": 0.1}, crit)
    assert {r["id"]: r["status"] for r in out["criteria"]} == {f"AC-{i}": PASS for i in range(1, 10)}
    assert out["primary_verdict"] == "meets primary criteria"


def test_ci_lower_bound_can_fail_ac1(crit):
    out = verdicts(_evaluation(sens=0.86, sens_lo=0.79), None, crit)
    ac = {r["id"]: r["status"] for r in out["criteria"]}
    assert ac["AC-1"] == FAIL and ac["AC-9"] == NOT_EVALUATED
    assert out["primary_verdict"] == "does not meet primary criteria"


def test_subgroup_gap_fails_ac4(crit):
    ac = {r["id"]: r["status"] for r in verdicts(_evaluation(gap=-0.06), None, crit)["criteria"]}
    assert ac["AC-4"] == FAIL and ac["AC-5"] == FAIL


def test_missing_inputs_are_never_passed(crit):
    out = verdicts(None, None, crit)
    assert all(r["status"] == NOT_EVALUATED for r in out["criteria"])
    assert out["primary_verdict"].startswith("incomplete")


def test_report_number_format_never_prints_nan():
    assert f(float("nan")) == "—"
    assert f(None) == "—"
    assert f(0.12345) == "0.123"


def test_params_criteria_match_locked_document():
    params = load_params(ROOT / "params.yaml")
    assert check_locked(params, ROOT / "docs" / "ACCEPTANCE_CRITERIA.md") == []


def test_criteria_lock_detects_drift():
    params = load_params(ROOT / "params.yaml")
    params["eval"]["criteria"]["sensitivity_min"] = 0.80
    params["eval"]["target_specificity"] = 0.60
    problems = check_locked(params, ROOT / "docs" / "ACCEPTANCE_CRITERIA.md")
    assert len(problems) == 2


def test_per_view_thresholds_hit_target_in_each_view():
    import pandas as pd

    from cxr_eval.eval.operating_point import freeze_thresholds, row_thresholds

    rng = np.random.default_rng(0)
    n = 600
    views = np.where(rng.random(n) < 0.5, "AP", "PA")
    y = (rng.random(n) < np.where(views == "AP", 0.4, 0.1)).astype(int)
    prob = np.clip(0.3 * y + np.where(views == "AP", 0.3, 0.0) + rng.normal(0, 0.15, n), 0, 1)  # AP shifted up
    op = freeze_thresholds(y, prob, views, 0.70, "per_view", ["PA", "AP"])
    assert op["threshold_by_view"]["AP"] > op["threshold_by_view"]["PA"]
    assert op["views_using_global_threshold"] == []
    thr = row_thresholds(pd.DataFrame({"view": views}), op)
    pred = (prob >= thr).astype(int)
    for v in ("PA", "AP"):
        assert m.specificity(y[views == v], pred[views == v]) >= 0.70
    # the original rule is always the single global threshold
    original = row_thresholds(pd.DataFrame({"view": views}), op, "original")
    assert np.all(original == op["threshold_probability"])
    assert op["threshold_probability"] == m.threshold_for_specificity(y, prob, 0.70)


def test_per_view_falls_back_and_rejects_unknown_views():
    import pandas as pd

    from cxr_eval.eval.operating_point import freeze_thresholds, row_thresholds

    y = np.array([0, 1, 0, 1, 1, 1])
    prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.6])
    views = np.array(["PA", "PA", "PA", "AP", "AP", "AP"])  # AP has no negatives
    op = freeze_thresholds(y, prob, views, 0.70, "per_view", ["PA", "AP"])
    assert op["views_using_global_threshold"] == ["AP"]
    assert op["threshold_by_view"]["AP"] == op["threshold_probability"]
    with pytest.raises(ValueError, match="LATERAL"):
        row_thresholds(pd.DataFrame({"view": ["PA", "LATERAL"]}), op)
    with pytest.raises(ValueError):
        freeze_thresholds(y, prob, views, 0.70, "per_patient", ["PA", "AP"])
    glob = freeze_thresholds(y, prob, views, 0.70, "global", ["PA", "AP"])
    assert "threshold_by_view" not in glob
    assert np.all(row_thresholds(pd.DataFrame({"view": ["PA", "AP"]}), glob) == glob["threshold_probability"])


def test_failed_text_names_only_failed_criteria():
    crits = [{"id": "AC-1", "status": FAIL}, {"id": "AC-2", "status": PASS},
             {"id": "AC-4", "status": FAIL}, {"id": "AC-9", "status": NOT_EVALUATED}]
    assert _failed_text(crits) == "; AC-1, AC-4 not met"
    assert _failed_text([{"id": "AC-1", "status": PASS}]) == ""


@pytest.mark.parametrize("name", sorted(REVIEW_SHEETS))
def test_manual_review_unfilled_is_not_evaluated_and_filled_is_counted(tmp_path, name):
    rel, column = REVIEW_SHEETS[name]
    assert manual_review_counts(tmp_path, REVIEW_SHEETS[name]) == {"status": "not run"}
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_text(f"patientId,{column},notes\na,,\nb,,\nc,,\n", encoding="utf-8")
    assert manual_review_counts(tmp_path, REVIEW_SHEETS[name])["status"] == "not evaluated (review sheet not filled)"
    path.write_text(f"patientId,{column},notes\na,lungs,\nb, lungs ,\nc,,\n", encoding="utf-8")
    result = manual_review_counts(tmp_path, REVIEW_SHEETS[name])
    assert result == {"status": "done", "reviewed": 2, "sample_size": 3, "counts": {"lungs": 2}}


def test_manual_review_sheet_without_its_column_fails_loudly(tmp_path):
    rel, _ = REVIEW_SHEETS["gradcam"]
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_text("patientId,notes\na,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="category"):
        manual_review_counts(tmp_path)
