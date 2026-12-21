"""Tests for evaluation metrics, the frozen operating point, acceptance verdicts and the criteria lock."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from cxr_eval.config import load_params
from cxr_eval.eval import bench
from cxr_eval.eval import metrics as m
from cxr_eval.eval.operating_point import row_thresholds
from cxr_eval.report.acceptance import FAIL, NOT_EVALUATED, PASS, verdicts
from cxr_eval.report.criteria_lock import check_locked
from cxr_eval.report.render import (
    FULL_PRECISION_FILE,
    REVIEW_SHEETS,
    _failed_text,
    _prior_runs_section,
    _prior_runs_sentence,
    _unsettled_checks,
    _view_tag_caveat,
    f,
    load_prior_runs,
    manual_review_counts,
    predictive_values,
    prevalence,
)
from cxr_eval.stages.failure_modes import TAG_DESCRIPTIONS, enrichment
from cxr_eval.stages.select_and_freeze import temperature_at_bound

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
    assert not temperature_at_bound(t)


def test_temperature_at_a_search_bound_is_flagged():
    # Guards the limits in select_and_freeze against a change of the search range in metrics.fit_temperature.
    y = np.array([0, 1] * 50)
    logit = np.where(y == 1, 1.0, -1.0)
    assert temperature_at_bound(m.fit_temperature(logit, y))   # perfectly separated: T runs to the lower bound
    assert temperature_at_bound(m.fit_temperature(-logit, y))  # always wrong: T runs to the upper bound


def test_operating_point_without_a_threshold_mode_fails_loudly():
    frame = pd.DataFrame({"view": ["PA"]})
    with pytest.raises(KeyError, match="threshold_mode"):
        row_thresholds(frame, {"threshold_probability": 0.2})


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


def _saved_run(folder: Path, auroc: float, failed: list[str]) -> None:
    stat = {"point": auroc, "ci_lower": auroc - 0.02, "ci_upper": auroc + 0.02}
    overall = {"auroc": stat, "sensitivity": stat, "specificity": stat, "ece_temperature_scaled": stat}
    criteria = [{"id": f"AC-{i}", "status": "fail" if f"AC-{i}" in failed else "pass"} for i in range(1, 10)]
    folder.mkdir(parents=True)
    (folder / "evaluation.json").write_text(json.dumps({"selected_arch": "resnet50", "overall": overall}))
    (folder / "acceptance.json").write_text(json.dumps({"primary_verdict": "does not meet primary criteria",
                                                        "criteria": criteria}))


def test_report_discloses_earlier_scorings_of_the_test_split(tmp_path):
    assert _prior_runs_sentence([]) == "The test set was scored once after freezing."
    _saved_run(tmp_path / "runs" / "v1", 0.897, ["AC-4", "AC-6"])
    _saved_run(tmp_path / "runs" / "v2", 0.867, ["AC-1"])
    prior = load_prior_runs(tmp_path, ["runs/v1", "runs/v2"])
    sentence = _prior_runs_sentence(prior)
    assert "scored once" not in sentence and "2 earlier run(s) (v1, v2)" in sentence
    assert "pre-registered run (v1)" in sentence
    section = "\n".join(_prior_runs_section(prior, None))
    assert "Pre-registered run (v1)" in section and "AUROC 0.897 (0.877–0.917)" in section
    assert "| v1 | resnet50 | 0.897 (0.877–0.917) | 0.897 | 0.897 | AC-4, AC-6 |" in section
    assert "| v2 | resnet50 | 0.867 (0.847–0.887) | 0.867 | 0.867 | AC-1 |" in section


def test_missing_prior_run_file_fails_loudly(tmp_path):
    _saved_run(tmp_path / "runs" / "v1", 0.9, [])
    (tmp_path / "runs" / "v1" / "acceptance.json").unlink()
    with pytest.raises(FileNotFoundError, match="acceptance.json"):
        load_prior_runs(tmp_path, ["runs/v1"])


def test_report_stage_depends_on_every_prior_run_file():
    params = load_params(ROOT / "params.yaml")
    deps = set(yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]["report"]["deps"])
    for rel in params["report"]["prior_test_runs"]:
        for name in ("evaluation", "acceptance"):
            assert f"{rel}/{name}.json" in deps
            assert (ROOT / rel / f"{name}.json").exists()
        if (ROOT / rel / FULL_PRECISION_FILE).exists():
            assert f"{rel}/{FULL_PRECISION_FILE}" in deps


def test_prior_run_full_precision_file_is_used_and_cross_checked(tmp_path):
    # Regression: v1's specificity CI was stored as 0.7195-0.7705 and printed 0.720-0.770; exact 0.719463-0.770509.
    _saved_run(tmp_path / "runs" / "v1", 0.897, [])
    folder = tmp_path / "runs" / "v1"
    ev = json.loads((folder / "evaluation.json").read_text())
    ev["overall"]["specificity"] = {"point": 0.7442, "ci_lower": 0.7195, "ci_upper": 0.7705}
    (folder / "evaluation.json").write_text(json.dumps(ev))
    full = {"specificity": {"point": 0.744162, "ci_lower": 0.719463, "ci_upper": 0.770509}}
    (folder / FULL_PRECISION_FILE).write_text(json.dumps({"overall": full}))
    section = "\n".join(_prior_runs_section(load_prior_runs(tmp_path, ["runs/v1"]), None))
    assert "specificity 0.744 (0.719–0.771)" in section
    full["specificity"]["ci_lower"] = 0.7210  # does not round to the stored 0.7195
    (folder / FULL_PRECISION_FILE).write_text(json.dumps({"overall": full}))
    with pytest.raises(ValueError, match="does not round"):
        load_prior_runs(tmp_path, ["runs/v1"])


def _bench_frame(n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({
        "label": y, "logit_clean": rng.normal(size=n) + 1.5 * y, "logit_noise_0.05": rng.normal(size=n) + 1.0 * y,
        "group_id": rng.integers(0, n // 2, n).astype(str), "sex": rng.choice(["F", "M"], n),
        "age_band": rng.choice(["18-59", "60-100"], n), "view": rng.choice(["PA", "AP"], n),
    })


def test_ppv_npv_match_the_confusion_matrix_and_bayes_rule():
    frame = _bench_frame()
    o = bench.headline(frame, "logit_clean", 1.0, 0.5, 50, 0, 10)
    c = o["confusion"]
    assert o["ppv"]["point"] == pytest.approx(c["tp"] / (c["tp"] + c["fp"]), abs=1e-4)
    assert o["npv"]["point"] == pytest.approx(c["tn"] / (c["tn"] + c["fn"]), abs=1e-4)
    # Bayes' rule at the study's own prevalence gives back the measured values.
    sens, spec = c["tp"] / (c["tp"] + c["fn"]), c["tn"] / (c["tn"] + c["fp"])
    ppv, npv = predictive_values(sens, spec, o["positives"] / o["n"])
    assert ppv == pytest.approx(c["tp"] / (c["tp"] + c["fp"]))
    assert npv == pytest.approx(c["tn"] / (c["tn"] + c["fn"]))
    assert predictive_values(0.8, 0.7, 0.05)[0] < predictive_values(0.8, 0.7, 0.5)[0]


def test_subgroup_gap_and_robustness_drop_cis_are_paired_and_bracket_the_point():
    frame = _bench_frame()
    cfg = {"age_bands": [[18, 59], [60, 100]], "views": ["PA", "AP"], "min_pos_for_evaluable": 10,
           "min_neg_for_evaluable": 10}
    o = bench.headline(frame, "logit_clean", 1.0, 0.5, 50, 0, 10)
    rows = [r for r in bench.subgroups(frame, "logit_clean", 1.0, 0.5, cfg, o, 0.05, 200, 0) if r["evaluable"]]
    assert rows
    for r in rows:
        for key in ("sensitivity_gap", "auroc_gap"):
            assert r[f"{key}_ci_lower"] <= r[key] <= r[f"{key}_ci_upper"]
    rob = bench.robustness(frame, ["clean", "noise_0.05"], 1.0, 0.5, 0.05, 0.03, 200, 0)
    noisy = rob[1]
    for key in ("sensitivity_drop", "auroc_drop"):
        assert noisy[f"{key}_ci_lower"] <= noisy[key] <= noisy[f"{key}_ci_upper"]
    assert "sensitivity_drop_ci_lower" not in rob[0]  # clean has no drop


def test_unsettled_checks_name_cis_that_include_the_limit():
    crit = {"subgroup_max_gap": 0.05, "robust_sensitivity_drop_max": 0.05, "robust_auroc_drop_max": 0.03}
    ev = {"subgroups": [
              {"subgroup": "view=PA", "evaluable": True, "sensitivity_gap_ci_lower": -0.09,
               "sensitivity_gap_ci_upper": 0.01, "auroc_gap_ci_lower": -0.02, "auroc_gap_ci_upper": 0.02},
              {"subgroup": "view=AP", "evaluable": False}],
          "robustness": [{"condition": "clean"},
                         {"condition": "noise_0.05", "sensitivity_drop_ci_lower": -0.02,
                          "sensitivity_drop_ci_upper": 0.02, "auroc_drop_ci_lower": 0.01,
                          "auroc_drop_ci_upper": 0.04}]}
    assert _unsettled_checks(ev, crit) == ["AC-4 view=PA", "AC-7 noise_0.05 auroc drop"]


def test_view_tag_caveat_only_for_the_per_view_rule():
    assert _view_tag_caveat({"threshold_mode": "global", "threshold_probability": 0.2}) is None
    assert _view_tag_caveat(None) is None
    text = _view_tag_caveat({"threshold_mode": "per_view", "threshold_probability": 0.2,
                             "threshold_by_view": {"AP": 0.4, "PA": 0.05}})
    assert "8-fold" in text and "AP ≥ 0.4000 vs PA ≥ 0.0500" in text


def test_bench_stores_full_precision_so_documents_round_once():
    # Regression: values were stored at 4 decimals, then printed at 3, so 2126/2955 = 0.71946 became 0.7195 -> 0.720.
    frame = _bench_frame()
    o = bench.headline(frame, "logit_clean", 1.0, 0.5, 50, 0, 10)
    c = o["confusion"]
    assert o["specificity"]["point"] == c["tn"] / (c["tn"] + c["fp"])
    assert o["sensitivity"]["point"] == c["tp"] / (c["tp"] + c["fn"])
    rows = bench.robustness(frame, ["clean", "noise_0.05"], 1.0, 0.5, 0.05, 0.03, 50, 0)
    assert rows[0]["specificity"] == o["specificity"]["point"]
    assert f(2126 / 2955) == "0.719"


def test_split_prevalence_is_computed_from_the_counts():
    assert f(prevalence({"images": 17722, "positives": 3907, "prevalence": 0.2205})) == "0.220"
    assert prevalence({"prevalence": 0.25}) == 0.25


def test_failure_mode_shares_are_stored_unrounded():
    pos = pd.DataFrame({"pred": [0, 0, 0, 1, 1, 1, 1], **{t: [True, False, False, True, False, False, False]
                                                        for t in TAG_DESCRIPTIONS}})
    row = enrichment(pos)[0]
    assert row["fn_share"] == 1 / 3 and row["tp_share"] == 1 / 4 and row["enrichment_fn_over_tp"] == (1 / 3) / (1 / 4)
