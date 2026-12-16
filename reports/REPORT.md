# Scientific Evaluation Report: Chest X-ray Pneumonia Triage Model

> **Research use only. Not a medical device. Not for clinical decision-making.**

Every number below is read from the pipeline's output files (`scripts/verify_report.py` re-checks this). Acceptance criteria were fixed and committed before training (`docs/ACCEPTANCE_CRITERIA.md` v1.0).

## 1. Intended use

Research prototype of a triage aid: from one frontal chest X-ray (PA or AP) of an adult (18–100), output a probability of lung opacity suggestive of pneumonia and a "review sooner" flag at a fixed threshold. Not for diagnosis, children, lateral views or any clinical use. Reference label: RSNA radiologist class `Lung Opacity` (not a confirmed clinical diagnosis).

## 2. Data and cohorts

RSNA Pneumonia Detection Challenge training images, split 70/15/15 by **nih_patient_id** via RSNA's RSNA→NIH mapping; leakage check passed; 0 patient groups merged because of identical images.

| Split | Images (all) | Intended-use images | Positives (intended use) | Prevalence |
|---|---|---|---|---|
| train | 18,683 | 17,722 | 3,907 | 0.221 |
| val | 3,999 | 3,865 | 859 | 0.222 |
| test | 4,002 | 3,816 | 861 | 0.226 |

**View confounding:** positive rate AP 0.383, PA 0.093 (AP/PA ratio 4.12, Cramér's V 0.346). A predictor using only view reaches validation AUROC 0.719; view + sex + age band 0.727. Ages > 100: 5 images (excluded from evaluation). Exact duplicate groups: 1.

## 3. Methods

ImageNet-pretrained densenet121, resnet50 fine-tuned at 224 px (PyTorch 2.6.0+cu124, device cuda, mixed precision True, seed 42), unweighted BCE, Gaussian-noise augmentation (σ ≤ 0.05), AdamW lr 0.0001, up to 15 epochs with early stopping on validation AUROC. Experiment tracking: mlflow (Azure ML not used).

Training used all 18,683 train-split images, including 961 outside the intended-use cohort (age outside 18–100 or view not PA/AP). Early stopping, model selection, temperature, thresholds and every reported result use the intended-use cohort only.

Model selected on validation AUROC (densenet121 0.8775, resnet50 0.8808) → **resnet50**. Temperature scaling fitted on validation (T = 1.453). Decision rule frozen on validation (per-view thresholds (deviation D-1): AP ≥ 0.4036, PA ≥ 0.0504; original single threshold 0.1787) at target specificity 0.7 (validation specificity 0.700, sensitivity 0.803). This model's test predictions were made once, after freezing. The same test split had already been scored for 2 earlier run(s) (v1-baseline, v2), and the training changes in this run were chosen after seeing those results, so its test estimates are somewhat optimistic. The pre-registered run (v1-baseline) was frozen and scored before any test result was seen; its results are in §4. 95% CIs: patient-level percentile bootstrap, 2000 resamples.

## 4. Results against acceptance criteria (test set, intended-use cohort)

n = 3,816 (861 positive). Confusion at frozen threshold: TP 708, FN 153, FP 829, TN 2126. At the test prevalence (0.226): PPV 0.461 (0.406–0.512), NPV 0.933 (0.921–0.945). With the same sensitivity and specificity at an assumed worklist prevalence (Bayes' rule, illustrative): at 5%: PPV 0.134, NPV 0.987; at 10%: PPV 0.246, NPV 0.973.

| ID | Criterion | Target | Result | Status |
|---|---|---|---|---|
| AC-1 | Sensitivity at frozen threshold (primary) | ≥ 0.85 and CI lower ≥ 0.8 | 0.822 (95% CI 0.780–0.860) | **FAIL** |
| AC-2 | Specificity at frozen threshold (primary) | ≥ 0.65 | 0.720 (95% CI 0.698–0.742) | **PASS** |
| AC-3 | AUROC (secondary) | ≥ 0.85 | 0.900 (95% CI 0.883–0.916) | **PASS** |
| AC-4 | Subgroup sensitivity (primary) | each ≥ overall − 0.05 | worst gap -0.029 (age_band=60-79); 7 evaluable | **PASS** |
| AC-5 | Subgroup AUROC (secondary) | each ≥ overall − 0.05 | worst gap -0.030 (view=PA); 7 evaluable | **PASS** |
| AC-6 | Calibration (ECE, temperature-scaled) (secondary) | ≤ 0.05 | 0.022 (95% CI 0.019–0.035) | **PASS** |
| AC-7 | Robustness: Gaussian noise (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | noise_0.05: sens drop +0.000, AUROC drop +0.018 | **PASS** |
| AC-8 | Robustness: contrast (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | contrast_0.8: sens drop -0.012, AUROC drop +0.001; contrast_1.2: sens drop +0.004, AUROC drop -0.001 | **PASS** |
| AC-9 | Grad-CAM pointing game (secondary) | ≥ 0.6 | 0.645 on 708 true positives (random-point chance 0.139) | **PASS** |

**Overall: does not meet primary criteria.**

### Original rule (single threshold), reported as the change rule requires

Deviation D-1 (`docs/ACCEPTANCE_CRITERIA.md` §9) replaced the single threshold with one per view after test results had been seen. The table below applies the original, locked rule to the same predictions.

| ID | Criterion | Result | Status |
|---|---|---|---|
| AC-1 | Sensitivity at frozen threshold | 0.880 (95% CI 0.843–0.909) | **PASS** |
| AC-2 | Specificity at frozen threshold | 0.724 (95% CI 0.699–0.751) | **PASS** |
| AC-3 | AUROC | 0.900 (95% CI 0.883–0.916) | **PASS** |
| AC-4 | Subgroup sensitivity | worst gap -0.236 (view=PA); 7 evaluable; below limit: view=PA | **FAIL** |
| AC-5 | Subgroup AUROC | worst gap -0.030 (view=PA); 7 evaluable | **PASS** |
| AC-6 | Calibration (ECE, temperature-scaled) | 0.022 (95% CI 0.019–0.035) | **PASS** |
| AC-7 | Robustness: Gaussian noise | noise_0.05: sens drop -0.057, AUROC drop +0.018 | **PASS** |
| AC-8 | Robustness: contrast | contrast_0.8: sens drop -0.013, AUROC drop +0.001; contrast_1.2: sens drop +0.002, AUROC drop -0.001 | **PASS** |
| AC-9 | Grad-CAM pointing game | 0.628 on 758 true positives (random-point chance 0.138) | **PASS** |

**Overall under the original rule: does not meet primary criteria.**

### Pre-registered run (v1-baseline): first scoring of the test split

Trained and frozen under the original plan, with the original single threshold, and scored before any test result had been seen, so this is the unbiased test estimate. Model resnet50: AUROC 0.897 (0.879–0.913), sensitivity 0.884 (0.848–0.911), specificity 0.744 (0.720–0.770), ECE (temperature-scaled) 0.115 (0.102–0.128). Verdict: does not meet primary criteria; AC-4, AC-6, AC-7 not met. Saved in `reports/runs/v1-baseline/`.

Every scoring of the same test split (each run's own decision rule):

| Run | Model | AUROC (95% CI) | Sensitivity | Specificity | Criteria not met |
|---|---|---|---|---|---|
| v1-baseline | resnet50 | 0.897 (0.879–0.913) | 0.884 | 0.744 | AC-4, AC-6, AC-7 |
| v2 | densenet121 | 0.867 (0.845–0.887) | 0.846 | 0.745 | AC-1, AC-4, AC-5, AC-9 |
| this run | resnet50 | 0.900 (0.883–0.916) | 0.822 | 0.720 | see table above |

### Subgroups

Gap = subgroup minus overall; its 95% CI is paired (subgroup and overall recomputed on each resample). The verdicts use the point gap, as the locked criteria define.

| Subgroup | n (pos) | Sensitivity (95% CI) | AUROC (95% CI) | Sensitivity gap (95% CI) | AUROC gap (95% CI) |
|---|---|---|---|---|---|
| sex=F | 1,647 (340) | 0.809 (0.747–0.863) | 0.886 (0.861–0.908) | -0.013 (-0.061 to +0.031) | -0.014 (-0.035 to +0.005) |
| sex=M | 2,169 (521) | 0.831 (0.769–0.878) | 0.909 (0.887–0.929) | +0.009 (-0.026 to +0.034) | +0.009 (-0.004 to +0.020) |
| age_band=18-39 | 1,063 (252) | 0.853 (0.760–0.914) | 0.913 (0.882–0.934) | +0.031 (-0.043 to +0.077) | +0.013 (-0.013 to +0.030) |
| age_band=40-59 | 1,779 (397) | 0.824 (0.756–0.879) | 0.907 (0.878–0.930) | +0.001 (-0.045 to +0.039) | +0.006 (-0.014 to +0.021) |
| age_band=60-79 | 920 (203) | 0.793 (0.723–0.850) | 0.873 (0.843–0.899) | -0.029 (-0.099 to +0.029) | -0.028 (-0.056 to -0.001) |
| age_band=80-100 | 54 (9) | not evaluable (< 50 pos / 50 neg) | — | — | — |
| view=PA | 2,145 (205) | 0.844 (0.785–0.892) | 0.870 (0.841–0.894) | +0.022 (-0.034 to +0.077) | -0.030 (-0.055 to -0.006) |
| view=AP | 1,671 (656) | 0.816 (0.762–0.861) | 0.871 (0.843–0.895) | -0.007 (-0.027 to +0.010) | -0.030 (-0.047 to -0.014) |

Within-view AUROC (view cannot help inside a view) is the `view=` rows above. Metadata-only baseline on test: view only 0.709, view + sex + age band 0.717. False-positive rate by negative class: No Lung Opacity / Not Normal 0.435, Normal 0.069.

### Calibration and robustness

ECE raw 0.031 → temperature-scaled 0.022 (0.019–0.035); Brier raw 0.099 → 0.099. Robustness (same threshold): clean sens 0.822, spec 0.720, AUROC 0.900; noise_0.05 sens 0.822, spec 0.425, AUROC 0.882; contrast_0.8 sens 0.834, spec 0.702, AUROC 0.899; contrast_1.2 sens 0.819, spec 0.729, AUROC 0.901.

Drops from clean with paired 95% CIs (the verdicts use the point drops): noise_0.05 sens drop +0.000 (-0.027 to +0.026), AUROC drop +0.018 (+0.012 to +0.026); contrast_0.8 sens drop -0.012 (-0.022 to -0.002), AUROC drop +0.001 (-0.000 to +0.002); contrast_1.2 sens drop +0.004 (-0.004 to +0.011), AUROC drop -0.001 (-0.002 to +0.000).

Secondary model densenet121 (reported only): test AUROC 0.894 (0.876–0.911).

## 5. Explainability

Grad-CAM peak inside a radiologist box for 0.645 of 708 test true positives (a random point would hit 0.139). Mean share of Grad-CAM mass in the outer image border (where markers and text sit): 0.171. 3 of 708 maps were empty (no positive activation); they count as misses in the pointing game and are left out of the border share.

Manual review of random Grad-CAM maps: not evaluated (review sheet not filled).

## 6. Annotation quality

RSNA radiologist label vs NIH text-mined label (Pneumonia/Consolidation/Infiltration) on 26,684 images: disagreement 0.399 (0.393–0.406), Cohen's kappa 0.202 (0.190–0.214). RSNA chose these images using the NIH labels, so this is not a population rate.

## 7. Failure modes

153 false negatives of 861 test positives. Candidate causes most over-represented among misses (share among FN vs TP): age_80_plus 0.03 vs 0.01; small_opacity 0.49 vs 0.20; nih_not_pneumonia_like 0.42 vs 0.24. 27 misses carry no tag. Tags are hypotheses for manual review.

Manual review of the most confident misses: not evaluated (review sheet not filled).

## 8. Limitations and residual risks

- Criteria not met with deviation D-1: AC-1; under the original single-threshold rule: AC-4. The decision rule (not the acceptance thresholds) was changed after test results had been seen (`docs/ACCEPTANCE_CRITERIA.md` §9), so test estimates are somewhat optimistic.
- The test split was scored for 3 training runs; every change after v1-baseline was chosen with earlier test results in view, so this run's test estimates are somewhat optimistic. v1-baseline (§4) is the unbiased estimate; an unbiased estimate for this model needs a test set it has never been scored on, ideally from another institution.
- Validation data were used for early stopping, model selection, temperature and thresholds, so the validation figures in §3 are optimistic; only test figures are reported as results.
- Single public dataset from one institution (NIH Clinical Center); no external validation.
- Reference standard is an image-only radiologist read of possible pneumonia, not a clinical diagnosis.
- RSNA prevalence is enriched by design, so positive predictive value in a real worklist would be lower (§4 gives PPV at assumed lower prevalences).
- View position (AP vs PA) is a known shortcut; see within-view results and the metadata-only baseline.
- Exact-hash duplicate detection misses near-duplicates.
- Grad-CAM shows where the model's evidence is, not why; the pointing game uses boxes only on positives.
- The per-view rule (deviation D-1) needs a correct view label (PA/AP, from the DICOM header) for every image at use: the thresholds differ about 8-fold (AP ≥ 0.4036 vs PA ≥ 0.0504), so a wrong label applies the wrong threshold, and an image without a valid label cannot be scored.
- Each architecture was trained once (seed 42); seed-to-seed variation was not measured. The architectures' validation AUROCs differ by 0.0033, and test AUROC is 0.897 for v1-baseline vs 0.900 here; differences of that size may be within training noise.
- AC-4, AC-5, AC-7 and AC-8 compare point estimates with their limits, as locked. For 4 of these checks the paired 95% CI includes the limit (AC-4 sex=F; AC-4 age_band=60-79; AC-5 age_band=60-79; AC-5 view=PA), so their pass or fail is not settled at this sample size.
- Discrimination within each view (AUROC PA 0.870, AP 0.871) is the limit: neither the single threshold nor per-view thresholds meet every primary criterion. Input was 224 px; a higher input resolution (e.g. 512 px, to help with small opacities) is future work. It would need the model, temperature and threshold frozen on validation first, and a fresh or explicitly disclosed reuse of the test split.
- Under noise_0.05, specificity at the frozen rule falls from 0.720 to 0.425: the ranking may hold while the operating point moves. AC-7/AC-8 check only sensitivity and AUROC.
- AC-7 tests Gaussian noise (σ = 0.05) of the same type, and within the range, used in training augmentation (σ ≤ 0.05). A pass shows robustness to that noise, not general robustness to image degradation.

## 9. Reproducibility

`dvc repro` rebuilds every number from the raw download (README §2–3). Source files: `reports/data/split_summary.json`, `reports/data/risk_assessment.json`, `reports/data/nih_mapping_check.json`, `reports/annotation/annotation_quality.json`, `reports/frozen/operating_point.json`, `reports/eval/evaluation.json`, `reports/eval/gradcam.json`, `reports/failure/failure_modes.json`.
