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

**View confounding:** positive rate {'AP': 0.3831, 'PA': 0.0929} (AP/PA ratio 4.12, Cramér's V 0.346). A predictor using only view reaches validation AUROC 0.719; view + sex + age band 0.727. Ages > 100: 5 images (excluded from evaluation). Exact duplicate groups: 1.

## 3. Methods

ImageNet-pretrained densenet121, resnet50 fine-tuned at 224 px (PyTorch 2.6.0+cu124, device cuda, mixed precision True, seed 42), BCE with pos_weight 3.442, AdamW lr 0.0001, up to 15 epochs with early stopping on validation AUROC. Experiment tracking: mlflow (Azure ML not used).

Model selected on validation AUROC: {'densenet121': 0.8804, 'resnet50': 0.8836} → **resnet50**. Temperature scaling fitted on validation (T = 1.456). Threshold frozen on validation at target specificity 0.7 (validation specificity 0.700, sensitivity 0.888). The test set was scored once after freezing. 95% CIs: patient-level percentile bootstrap, 2000 resamples.

## 4. Results against acceptance criteria (test set, intended-use cohort)

n = 3,816 (861 positive). Confusion at frozen threshold: TP 761, FN 100, FP 756, TN 2199.

| ID | Criterion | Target | Result | Status |
|---|---|---|---|---|
| AC-1 | Sensitivity at frozen threshold (primary) | ≥ 0.85 and CI lower ≥ 0.8 | 0.884 (95% CI 0.848–0.911) | **PASS** |
| AC-2 | Specificity at frozen threshold (primary) | ≥ 0.65 | 0.744 (95% CI 0.720–0.770) | **PASS** |
| AC-3 | AUROC (secondary) | ≥ 0.85 | 0.897 (95% CI 0.879–0.913) | **PASS** |
| AC-4 | Subgroup sensitivity (primary) | each ≥ overall − 0.05 | worst gap -0.250 (view=PA); 7 evaluable; below limit: view=PA | **FAIL** |
| AC-5 | Subgroup AUROC (secondary) | each ≥ overall − 0.05 | worst gap -0.037 (age_band=60-79); 7 evaluable | **PASS** |
| AC-6 | Calibration (ECE, temperature-scaled) (secondary) | ≤ 0.05 | 0.115 (95% CI 0.102–0.128) | **FAIL** |
| AC-7 | Robustness: Gaussian noise (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | noise_0.05: sens drop +0.016, AUROC drop +0.115 | **FAIL** |
| AC-8 | Robustness: contrast (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | contrast_0.8: sens drop -0.005, AUROC drop +0.001; contrast_1.2: sens drop +0.023, AUROC drop +0.001 | **PASS** |
| AC-9 | Grad-CAM pointing game (secondary) | ≥ 0.6 | 0.615 on 761 true positives (random-point chance 0.138) | **PASS** |

**Overall: does not meet primary criteria.**

### Subgroups

| Subgroup | n (pos) | Sensitivity (95% CI) | AUROC (95% CI) | Gap sens / AUROC |
|---|---|---|---|---|
| sex=F | 1,647 (340) | 0.874 (0.818–0.916) | 0.883 (0.858–0.905) | -0.010 / -0.014 |
| sex=M | 2,169 (521) | 0.891 (0.846–0.926) | 0.906 (0.883–0.926) | +0.007 / +0.009 |
| age_band=18-39 | 1,063 (252) | 0.889 (0.816–0.940) | 0.909 (0.879–0.928) | +0.005 / +0.012 |
| age_band=40-59 | 1,779 (397) | 0.902 (0.854–0.934) | 0.908 (0.879–0.931) | +0.018 / +0.011 |
| age_band=60-79 | 920 (203) | 0.847 (0.763–0.906) | 0.860 (0.826–0.889) | -0.037 / -0.037 |
| age_band=80-100 | 54 (9) | not evaluable (< 50 pos / 50 neg) | — | — |
| view=PA | 2,145 (205) | 0.634 (0.552–0.707) | 0.871 (0.842–0.895) | -0.250 / -0.026 |
| view=AP | 1,671 (656) | 0.962 (0.942–0.976) | 0.863 (0.835–0.887) | +0.078 / -0.034 |

Within-view AUROC (view cannot help inside a view) is the `view=` rows above. Metadata-only baseline on test: view only 0.709, view + sex + age band 0.717. False-positive rate by negative class: No Lung Opacity / Not Normal 0.419, Normal 0.032.

### Calibration and robustness

ECE raw 0.106 → temperature-scaled 0.115 (0.102–0.128); Brier raw 0.124 → 0.122. Robustness (same threshold): clean sens 0.884, AUROC 0.897; noise_0.05 sens 0.868, AUROC 0.782; contrast_0.8 sens 0.888, AUROC 0.896; contrast_1.2 sens 0.861, AUROC 0.896.

Secondary model densenet121 (reported only): test AUROC 0.896 (0.877–0.913).

## 5. Explainability

Grad-CAM peak inside a radiologist box for 0.615 of 761 test true positives (a random point would hit 0.138). Mean share of Grad-CAM mass in the outer image border (where markers and text sit): 0.171.

Manual review of random Grad-CAM maps: pending owner review.

## 6. Annotation quality

RSNA radiologist label vs NIH text-mined label (Pneumonia/Consolidation/Infiltration) on 26,684 images: disagreement 0.399 (0.393–0.406), Cohen's kappa 0.202 (0.190–0.214). RSNA chose these images using the NIH labels, so this is not a population rate.

## 7. Failure modes

100 false negatives of 861 test positives. Candidate causes most over-represented among misses (share among FN vs TP): view_pa 0.75 vs 0.17; small_opacity 0.63 vs 0.20; age_80_plus 0.02 vs 0.01. 2 misses carry no tag. Tags are hypotheses for manual review.

## 8. Limitations and residual risks

- Criteria not met: AC-4, AC-6, AC-7. Reported as not met; criteria were not changed after results.
- Single public dataset from one institution (NIH Clinical Center); no external validation.
- Reference standard is an image-only radiologist read of possible pneumonia, not a clinical diagnosis.
- RSNA prevalence is enriched by design, so positive predictive value in a real worklist would be lower.
- View position (AP vs PA) is a known shortcut; see within-view results and the metadata-only baseline.
- Exact-hash duplicate detection misses near-duplicates.
- Grad-CAM shows where the model's evidence is, not why; the pointing game uses boxes only on positives.

## 9. Reproducibility

`dvc repro` rebuilds every number from the raw download (README §2–3). Source files: `reports/data/split_summary.json`, `reports/data/risk_assessment.json`, `reports/data/nih_mapping_check.json`, `reports/annotation/annotation_quality.json`, `reports/frozen/operating_point.json`, `reports/eval/evaluation.json`, `reports/eval/gradcam.json`, `reports/failure/failure_modes.json`.
