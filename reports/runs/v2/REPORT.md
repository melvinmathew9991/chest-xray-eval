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

ImageNet-pretrained densenet121, resnet50 fine-tuned at 224 px (PyTorch 2.6.0+cu124, device cuda, mixed precision True, seed 42), unweighted BCE, view-balanced sampling (P(label) / P(label | view)), Gaussian-noise augmentation (σ ≤ 0.05), AdamW lr 3e-05, up to 15 epochs with early stopping on validation AUROC. Experiment tracking: mlflow (Azure ML not used).

Model selected on validation AUROC: {'densenet121': 0.8445, 'resnet50': 0.8334} → **densenet121**. Temperature scaling fitted on validation (T = 1.623). Threshold frozen on validation at target specificity 0.7 (validation specificity 0.700, sensitivity 0.841). The test set was scored once after freezing. 95% CIs: patient-level percentile bootstrap, 2000 resamples.

## 4. Results against acceptance criteria (test set, intended-use cohort)

n = 3,816 (861 positive). Confusion at frozen threshold: TP 728, FN 133, FP 755, TN 2200.

| ID | Criterion | Target | Result | Status |
|---|---|---|---|---|
| AC-1 | Sensitivity at frozen threshold (primary) | ≥ 0.85 and CI lower ≥ 0.8 | 0.846 (95% CI 0.803–0.879) | **FAIL** |
| AC-2 | Specificity at frozen threshold (primary) | ≥ 0.65 | 0.745 (95% CI 0.721–0.768) | **PASS** |
| AC-3 | AUROC (secondary) | ≥ 0.85 | 0.867 (95% CI 0.845–0.887) | **PASS** |
| AC-4 | Subgroup sensitivity (primary) | each ≥ overall − 0.05 | worst gap -0.197 (view=PA); 7 evaluable; below limit: view=PA | **FAIL** |
| AC-5 | Subgroup AUROC (secondary) | each ≥ overall − 0.05 | worst gap -0.059 (view=PA); 7 evaluable; below limit: view=PA | **FAIL** |
| AC-6 | Calibration (ECE, temperature-scaled) (secondary) | ≤ 0.05 | 0.024 (95% CI 0.020–0.039) | **PASS** |
| AC-7 | Robustness: Gaussian noise (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | noise_0.05: sens drop -0.005, AUROC drop +0.021 | **PASS** |
| AC-8 | Robustness: contrast (secondary) | sens drop ≤ 0.05, AUROC drop ≤ 0.03 | contrast_0.8: sens drop +0.007, AUROC drop -0.001; contrast_1.2: sens drop +0.005, AUROC drop +0.002 | **PASS** |
| AC-9 | Grad-CAM pointing game (secondary) | ≥ 0.6 | 0.419 on 728 true positives (random-point chance 0.140) | **FAIL** |

**Overall: does not meet primary criteria.**

### Subgroups

| Subgroup | n (pos) | Sensitivity (95% CI) | AUROC (95% CI) | Gap sens / AUROC |
|---|---|---|---|---|
| sex=F | 1,647 (340) | 0.818 (0.747–0.873) | 0.853 (0.822–0.880) | -0.028 / -0.015 |
| sex=M | 2,169 (521) | 0.864 (0.813–0.904) | 0.878 (0.850–0.903) | +0.018 / +0.011 |
| age_band=18-39 | 1,063 (252) | 0.877 (0.804–0.927) | 0.878 (0.837–0.908) | +0.032 / +0.011 |
| age_band=40-59 | 1,779 (397) | 0.851 (0.788–0.898) | 0.878 (0.842–0.907) | +0.006 / +0.011 |
| age_band=60-79 | 920 (203) | 0.803 (0.718–0.867) | 0.836 (0.798–0.868) | -0.043 / -0.031 |
| age_band=80-100 | 54 (9) | not evaluable (< 50 pos / 50 neg) | — | — |
| view=PA | 2,145 (205) | 0.649 (0.571–0.714) | 0.808 (0.769–0.840) | -0.197 / -0.059 |
| view=AP | 1,671 (656) | 0.907 (0.873–0.934) | 0.847 (0.816–0.874) | +0.061 / -0.020 |

Within-view AUROC (view cannot help inside a view) is the `view=` rows above. Metadata-only baseline on test: view only 0.709, view + sex + age band 0.717. False-positive rate by negative class: No Lung Opacity / Not Normal 0.397, Normal 0.062.

### Calibration and robustness

ECE raw 0.057 → temperature-scaled 0.024 (0.020–0.039); Brier raw 0.115 → 0.112. Robustness (same threshold): clean sens 0.846, AUROC 0.867; noise_0.05 sens 0.850, AUROC 0.847; contrast_0.8 sens 0.839, AUROC 0.869; contrast_1.2 sens 0.841, AUROC 0.866.

Secondary model resnet50 (reported only): test AUROC 0.853 (0.829–0.875).

## 5. Explainability

Grad-CAM peak inside a radiologist box for 0.419 of 728 test true positives (a random point would hit 0.140). Mean share of Grad-CAM mass in the outer image border (where markers and text sit): 0.349. 34 of 728 maps were empty (no positive activation); they count as misses in the pointing game and are left out of the border share.

Manual review of random Grad-CAM maps: pending owner review.

## 6. Annotation quality

RSNA radiologist label vs NIH text-mined label (Pneumonia/Consolidation/Infiltration) on 26,684 images: disagreement 0.399 (0.393–0.406), Cohen's kappa 0.202 (0.190–0.214). RSNA chose these images using the NIH labels, so this is not a population rate.

## 7. Failure modes

133 false negatives of 861 test positives. Candidate causes most over-represented among misses (share among FN vs TP): small_opacity 0.59 vs 0.19; view_pa 0.54 vs 0.18; age_80_plus 0.02 vs 0.01. 6 misses carry no tag. Tags are hypotheses for manual review.

## 8. Limitations and residual risks

- Criteria not met: AC-1, AC-4, AC-5, AC-9. Reported as not met; criteria were not changed after results.
- Single public dataset from one institution (NIH Clinical Center); no external validation.
- Reference standard is an image-only radiologist read of possible pneumonia, not a clinical diagnosis.
- RSNA prevalence is enriched by design, so positive predictive value in a real worklist would be lower.
- View position (AP vs PA) is a known shortcut; see within-view results and the metadata-only baseline.
- Exact-hash duplicate detection misses near-duplicates.
- Grad-CAM shows where the model's evidence is, not why; the pointing game uses boxes only on positives.

## 9. Reproducibility

`dvc repro` rebuilds every number from the raw download (README §2–3). Source files: `reports/data/split_summary.json`, `reports/data/risk_assessment.json`, `reports/data/nih_mapping_check.json`, `reports/annotation/annotation_quality.json`, `reports/frozen/operating_point.json`, `reports/eval/evaluation.json`, `reports/eval/gradcam.json`, `reports/failure/failure_modes.json`.
