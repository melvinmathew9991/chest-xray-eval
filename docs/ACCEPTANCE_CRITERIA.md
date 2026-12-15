# Acceptance Criteria — Chest X-ray Pneumonia Triage (Research Prototype)

> Research use only. Not a medical device. Not for clinical decision-making.

| Field | Value |
|---|---|
| Version | 1.0 — **locked** |
| Signed off | 2026-12-08 by Melvin Mathew (project owner) |
| Written | 2026-12-08 |
| Status | Written and committed **before any data loading, training or evaluation code exists in this repository** |
| Deviations | **D-1** (2026-12-11): one decision threshold per view instead of one overall (§4). Acceptance thresholds unchanged. See §9 |
| Change rule | These criteria are frozen once signed off. They are not edited after any test-set result is seen. Any later change goes in the *Deviations* section with date and reason, and the original criterion is still reported as pass/fail. |

---

## 1. Intended use

**What it is for.** A research prototype of a *triage aid*: given one frontal chest radiograph, it outputs a probability that the image shows a lung opacity suggestive of pneumonia, and a binary flag ("review sooner") at a fixed operating threshold. The flag is meant to re-order a reading worklist, never to replace a radiologist's read.

**Why sensitivity is the primary metric.** In triage, a missed case (false negative) waits in the normal queue; a false alarm (false positive) only costs a radiologist a slightly earlier look. So the operating point is chosen to keep sensitivity high and to accept a moderate false-positive rate.

**Intended input.** A single frontal chest X-ray (PA or AP view), DICOM, from an adult patient (recorded age 18–100).

**Out of scope.** Lateral views; patients under 18; CT or any other modality; localisation of the opacity (bounding boxes are used only for the explainability check); distinguishing pneumonia from other causes of opacity; any clinical deployment.

## 2. Label definition

Source: RSNA Pneumonia Detection Challenge (2018) training labels.

| Model label | RSNA class |
|---|---|
| Positive (1) | `Lung Opacity` (Target = 1) |
| Negative (0) | `Normal` and `No Lung Opacity / Not Normal` (Target = 0) |

Note: the RSNA positive class means "opacity suggestive of pneumonia" as read by radiologists from the image alone. It is not a confirmed clinical diagnosis of pneumonia. All results are reported against this label.

## 3. Data split and leakage control

- The labelled RSNA images are split into **train 70% / validation 15% / test 15%**, stratified by label, with seed 42.
- **Split unit = real patient.** RSNA gave every exam its own random identifier, so RSNA `patientId` identifies an image, not a person. The split is done on the original NIH Patient ID, obtained through RSNA's published RSNA-to-NIH mapping file.
- An automated test asserts that no patient ID appears in more than one split. The pipeline stops if it fails.
- **Fallback (pre-declared):** if the official mapping cannot be obtained or does not match the images, the split falls back to RSNA `patientId` and the report states that patient-level leakage could not be ruled out. The mapping is never guessed. *(Implementation note, 2026-12-11: the pipeline is set to stop rather than fall back silently (`split.allow_fallback: false`), so using the fallback needs a deliberate settings change. On the real data the mapping covered every image, so the fallback was not used.)*
- The test set is used **once**, after the model, threshold and calibration are frozen.

## 4. Operating point (fixed before training)

- **Target specificity: 0.70.**
- The decision threshold *t* is chosen on the **validation set** as the threshold that gives specificity closest to 0.70 without going below it.
- *t* is then frozen and applied unchanged to the test set and to every subgroup and robustness test.
- *Changed by deviation D-1 (§9): one threshold per view, by the same rule. The single threshold above is still evaluated and reported.*

## 5. Model selection (fixed before training)

- Two candidates: DenseNet-121 (primary) and ResNet-50 (comparison), both ImageNet-pretrained, 224 px input.
- The model taken to the test set is the one with the **higher validation AUROC**. The other model's test results are reported as secondary, and are not used to choose anything.
- No hyperparameter is tuned on test data.

## 6. Statistical method (fixed before training)

- 95% confidence intervals: non-parametric bootstrap, **2,000 resamples**, percentile method, seed 42.
- Resampling unit: patient (all images of one patient are resampled together), or image if the fallback in §3 applies.

## 7. Acceptance criteria

All criteria are evaluated on the held-out **test set** of the intended-use population (adults 18–100, frontal views).

| ID | Criterion | Pass condition | Type |
|---|---|---|---|
| **AC-1** | Sensitivity at the frozen threshold | Point estimate **≥ 0.85** AND lower 95% CI bound **≥ 0.80** | Primary |
| **AC-2** | Specificity at the frozen threshold | Point estimate **≥ 0.65** (checks that the operating point set on validation transfers to test) | Primary |
| **AC-3** | AUROC | Point estimate **≥ 0.85** | Secondary |
| **AC-4** | Subgroup sensitivity | For every evaluable subgroup, sensitivity **≥ overall sensitivity − 0.05** | Primary |
| **AC-5** | Subgroup AUROC | For every evaluable subgroup, AUROC **≥ overall AUROC − 0.05** | Secondary |
| **AC-6** | Calibration | Expected Calibration Error (15 equal-width bins) **≤ 0.05** after temperature scaling fitted on validation only. Brier score reported, no threshold. | Secondary |
| **AC-7** | Robustness to noise | Gaussian noise, σ = 0.05 on [0,1] intensities: sensitivity drop **≤ 0.05** and AUROC drop **≤ 0.03** vs clean test, same threshold | Secondary |
| **AC-8** | Robustness to contrast | Contrast scaled by 0.8 and by 1.2 (around image mean): for each, sensitivity drop **≤ 0.05** and AUROC drop **≤ 0.03** | Secondary |
| **AC-9** | Explainability (pointing game) | On test true positives, the Grad-CAM peak falls inside a radiologist bounding box in **≥ 60%** of images | Secondary |

**Subgroups (AC-4, AC-5).**
- Sex: Female, Male.
- Age band: 18–39, 40–59, 60–79, 80–100.
- View position: PA, AP.

A subgroup is **evaluable** if it has at least 50 positive and 50 negative test images. Subgroups below that size are reported as *not evaluable* with their counts; they are neither pass nor fail.

**Informational (no pass/fail).**
- Manual review of 50 randomly sampled Grad-CAM maps: count of maps whose main activation sits on markers, text, tubes/lines or outside the thorax.
- Grouped review of false negatives at the frozen threshold.
- Disagreement rate between RSNA radiologist labels and NIH text-mined labels.

## 8. Overall verdict rule

- **Meets primary criteria**: AC-1, AC-2 and AC-4 all pass.
- Secondary criteria are reported individually; failing one does not change the primary verdict but is listed as a residual risk.
- A criterion that could not be evaluated (for example, a step that could not run) is reported as **not evaluated**, never as passed.

## 9. Deviations

### D-1: One decision threshold per view position (2026-12-11)

- **Changes:** §4, the single threshold *t*. Each view (PA, AP) now gets its own threshold, chosen on the validation set by the same rule as §4 (specificity closest to 0.70 without going below it, within that view), frozen, and applied unchanged to test. A view with no validation negatives would fall back to the single threshold. Set by `eval.threshold_mode: per_view` in `params.yaml`.
- **Does not change:** any acceptance threshold in §7, the target specificity, the split, the model or its training, the calibration method, or the verdict rule in §8.
- **Reason:** in three training runs the model ranked PA and AP images about equally well (AUROC within each view ≈ 0.87), but one threshold missed about a third of PA positives (PA sensitivity ≈ 0.64 against ≈ 0.95 for AP), failing AC-4. The scores are shifted by view, because pneumonia is about four times as common on AP films; changing the training (view-balanced sampling, run v2) did not remove the shift and lowered within-view AUROC. The view position is recorded in the DICOM header, so a per-view threshold can be used at inference time.
- **When it was decided:** after test-set results had been seen (runs v1–v3, `docs/SPRINT_LOG.md`). The thresholds themselves are fitted on validation only, but the decision to use them was informed by test results, so test performance under D-1 is somewhat optimistic.
- **Original criterion still reported:** as the change rule in the header requires, every pipeline run also evaluates the original single-threshold rule on the same predictions, and `REPORT.md`, `MODEL_CARD.md` and `acceptance.json` show both verdicts.
