# Model Card: Chest X-ray Pneumonia Triage (research prototype)

> **Research use only. Not a medical device. Not for clinical decision-making.**

## Model details

- Architecture: resnet50 (ImageNet-pretrained, single-logit head), input {p['train']['image_size']} px grayscale replicated to 3 channels.
- Output: probability after temperature scaling (T = 1.453); flag when per-view thresholds (deviation D-1): AP ≥ 0.4036, PA ≥ 0.0504; original single threshold 0.1787 (frozen on validation at specificity 0.7).
- Version: see git history; trained by `dvc repro` with `params.yaml`.

## Intended use

- Research on triage-style prioritisation of adult frontal chest X-rays for possible pneumonia.
- **Out of scope:** clinical use, diagnosis, children, lateral views, other modalities, localisation.

## Training and evaluation data

- RSNA Pneumonia Detection Challenge (2018) training images (subset of NIH ChestX-ray14), labels from radiologist reads (`Lung Opacity` = positive).
- Patient-level 70/15/15 split (nih_patient_id); evaluation on the held-out test split, adults 18–100, PA/AP.

## Performance (held-out test, intended-use cohort)

- AUROC 0.900 (0.883–0.916)
- Sensitivity 0.822 (0.780–0.860), specificity 0.720 (0.698–0.742) at the frozen threshold
- ECE (temperature-scaled) 0.022 (0.019–0.035)
- Acceptance verdict: does not meet primary criteria; AC-1 not met (with deviation D-1; under the original single-threshold rule: does not meet primary criteria; AC-4 not met)
- Weakest subgroup by sensitivity: age_band=60-79 (0.793 (0.723–0.850))
- Test-split reuse: the same test split was scored for 2 earlier run(s), which informed this model, so the figures above are somewhat optimistic. Pre-registered run (v1-baseline, scored first): AUROC 0.897 (0.879–0.913), sensitivity 0.884, specificity 0.744; does not meet primary criteria; AC-4, AC-6, AC-7 not met.

## Caveats and ethical considerations

- Not validated outside one institution; performance may differ by scanner, population and prevalence.
- May use view position (AP/PA) as a shortcut; results are reported within each view.
- Labels are radiologist image reads, not confirmed diagnoses; NIH and RSNA labels disagree on a measurable share of images (see report §6).
- Do not use to rule out pneumonia or to delay care.
- Full details: `reports/REPORT.md`.
