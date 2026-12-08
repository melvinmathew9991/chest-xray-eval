# Sprint log

## Sprint 1: Intended use and acceptance criteria (2026-12-08)

- Wrote `docs/ACCEPTANCE_CRITERIA.md` v1.0 before any data or training code.
- Operating point: specificity 0.70, threshold set on validation and frozen.
- Primary criteria: AC-1 sensitivity, AC-2 specificity transfer, AC-4 subgroup sensitivity.
- Status: signed off and locked by the owner on 2026-12-08.

## Sprint 2: Data and cohorts (2026-12-08)

**Built**
- `scripts/download_data.py`: Kaggle RSNA competition files, RSNA's RSNA→NIH mapping JSON, NIH `Data_Entry_2017.csv`.
- `scripts/inspect_mapping.py`: prints the mapping file's structure for manual checking.
- `cxr_eval.data.rsna`: labels (one row per image, boxes kept for the Grad-CAM pointing game) and DICOM headers (sex, age, view, size). Checks that Target and the detailed class agree.
- `cxr_eval.data.nih_mapping`: loads the mapping, detects the RSNA-ID and NIH-image fields by strict format, and stops if the match is ambiguous, if one RSNA ID maps to two NIH images, or if patient IDs disagree with `Data_Entry_2017.csv`.
- `cxr_eval.data.split`: 70/15/15 split by patient, stratified by label (StratifiedGroupKFold, 20 folds, seed 42), plus `assert_no_patient_leakage`.
- `cxr_eval.data.cohorts`: intended-use flags (age 18–100, PA/AP) and subgroup definitions, shared by all later evaluation code.
- DVC pipeline with three stages and params tracking.
- 14 pytest tests on synthetic fixtures. `dvc repro` was run end to end on synthetic data in a scratch copy.

**Decisions**
- All labelled images are split, including out-of-scope ones (children, invalid ages). Cohort flags decide what is evaluated, so the split does not change when cohort rules are refined in Sprint 3.
- Raw data is a DVC dependency (hash recorded in `dvc.lock`), not a cached output, to avoid a second 4 GB copy on disk. Interim and processed outputs are cached.

**Results on real data**
- None yet. Waiting for the first run on the owner's laptop.

**Owner decisions (2026-12-08)**
- Experiment tracking: MLflow on the owner's laptop. Azure ML is not used; an Azure ML config will be kept ready but not run.

**Open**
- The mapping file's exact field names have not been seen yet. They will be confirmed from `inspect_mapping.py` output on the real file.

## Sprint 3: Data risk assessment (2026-12-08)

**Built**
- `image_stats` stage: decodes every DICOM in parallel; records an MD5 of the pixels, size, bit depth, photometric interpretation, transfer syntax and intensity statistics.
- `cxr_eval.data.risk`: class balance and `pos_weight`, missing values, age outliers, exact duplicates, images per patient, view confounding (chi-square, Cramér's V, AP/PA prevalence ratio), metadata-only baseline AUROC on validation, image properties, box statistics.
- `assess_data_risk` stage: writes `risk_assessment.json`, a generated `DATA_RISK_FINDINGS.md`, CSV tables and three figures.
- `docs/DATA_RISK_ASSESSMENT.md`: ten risks, how each is measured, the pre-declared handling and the residual risk.
- 5 new tests (19 in total). Full `dvc repro` run on synthetic data in a scratch copy.

**Deviations**
- **Change to Sprint 2's split:** `make_splits` now also depends on `image_stats` and joins patients that share an identical image into one split group, so an exact duplicate can never be in train and test at once. A second leakage assertion still checks the original patient key.
- Added the metadata-only baseline (view, sex, age band → label). It was not in the original plan. It turns the view-confounding risk into a number the image model must beat. It uses train and validation only.

**Results on real data**
- None yet. Waiting for the owner's run.

## Sprint 4: Annotation quality (2026-12-08)

**Built**
- `cxr_eval.stats.bootstrap`: patient-level percentile bootstrap that works through sample weights. Sprint 6 reuses it for AUROC, sensitivity and specificity CIs.
- `cxr_eval.data.annotation`: NIH label parsing (pneumonia-like, strict, category), disagreement rate, Cohen's kappa, agreement within each RSNA class.
- `annotation_quality` stage: metrics with 95% CIs for the primary (Pneumonia/Consolidation/Infiltration) and secondary (Pneumonia only) definitions, crosstab, subgroup tables, agreement-matrix figure, per-image flags for Sprint 7.
- `docs/ANNOTATION_QUALITY.md`: definitions fixed before running, how to read the result, what was left out.
- 7 new tests (26 in total), including a check that Cohen's kappa matches scikit-learn and that the cluster bootstrap gives wider intervals when images within a patient are correlated.

**Deviations**
- None from the plan. RSNA's initial-vs-adjudicated comparison is left as future work because its file format has not been checked.

**Results on real data**
- None yet. Waiting for the owner's run.
