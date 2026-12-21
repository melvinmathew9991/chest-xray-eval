# Sprint log

> **Current status (2026-12-21):** `v1.0.1` released; sprint 21 (rounding fix, version 1.0.2) built. Four real-data runs recorded below (v1, v2, v3, v3 + D-1). Current outputs: v3 with per-view thresholds. Verdict: does not meet primary criteria (AC-1 with D-1; AC-4 under the original rule). Entries are kept as written at the time, so the older "no results yet" lines are history.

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
- **Resolved 2026-12-11:** the real file is a list of 30,000 records. Detection found exactly one RSNA-ID field (`subset_img_id`) and one NIH-image field (`img_id`). All 30,000 mapped images are in `Data_Entry_2017.csv` with no patient-ID mismatch, and all 26,684 labelled RSNA training images are mapped, so no fallback is needed. They come from 11,452 patients; 4,355 patients (38%) have more than one image, covering 19,587 images (73%), which confirms that splitting by RSNA ID would have leaked patients.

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

## Sprint 5: Training and tuning (2026-12-08)

**Built**
- `preprocess` stage: decodes every DICOM once into a 256 px uint8 memory-mapped cache, so training never re-decodes 1024 px JPEG DICOMs.
- `CXRDataset`: augmentation limited to crop/scale, ±7° rotation, small shift and brightness/contrast jitter. No horizontal flip, because it would move the heart to the wrong side. Perturbations for the robustness tests are applied on [0, 1] intensities before normalisation, with seeded noise.
- DenseNet-121 (primary) and ResNet-50 (comparison), ImageNet-pretrained, one-logit head.
- Training loop: fixed seeds and deterministic algorithms, mixed precision on CUDA, BCE with `pos_weight`, AdamW, cosine schedule, early stopping on validation AUROC for the intended-use cohort, MLflow logging, and a history JSON per model.
- `select_and_freeze` stage: model chosen by validation AUROC; temperature fitted on validation; threshold frozen at specificity 0.70 on validation (smallest threshold with specificity ≥ 0.70).

**Owner decision applied:** MLflow locally; Azure ML job definition kept in `configs/azureml/` but not used.

## Sprint 6: Bench tests (2026-12-08)

**Built**
- `predict_test`: scores the test split once per model (clean, noise σ = 0.05, contrast × 0.8 and × 1.2), and only after the operating point file exists.
- `evaluate`: AUROC, sensitivity and specificity with 2,000-resample patient bootstrap CIs; subgroups by sex, age band and view, with evaluability rules and AC-4/AC-5 gaps; ECE (raw and temperature-scaled), Brier score and reliability table; robustness drops; false-positive rate by negative class; metadata-only baseline on test; secondary model AUROC. Figures: ROC with the operating point, reliability diagram, subgroup sensitivity with CIs.
- `gradcam_check`: Grad-CAM on test true positives; pointing game against radiologist boxes, with the random-point chance rate shown alongside; share of attention in the outer image border (where markers and text sit); a random review sample written to `reports/private/`.

**Deviations**
- Added the random-point chance rate and the border-attention share. Neither was in the plan; both make the Grad-CAM numbers interpretable.

## Sprint 7: Failure modes and report (2026-12-08)

**Built**
- `failure_modes`: pre-declared candidate-cause tags (small opacity, single box, NIH label disagreement, PA view, age 80+, low contrast), compared between false negatives and true positives; a private review sheet of the most confident misses.
- `report`: verdicts for AC-1…AC-9 (a missing input is always "not evaluated", never "pass"); `REPORT.md` (about 2 pages) and `MODEL_CARD.md` rendered only from stage outputs.
- `scripts/verify_report.py`: re-renders and compares, and checks that `params.yaml` thresholds equal the locked criteria document. A deliberate edit to one number was caught.

## Sprint 8: Tests and CI (2026-12-08)

**Built**
- 51 tests covering: split leakage and duplicate grouping, preprocessing (scaling, MONOCHROME1 inversion), dataset determinism and augmentation, perturbations, forward pass for both models, Grad-CAM shapes and geometry, threshold rule (including ties), temperature recovery, ECE, weighted AUROC, cluster bootstrap, acceptance verdict logic, criteria lock, and an end-to-end synthetic run whose report must verify.
- `scripts/smoke_test.py`: the whole pipeline on synthetic data in about 30 s on CPU.
- `.github/workflows/ci.yml`: CPU PyTorch, lint, tests and smoke run on every push and pull request; uploads the smoke report.

**Checks run here**
- `ruff` clean; 51 tests pass; smoke run verifies; full `dvc repro` of all 15 stages on synthetic data in a clean copy, followed by `verify_report.py` (all OK) and `dvc status` (up to date).

**Results on real data**
- None in this repository yet. They are produced by running §2–3 of the README on the owner's laptop.

## Maintenance (2026-12-09)

**Fixed**
- The report printed `nan` for the Grad-CAM border-attention share when every map was empty (all-zero after ReLU). Empty maps are now counted (`empty_cams` in `gradcam.json`) and left out of the border average, which is `null` when no map has activation; the report says "not available" and states how many maps were empty. The report's number formatter never prints NaN. AC-9 is unchanged: an empty map still counts as a pointing-game miss, as the locked definition covers all true positives with boxes. 2 new tests (53 in total).

**Changed**
- `requirements.txt` pins exact versions (verified together: ruff clean, 53 tests pass, smoke run verifies). README and CI install `torch==2.6.0` / `torchvision==0.21.0` to match.

## First real run, v1 (2026-12-11)

**Fixed before the run**
- Training augmentation was frozen at epoch 0: persistent DataLoader workers keep the dataset copy they started with, so `set_epoch()` never reached them. The training loader no longer uses persistent workers; regression test added.
- `dvc repro` failed at the first stage on this laptop ("outside of git repository"): DVC resolves the `data\` junction before writing `.gitignore` entries. Fixed with `core.no_scm = true` in the git-ignored `.dvc/config.local`; the root `.gitignore` already covers every DVC output. `dvc.lock` must now be staged by hand.
- `image_stats.workers` and `preprocess.workers` lowered from 8 to 4 after the run was stopped for low memory.

**Results (test, intended-use cohort, 3,816 images, 1,632 patients)**
- Selected ResNet-50 (validation AUROC 0.884 vs DenseNet-121 0.880). Both models peaked at epoch 2–3, then overfitted.
- Pass: AC-1 sensitivity 0.884 (CI 0.848–0.911), AC-2 specificity 0.744, AC-3 AUROC 0.897, AC-5, AC-8, AC-9 (pointing game 0.615, chance 0.138).
- Fail: **AC-4** (view=PA sensitivity 0.634 vs AP 0.962; AUROC within each view ≈ 0.87; view alone gives AUROC 0.709), **AC-6** (ECE 0.115 after temperature scaling: the pos_weight logit shift, as predicted), **AC-7** (noise σ = 0.05: AUROC drop 0.115).
- Verdict: does not meet primary criteria (AC-4). Snapshot kept in `reports/runs/v1-baseline/`.

## v2 training (2026-12-11)

**Changed** (training only; acceptance criteria, splits and evaluation unchanged)
- `train.pos_weight: false`, i.e. unweighted BCE (AC-6 Option A).
- `train.view_balanced_sampling: true`: each training image is drawn with weight P(label) / P(label | view), so both views have the overall positive rate in the training stream (AC-4).
- `train.noise_aug_max_sigma: 0.05`, `noise_aug_prob: 0.5`: Gaussian-noise augmentation (AC-7).
- `train.lr`: 1e-4 → 3e-5 (v1 overfitted after epoch 2–3).

**Caveats, stated up front**
- AC-7 now tests a perturbation of the same type and size the model was trained with. A pass shows robustness to that noise, not general robustness; the report should be read that way.
- These changes were chosen after seeing v1 test results. The test set has therefore informed model development, and v2 test numbers are slightly optimistic for that reason. A fresh external test set (for example, a different hospital) would be needed for an unbiased final estimate.

**v2 results (test, same cohort): worse than v1 overall.** Snapshot in `reports/runs/v2/`.
- Selected DenseNet-121 (validation AUROC 0.845 vs ResNet-50 0.833; v1 best was 0.884). The drop was already visible on validation.
- Now pass: AC-6 (ECE 0.024), AC-7 (noise AUROC drop 0.021; see caveat above). Still pass: AC-2, AC-3 (0.867), AC-8.
- Now fail: AC-1 (sensitivity 0.846, CI 0.803–0.879), AC-5 (PA AUROC gap −0.059), AC-9 (pointing game 0.419; Grad-CAM mass in the border band doubled, 0.17 → 0.35). Still fail: AC-4 (PA sensitivity 0.649 vs AP 0.907).
- Within-view AUROC fell (PA 0.871 → 0.808, AP 0.863 → 0.847), so the model lost real discriminative ability, not only the view shortcut. View-balanced sampling barely narrowed the PA/AP sensitivity gap.
- Four changes went in together, so their effects cannot be separated. Most likely cause of the drop: view-balanced sampling down-weights AP positives (weight ≈ 0.58), which are two-thirds of the positives, and the lower learning rate. Next iterations should change one thing at a time and be compared on validation, not test.

## v3 training (2026-12-11)

**Changed from v1:** only `pos_weight: false` and Gaussian-noise augmentation (σ ≤ 0.05, p = 0.5), the two v2 changes that worked. Learning rate back to 1e-4; view-balanced sampling off (kept as an option in `params.yaml`). Judged first on validation AUROC against v1 (0.884).

**v3 results (test, same cohort): best of the three runs.** Snapshot in `reports/runs/v3/`.
- Selected ResNet-50 (validation AUROC 0.881, v1 0.884; DenseNet-121 0.878).
- Pass: AC-1 sensitivity 0.880 (CI 0.843–0.909), AC-2 specificity 0.724, AC-3 AUROC 0.900, AC-5, AC-6 (ECE 0.022), AC-7, AC-8, AC-9 (pointing game 0.628; border CAM mass 0.18, as in v1).
- Fail: **AC-4 only** (view=PA sensitivity 0.644 vs AP 0.954). Within-view AUROC is equal (PA 0.870, AP 0.871): the model ranks PA cases as well as AP cases, but one threshold sits in the wrong place for PA. Training changes have not moved this in three runs.
- Not caught by AC-7 as written: under noise σ = 0.05 the AUROC holds (0.882) but specificity falls from 0.724 to 0.560, below the AC-2 level, because noise shifts scores upward. The ranking is robust; the operating point is not.
- Verdict: does not meet primary criteria (AC-4).

## Deviation D-1: per-view thresholds (2026-12-11)

**Built:** `eval.threshold_mode` (`global` | `per_view`) and `cxr_eval.eval.operating_point`. Thresholds are frozen per view on validation; every stage applies the same per-row rule; the original single-threshold rule is always evaluated alongside and shown in `REPORT.md`, `MODEL_CARD.md` and `acceptance.json`, as the change rule requires. Recorded as D-1 in `ACCEPTANCE_CRITERIA.md` §9. 58 tests pass (2 new).

**Results (v3 model, same test predictions):** snapshot in `reports/runs/v3-d1/`.
- Thresholds: PA ≥ 0.050, AP ≥ 0.404 (single: 0.179).
- **AC-4 now passes** (PA sensitivity 0.844, AP 0.816; worst gap −0.029). **AC-1 now fails**: sensitivity 0.822 (CI 0.780–0.860). Everything else passes. Verdict under D-1 and under the original rule: does not meet primary criteria (failing AC-1 and AC-4 respectively).
- The trade-off is real, not a threshold artefact. The single threshold reached 0.88 sensitivity by letting AP specificity fall to 0.43; held at 0.70 specificity in each view, the model's within-view ranking gives about 0.80–0.85 sensitivity. On validation, sensitivity ≥ 0.85 in both views needs overall specificity 0.663, against the 0.65 limit: too narrow a margin to pass reliably, and tuning a second deviation after seeing test results would be moving the goalposts.
- Under noise σ = 0.05, D-1 specificity falls to 0.425 (clean 0.720). AC-7 passes as written; the operating point is not robust to noise.
- Averaging DenseNet-121 and ResNet-50 adds only about 0.005 validation AUROC within each view.

**Conclusion:** the v3 model's within-view discrimination (validation AUROC ≈ 0.85 PA, 0.82 AP; test ≈ 0.87) is not enough to meet AC-1 and AC-4 at the locked 0.70 specificity. Meeting both needs a better model, not a different threshold.

## Documentation update (2026-12-11)

- README: real results and verdict, the `core.no_scm` setup step for the data junction, measured timings, memory note, new training and threshold options, 58 tests.
- `ACCEPTANCE_CRITERIA.md`: D-1 in the header and at §4; implementation note at §3 (the pipeline stops instead of falling back). No acceptance threshold changed.
- `DATA_RISK_ASSESSMENT.md`: DR-1 (`pos_weight` dropped) and DR-2 (view-confounding outcome).
- `ANNOTATION_QUALITY.md`: status of the real-data run.
- Report generator: the limitations no longer say "criteria were not changed after results" when D-1 is active; robustness lines show specificity; a large specificity drop under a perturbation is listed as a limitation.
- Notebook: original-rule verdicts, frozen thresholds, and a comparison of the saved runs.

## Final result decision (2026-12-14)

- The owner accepted v3 with D-1 as the final result. A 512 px input run was not done: the test split had already been scored for v1–v3, and a higher resolution is unlikely to close the PA/AP gap on its own. It is listed as future work in the report limitations and the README.

## Sprint 10: Release v1.0.0 (2026-12-15)

**Done**
- The real-runs work is kept as nine reviewable commits (sprint 9): augmentation fix, worker settings, dependency pins, training options, empty Grad-CAM fix, D-1, run records, documentation, aggregate data summaries. Each passes lint and tests on its own.
- Published to GitHub. Each sprint was merged into `main` through its own pull request (#1–#10), in order, with merge commits, so the commit that locks the acceptance criteria stays ahead of all data and training code in `main`'s history.
- README: test count 58 → 59, and the test runtime corrected to the measured value.
- `main` tagged `v1.0.0`, with release notes stating the result, the unmet criteria under each rule, and the limitations.

**Release checks**
- Fresh clone with a clean Python 3.11 environment and the pinned requirements: `ruff` clean, 59 tests pass, smoke run and report verification pass.
- Real outputs: `verify_report.py` passes and `dvc status` is up to date; every result in the README matches `reports/eval/evaluation.json`.
- CI: first GitHub Actions run once `ci.yml` reached `main` (after #8), then on #9 and #10 before merge; all green. The tests take 28 s on the CI runner and about 2 minutes on the Windows laptop.

**Open (optional)**
- Manual Grad-CAM and false-negative review sheets (`reports/private/`), then `dvc repro report --force` (sprint 11).

## Sprint 11: Checkpoint loading hardened (2026-12-16)

**Why**
- GitHub Dependabot raised 9 alerts against the pinned `torch==2.6.0`. None of the affected functions (sequence packing, LSTM, TorchScript, quantisation) is used, except checkpoint loading: `load_checkpoint` called `torch.load(..., weights_only=False)`, which runs any pickled code inside a `.pt` file.
- PyTorch stays at 2.6.0: every published result was produced with it, and upgrading would require retraining and a second scoring of the test split.

**Done**
- `load_checkpoint` now uses `weights_only=True`, so a tampered or foreign checkpoint raises instead of executing. The checkpoints hold only the architecture name, weights, epoch, validation AUROC and image size, all accepted by the weights-only loader.
- New test: a checkpoint in the train-stage layout loads with identical weights, and a checkpoint carrying an arbitrary pickled object is refused (60 tests).
- Both real checkpoints were loaded with the old and the new loader: same keys, identical weights.

**Pipeline record**
- The change touches `src/cxr_eval/model`, a dependency of `train` and `predict_test`. The stages were **not** rerun: the train stage does not call the loader, and the loader returns identical weights. `dvc commit` recorded the new code hash; every output hash in `dvc.lock` is unchanged. No model was retrained and the test split was not scored again.
- After the change: `ruff` clean, 60 tests pass, `verify_report.py` passes, `dvc status` up to date.

**Note on line endings (Windows)**
- The hashes in `dvc.lock` are of the exact bytes on disk when the pipeline ran, which mix LF and CRLF line endings. A checkout with Git's `core.autocrlf=true` rewrites line endings, so `dvc status` then reports stages as changed although the content is identical. The hashes match once each file has its original line endings. Fixed in sprint 12.

## Sprint 12: LF line endings everywhere (2026-12-16)

**Why**
- `dvc.lock` hashes exact bytes. The real runs wrote CRLF on Windows (Python text mode and pandas use the platform line ending), while Git stores LF and rewrites line endings on checkout. A fresh clone, a branch switch or `git reset --hard` therefore made `dvc status` report stages as changed although nothing had.

**Done**
- `.gitattributes`: all text files are stored and checked out with LF on every system, whatever `core.autocrlf` says; images and data files are marked binary.
- All JSON, CSV and Markdown writers in the pipeline write LF (`newline="\n"`, `lineterminator="\n"`). New end-to-end test: no text output under `reports/` contains CRLF (61 tests). It fails on Windows without the fix.
- The working files were converted to LF and the hashes recorded again with `dvc commit`. **No stage was rerun**, nothing was retrained and the test split was not scored again.

**Checks on the re-hash**
- Every file and folder whose hash changed in the first step was checked: converted back to its original line endings, it matches its old hash exactly, so the contents are unchanged. 50 hashes changed; stage commands, parameters and every model, prediction, image-cache, raw-data and figure hash are unchanged.
- In the second step only code hashes changed (the writers); the existing outputs are byte-identical to what the new code writes.
- After both steps: `ruff` clean, 61 tests pass, `verify_report.py` passes, `dvc status` up to date. A fresh clone with `core.autocrlf=true` checks out every text file with LF.
- The `v1.0.0` tag keeps the original `dvc.lock`; the results are the same.

## Sprint 13: Shared helper listed as a pipeline dependency (2026-12-16)

**Why**
- `src/cxr_eval/stages/common.py` (`write_json`, `ensure_parent`) is imported by 11 stages but was not listed in their `dvc.yaml` dependencies, so a change to it did not make those stages out of date.

**Done**
- `dvc.yaml`: `common.py` added to the dependencies of extract_metadata, build_nih_map, image_stats, make_splits, assess_data_risk, annotation_quality, select_and_freeze, evaluate, gradcam_check, failure_modes and report.
- `dvc commit` recorded the new dependency; **no stage was rerun**. In `dvc.lock` only the 11 new entries were added; no existing hash, command or parameter changed.
- New test: every stage whose module imports `cxr_eval.stages.common` lists it as a dependency (62 tests). It fails without the fix.
- Checks: `ruff` clean, 62 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 14: Every imported module listed as a pipeline dependency (2026-12-16)

**Why**
- Sprint 13 covered only `common.py`. Stages also import other project modules that were not in their `dvc.yaml` dependencies: `config.py` (all stages), `data/rsna.py`, `data/nih_mapping.py`, `viz.py`, `eval/metrics.py`, and, in the later stages, helpers from other stage modules and from `model/`, `eval/` and `stats/`. A change to any of them did not make the affected stages out of date.

**Done**
- Rule: a stage depends on every project source file its module imports, directly or through other project modules. `dvc.yaml` now lists them all (54 entries added across 14 stages).
- `dvc commit` recorded the new dependencies; **no stage was rerun**. In `dvc.lock` only new entries were added; no existing hash, command or parameter changed.
- The sprint 13 test is generalised: it follows the imports of every stage module and fails if any imported file is not covered by the stage's dependencies. It fails without the fix.
- Trade-off: a change to a shared module such as `viz.py` or `config.py` now marks more stages as out of date, which is the correct behaviour.
- Checks: `ruff` clean, 62 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 15: Manual reviews reported as not evaluated (2026-12-16)

**Why**
- The owner decided not to fill the Grad-CAM and false-negative review sheets. Both reviews are informational in `docs/ACCEPTANCE_CRITERIA.md` §7 (no pass/fail). The report said "pending owner review" for Grad-CAM and nothing for the false negatives; under the reporting rule, a step that was not done is "not evaluated".

**Done**
- `render.py`: an unfilled review sheet is reported as "not evaluated (review sheet not filled)". The false-negative sheet (`reviewer_cause` column) is now read like the Grad-CAM sheet (`category` column), so filled counts would appear in the report automatically. A sheet without its review column raises an error.
- New tests: the unfilled, filled and missing-column cases for both sheets, and the smoke report states both reviews as not evaluated (65 tests).
- `dvc repro report`: **only the report stage ran.** `REPORT.md` changed in two lines (sections 5 and 7); `MODEL_CARD.md` and `acceptance.json` are byte-identical. No number, verdict or criterion changed; nothing was retrained and the test split was not scored again.
- README: the manual-review section states the status. Checks: `ruff` clean, 65 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 16: Test-split reuse disclosed in the report (2026-12-16)

**Why**
- A project audit found that `REPORT.md` said "The test set was scored once after freezing". That holds for each run, but the same test split was scored for v1, v2 and v3, and the v2/v3 training changes were chosen after seeing v1 test results (see the v2 caveat above). The sprint log said so; the report and model card did not.
- The same audit found two caveats missing from the report: AC-7 tests noise of the type and size used in training augmentation, and validation data were used for early stopping, selection, temperature and thresholds.

**Done**
- `params.yaml`: `report.prior_test_runs` lists the earlier runs that scored the same test split (`v1-baseline`, `v2`); the first is the pre-registered run. The report stage reads their saved `evaluation.json` and `acceptance.json` (now DVC dependencies) and fails if one is missing. The smoke run sets the list to empty.
- `REPORT.md` §3 states the earlier scorings instead of "scored once". §4 has a new subsection with the pre-registered run (v1) results, the unbiased estimate, and a table of every scoring of the test split. §8 adds the test-reuse, validation-optimism and AC-7 caveats. The model-selection line no longer prints a raw Python dict.
- `MODEL_CARD.md`: a test-split-reuse line with the pre-registered result.
- README status: the pre-registered v1 result and the test-reuse note.
- New tests: the disclosure sentence and table, a missing snapshot file fails loudly, and the report stage depends on every listed snapshot file (68 tests).
- `dvc repro report`: **only the report stage ran.** `acceptance.json` is byte-identical; no number, verdict or criterion changed, nothing was retrained and the test split was not scored again. Every v1/v2 figure in the report is read from `reports/runs/`.
- Checks: `ruff` clean, 68 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 17: Every file and setting a stage reads is a pipeline dependency (2026-12-16)

**Why**
- Sprint 14 made every imported source file a dependency, but not the data files and `params.yaml` settings the stages read. A project audit found stages reading files they did not declare (for example `splits.parquet` in four stages), so a change to them would not have marked the stage out of date.

**Done**
- The end-to-end smoke run now records, per stage, every project file read (Python audit events, plus `pandas.read_parquet`) and every `params.yaml` key read. Two new tests compare this with `dvc.yaml`: every file read must be a declared dependency or output, and every key read must be a declared param. They failed before the fix with 8 missing files and 19 missing settings.
- `dvc.yaml` now declares them: `splits.parquet` in predict_test, evaluate, gradcam_check and failure_modes; the image cache and its index in predict_test and gradcam_check; `nih_mapping_check.json` in report; and the settings `seed`, `train.archs`, `train.amp`, `eval.batch_size` (predict_test), `seed` (evaluate), `seed`, `eval.batch_size` (gradcam_check) and ten training and evaluation settings the report prints.
- Explicit exceptions, with reasons in the test: worker counts (`image_stats.workers`, `train.num_workers`) set how many processes run, not what they compute; the private review sheets stay outside the pipeline (rerun the report with `--force`).
- `pipeline.py` runs stages from one named list; a new test checks that its order matches `dvc.yaml`, so the in-process runner and DVC cannot drift apart.
- `dvc commit` recorded the new dependencies; **no stage was rerun**. In `dvc.lock`, 25 entries were added and none changed. Each new data dependency has the same hash as the output its producing stage recorded, so the stages ran with exactly these files.
- Checks: `ruff` clean, 71 tests pass, `verify_report.py` passes, `dvc status` up to date.


## Sprint 18: Report integrity fixes from the data-science audit (2026-12-16)

**Why**
- A data-science audit found one error in the published model card and four gaps in what the report tells a reader. The verdicts were not in question; the report's completeness was.

**Done**
- **Model card error:** the architecture line printed `{p['train']['image_size']}` instead of "224" (missing f-prefix since the model card was first written, so also in `v1.0.0`). `verify_report.py` could not catch it, because it re-renders the same template. New test: no rendered document may contain a brace. Report §2 also printed a raw Python dict for the positive rate by view; now plain text.
- **PPV/NPV:** the evaluate stage now reports PPV and NPV with patient-bootstrap CIs at the test prevalence (0.461 and 0.933). The report and model card add PPV/NPV at illustrative worklist prevalences of 5% and 10% (`report.ppv_prevalences`), by Bayes' rule from the test sensitivity and specificity (PPV 0.134 and 0.246).
- **Statistical resolution of the verdicts:** subgroup gaps and robustness drops now carry paired 95% CIs (subgroup and overall, or clean and perturbed, recomputed on the same resample of patients). The verdicts still use the point estimates, as the locked criteria define. A new limitation lists the checks whose CI includes the limit: AC-4 sex=F and age 60–79, AC-5 age 60–79 and view=PA.
- **View-label dependency of D-1:** the report and model card state that the per-view rule needs a correct PA/AP label for every image at use; the frozen thresholds differ about 8-fold (AP ≥ 0.4036, PA ≥ 0.0504).
- **Further disclosures:** each architecture was trained once (seed-to-seed variation not measured; validation AUROCs differ by 0.0033); training used 961 train-split images outside the intended-use cohort, while selection, calibration, thresholds and results use the intended-use cohort only; the model card names the much higher false-positive rate on "Not Normal" negatives (0.435) than on "Normal" ones (0.069).
- `dvc.yaml`: the report stage declares `cohorts.min_age`, `cohorts.max_age` and `cohorts.views` (caught by the sprint-17 test).
- `dvc repro report`: only evaluate, gradcam_check, failure_modes and report ran. Nothing was retrained and the test predictions were not remade. `acceptance.json`, `gradcam.json` and the failure-mode outputs are byte-identical; `evaluation.json` gained only new fields (108 lines added, none changed); no figure changed.
- Checks: `ruff` clean, 76 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 19: Project hygiene and v1.0.1 (2026-12-19)

**Why**
- The project audit left small items that do not affect results: outdated comments, a silent default, two unused items, setup steps that did not match the project. `v1.0.0` also still carries the model card error fixed in sprint 18, so a patch release is due.

**Done**
- **Version:** 1.0.1, written only in `src/cxr_eval/__init__.py`; `pyproject.toml` reads it from there. Python 3.11 or later is now required (the version used for every run and in CI); `ruff` targets 3.11.
- **No silent default:** a missing `eval.threshold_mode`, or an operating point without `threshold_mode`, now raises an error instead of meaning "global".
- **Temperature bounds:** the limits for `temperature_at_search_bound` are named constants, and a new test fails if they stop matching the search range in `metrics.fit_temperature`.
- **Type hints** on the public functions of `annotation.py`, `bench.py` and `gradcam.py`.
- **Comments in `params.yaml`:** the criteria-lock test file name, the model-selection rule, and a pointer to the fixed augmentation ranges in `model/dataset.py`.
- **Removed:** `configs/azureml/` (never run) and `scripts/inspect_mapping.py` (`build_nih_map` already validates the mapping and writes `nih_mapping_check.json`).
- **CI:** runs once per pull request and once per push to `main`, instead of twice per pull-request commit; a newer push to a pull request cancels the older run.
- **Docs:** real clone URL and virtual-environment steps in the README; new `reports/runs/README.md`; stale `.gitignore` line removed.

**Left as is, on purpose**
- `eval/metrics.py` and `model/` are unchanged (some type hints missing, augmentation ranges in code): they are inputs of the training stage, and editing them would make `dvc.lock` describe code the models were not trained with.

**Checks**
- The eight stages whose code changed were rerun on the real data in a separate copy. Every output was byte-identical to the existing one, so `dvc commit` recorded the new code hashes. Nothing was retrained and the test predictions were not remade.
- `ruff` clean, 78 tests pass, `verify_report.py` passes, `dvc status` up to date.

## Sprint 20: Release v1.0.1 (2026-12-21)

**Done**
- `main` tagged `v1.0.1` on the merge of sprint 19, with a GitHub release. The notes state that the model, frozen thresholds, results and verdict are the same as in `v1.0.0`, and list what changed: the model-card fix, the test-split reuse disclosure, PPV/NPV, paired confidence intervals, the new caveats and the pipeline hardening of sprints 11–19.
- `main` is protected: changes need a pull request with a passing CI check (`lint-test`), only merge commits are allowed, and force pushes and branch deletion are blocked. Squash and rebase merging are turned off for the repository.

**Release checks**
- CI green on `main`; `ruff` clean, 78 tests pass, `verify_report.py` passes, `dvc status` up to date. Every number in the release notes was checked against the committed pipeline outputs.

## Sprint 21: Round once, from full precision (2026-12-21)

**Why**
- An independent re-computation of the headline numbers from the raw test predictions (scikit-learn, no shared code) found that the D-1 test specificity, 2,126 / 2,955 = 0.71946, was printed as 0.720 instead of 0.719. The cause: stages stored values rounded to 4 decimals (0.7195), and the documents rounded them again to 3. A stored value ending in 5 can print wrong in either direction (0.7705 is held in binary as 0.77049…, so it prints 0.770).
- A full search then found the same risk in 30 stored values of `evaluation.json`, 3 of `gradcam.json`, 2 of `failure_modes.json`, the train prevalence in `split_summary.json`, and the archived v1 and v2 snapshots in `reports/runs/`.

**Done**
- `eval/bench.py`, `stages/gradcam_check.py` and `stages/failure_modes.py` store full precision; documents round once, when they print.
- The report computes split prevalence from the stored counts, so `make_splits` (upstream of training) is unchanged.
- New `scripts/recompute_prior_runs.py` recomputes the v1 and v2 headline metrics at full precision with the pipeline's own `bench.headline` and each run's own settings. It checks the split file and the run's cached test predictions against the MD5s in that run's saved `dvc.lock`, and refuses to write unless every recomputed value rounds to the stored 4-decimal value. Output: `reports/runs/<run>/overall_full_precision.json`, beside the snapshot. The snapshot files are unchanged. The report uses the new file and cross-checks it against the snapshot again; both files are `report` dependencies.
- Version 1.0.2. Four new tests (82 in total).

**What changed in the documents** (last decimal only; no verdict changed, both confusion matrices identical)
- D-1 test specificity 0.720 → 0.719 (report, model card, README).
- Pre-registered v1 specificity CI 0.720–0.770 → 0.719–0.771.
- AC-7 AUROC drop under noise +0.018 → +0.019; contrast × 1.2 sensitivity drop +0.004 → +0.003.
- Grad-CAM border-attention share 0.171 → 0.170; train prevalence 0.221 → 0.220.
- Three CI bounds: −0.035 → −0.036, −0.045 → −0.046, 0.892 → 0.893.
- Earlier entries in this log keep the values as printed at the time (for example 0.720 in the sprint 9 entry).

**Checks**
- Only `evaluate`, `gradcam_check`, `failure_modes` and `report` were rerun on the real data; nothing was retrained and the test predictions were not remade (`dvc status` showed no other stage as changed).
- `ruff` clean, 82 tests pass, smoke run passes, `verify_report.py` passes, `dvc status` up to date. The independent re-computation (33 checks) agrees with the new outputs.
