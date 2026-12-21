# Saved runs

Aggregate outputs of every real-data run, kept for comparison. All four use the same test split (3,816 images, 1,632 patients). These are snapshots: do not edit them. The full history is in [`docs/SPRINT_LOG.md`](../../docs/SPRINT_LOG.md).

| Folder | What changed | Selected model | AUROC | Sensitivity | Specificity | Criteria not met |
|---|---|---|---|---|---|---|
| `v1-baseline` | Pre-registered run: frozen and scored before any test result was seen | ResNet-50 | 0.897 | 0.884 | 0.744 | AC-4, AC-6, AC-7 |
| `v2` | Unweighted loss, view-balanced sampling, noise augmentation, lower learning rate | DenseNet-121 | 0.867 | 0.846 | 0.745 | AC-1, AC-4, AC-5, AC-9 |
| `v3` | As v2, without view-balanced sampling and with v1's learning rate | ResNet-50 | 0.900 | 0.880 | 0.724 | AC-4 |
| `v3-d1` | Same model as v3, one threshold per view (deviation D-1) | ResNet-50 | 0.900 | 0.822 | 0.719 | AC-1 |

- Only v1 gives an unbiased estimate: the later changes were chosen after seeing earlier test results.
- Each folder holds `evaluation.json`, `acceptance.json`, `gradcam.json`, `operating_point.json`, `REPORT.md`, and the `params.yaml` and `dvc.lock` of that run. v1 to v3 also hold the training histories; `v3-d1` reuses v3's training and adds `MODEL_CARD.md`.
- The report stage reads `evaluation.json` and `acceptance.json` of v1 and v2 (`report.prior_test_runs` in `params.yaml`), and `overall_full_precision.json` beside them: the same headline metrics recomputed at full precision by `scripts/recompute_prior_runs.py`, because the snapshots store 4 decimals and rounding those again can change the third decimal. The script checks its inputs against each run's `dvc.lock` and every value against the snapshot; the snapshot files are unchanged.
- Snapshot values are rounded to 4 decimals, so a figure read from them directly can differ from the correctly rounded one by 0.001 (for example `v3-d1` specificity 0.7195 is exactly 0.71946, so 0.719).
- The current outputs in `reports/` are v3 with D-1, plus fields added later (PPV/NPV, paired confidence intervals). The snapshot documents keep their original wording, including errors fixed since.
