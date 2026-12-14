# Annotation Quality: RSNA radiologist labels vs NIH text-mined labels

> Research use only. Not a medical device. Not for clinical decision-making.

**Status:** run on the real data on 2026-12-11. All 26,684 labelled images had an NIH match (none missing). Results: [`reports/annotation/ANNOTATION_FINDINGS.md`](../reports/annotation/ANNOTATION_FINDINGS.md). Sprint 7 used the per-image flag: among the v3 model's missed positives, images that NIH did *not* label pneumonia-like are over-represented (`reports/failure/failure_modes.json`).

## Question

The RSNA images are a subset of NIH ChestX-ray14. NIH labelled every image automatically by text-mining the radiology report. RSNA had radiologists re-read the images. **How often do the two labels disagree for the same image?** The answer shows how noisy cheap, report-derived labels are compared with expert image reads. It also gives Sprint 7 a per-image flag to check whether model errors cluster on contested images.

## Definitions (fixed before the comparison was run)

| Item | Definition |
|---|---|
| Image link | RSNA's published mapping file (`pneumonia-challenge-dataset-mappings_2018.json`). If it is missing or invalid, this analysis is reported as **not evaluated**. The mapping is never guessed. |
| NIH label source | `Data_Entry_2017.csv`, column `Finding Labels` (pipe-separated). |
| NIH positive (primary) | Finding Labels contains any of **Pneumonia, Consolidation, Infiltration**. These are the three labels RSNA used to select its pneumonia-candidate exams. Set in `params.yaml → annotation.nih_positive_findings`. |
| NIH positive (secondary) | Finding Labels contains **Pneumonia** only. |
| NIH category | `No Finding`, `Pneumonia-like` (primary definition), or `Other findings`. |
| RSNA reference | `label` = 1 for `Lung Opacity`, 0 otherwise (as in ACCEPTANCE_CRITERIA §2). |
| Images compared | All labelled RSNA training images with an NIH match, across all splits. No model output is involved, so using the test split does not leak anything. |

## Metrics

- **Disagreement rate**: share of images where the two binary labels differ.
- **Cohen's kappa**: agreement corrected for chance (0 = chance level, 1 = perfect).
- **NIH positive among RSNA positives** and **NIH negative among RSNA negatives**: agreement within each RSNA class, treating RSNA as the reference.
- 95% CIs: patient-level percentile bootstrap, 2,000 resamples, seed 42 (shared code with Sprint 6: `cxr_eval/stats/bootstrap.py`).
- Breakdowns (point estimates): by split, view, sex, age band and RSNA class.

## How to read the result

- **The disagreement rate is not a population estimate.** RSNA did not sample NIH at random: it chose its exams using the NIH labels (pneumonia-like, "No Finding", and other findings). The rate describes this enriched subset only.
- **Neither label is ground truth.** RSNA reads are image-only expert opinions; NIH labels come from reports that had clinical context but went through imperfect NLP. Disagreement is evidence of label noise, not of which side is wrong.
- **Expected pattern.** Many RSNA negatives come from NIH's pneumonia-like pool, because they were chosen as candidates and then not confirmed. So disagreement should be higher among RSNA negatives than among RSNA positives.

## Outputs

| File | Content |
|---|---|
| `reports/annotation/annotation_quality.json` | All metrics with CIs, coverage, crosstab |
| `reports/annotation/ANNOTATION_FINDINGS.md` | Generated summary |
| `reports/annotation/tables/` | Crosstab and disagreement by subgroup |
| `reports/figures/annotation/agreement_matrix.png` | RSNA class × NIH category, row percentages with counts |
| `data/interim/annotation_agreement.parquet` (DVC, not git) | Per-image NIH category and disagreement flag, used in Sprint 7 |

## Not done (and why)

RSNA also published its *initial* annotations, made before adjudication. Comparing initial and adjudicated labels would measure inter-reader change. That file uses a separate export format whose structure has not been checked, so it is left as future work rather than parsed on assumptions.

## Deviations

_None recorded._
