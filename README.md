> **Research use only. Not a medical device. Not for clinical decision-making.**

# Chest X-ray Pneumonia Detection — Scientific Evaluation Pipeline

A reproducible pipeline that trains a chest X-ray classifier on the RSNA Pneumonia Detection Challenge data and evaluates it against acceptance criteria that were fixed before any training: bootstrap confidence intervals, subgroup analysis, calibration, robustness and Grad-CAM checks, ending in a short scientific evaluation report.

## Status

| Sprint | Content | State |
|---|---|---|
| 1 | Intended use and acceptance criteria | In review |
| 2 | Data and cohorts | Not started |
| 3 | Data risk assessment | Not started |
| 4 | Annotation quality | Not started |
| 5 | Training and tuning | Not started |
| 6 | Bench tests | Not started |
| 7 | Failure modes and report | Not started |
| 8 | Tests and CI | Not started |

The acceptance criteria are in [`docs/ACCEPTANCE_CRITERIA.md`](docs/ACCEPTANCE_CRITERIA.md). They were committed before any training code.

Setup, data download and run instructions will be added as each stage is built.
