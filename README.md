> **Research use only. Not a medical device. Not for clinical decision-making.**

# Chest X-ray Pneumonia Detection — Scientific Evaluation Pipeline

A reproducible pipeline that trains a chest X-ray classifier on the RSNA Pneumonia Detection Challenge data and evaluates it against acceptance criteria that were fixed before any training: bootstrap confidence intervals, subgroup analysis, calibration, robustness and Grad-CAM checks, ending in a short scientific evaluation report.

## Status

| Sprint | Content | State |
|---|---|---|
| 1 | Intended use and acceptance criteria | Done, locked 2026-12-08 |
| 2 | Data and cohorts | Code done; awaiting first run on real data |
| 3 | Data risk assessment | Code done; awaiting first run on real data |
| 4 | Annotation quality | Code done; awaiting first run on real data |
| 5 | Training and tuning | Not started |
| 6 | Bench tests | Not started |
| 7 | Failure modes and report | Not started |
| 8 | Tests and CI | Not started |

The acceptance criteria are in [`docs/ACCEPTANCE_CRITERIA.md`](docs/ACCEPTANCE_CRITERIA.md). They were committed before any training code. Sprint notes are in [`docs/SPRINT_LOG.md`](docs/SPRINT_LOG.md). Data risks and their handling are in [`docs/DATA_RISK_ASSESSMENT.md`](docs/DATA_RISK_ASSESSMENT.md); the label-agreement method is in [`docs/ANNOTATION_QUALITY.md`](docs/ANNOTATION_QUALITY.md).

## 1. Setup

Tested target: Windows 11 or Linux, Python 3.11, NVIDIA GPU with 8 GB for training (later sprints). The data stages run on CPU.

```powershell
git clone <your-repo-url> chest-xray-eval
cd chest-xray-eval
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                             # runs on synthetic fixtures, no real data needed
```

## 2. Get the data

1. Create a Kaggle account, open the [competition rules page](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules) and accept the rules.
2. Kaggle → Settings → API → *Create New Token*. Put `kaggle.json` in `C:\Users\<you>\.kaggle\` (Linux: `~/.kaggle/`). Never commit it.
3. Download (about 4 GB, plus the RSNA→NIH mapping file and NIH's `Data_Entry_2017.csv`):

```powershell
python scripts/download_data.py
python scripts/inspect_mapping.py data/raw/nih/pneumonia-challenge-dataset-mappings_2018.json
```

The second command prints the mapping file's structure. Keep its output for the Sprint 2 review.

Data sources:
- RSNA Pneumonia Detection Challenge (Kaggle competition `rsna-pneumonia-detection-challenge`).
- RSNA→NIH mapping: `pneumonia-challenge-dataset-mappings_2018.json`, published by RSNA on its 2018 challenge page.
- NIH ChestX-ray14 `Data_Entry_2017.csv` (Kaggle dataset `nih-chest-xrays/data`).

## 3. Run the pipeline

```powershell
dvc repro
```

DVC runs only the stages whose inputs changed. Current stages:

| Stage | Output | What it does |
|---|---|---|
| `extract_metadata` | `data/interim/metadata.parquet`, `reports/data/metadata_summary.json` | One row per image: label, RSNA class, boxes, sex, age, view, size |
| `build_nih_map` | `data/interim/nih_map.parquet`, `reports/data/nih_mapping_check.json` | Validates the RSNA→NIH mapping and cross-checks patient IDs against NIH's own file |
| `image_stats` | `data/interim/image_stats.parquet` | Decodes every DICOM (parallel; `image_stats.workers` in `params.yaml`): pixel hash, size, bit depth, intensity stats |
| `make_splits` | `data/processed/splits.parquet`, `reports/data/split_summary.json`, `reports/data/test_subgroup_counts.csv` | 70/15/15 split by real NIH patient (duplicate images joined into one group), leakage assertions, cohort flags |
| `annotation_quality` | `reports/annotation/`, `reports/figures/annotation/`, `data/interim/annotation_agreement.parquet` | RSNA radiologist labels vs NIH text-mined labels: disagreement rate and Cohen's kappa with patient-bootstrap CIs, crosstab, subgroup breakdowns |
| `assess_data_risk` | `reports/data/risk_assessment.json`, `reports/data/DATA_RISK_FINDINGS.md`, `reports/data/tables/`, `reports/figures/data/` | Class balance, missing values, age outliers, duplicates, view-position confounding, metadata-only baseline, image properties |

If the mapping is missing or invalid, `build_nih_map` stops with an error. The pre-declared fallback (split by RSNA image ID) runs only if you set `split.allow_fallback: true` in `params.yaml`, and the summary then records `"fallback_used": true`.

## 4. What is and is not in git

- In git: code, `params.yaml`, `dvc.yaml`, `dvc.lock`, and the small JSON/CSV reports (aggregate counts only).
- Not in git: DICOMs, Parquet files, model weights, `kaggle.json`. DVC records their hashes in `dvc.lock`, and `dvc repro` rebuilds them from the raw download.
- `tests/fixtures/make_synthetic.py` generates random-noise DICOMs with invented IDs for tests. They contain no patient data.
