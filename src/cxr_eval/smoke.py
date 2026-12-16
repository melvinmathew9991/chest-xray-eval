"""Settings for a fast CPU end-to-end run on synthetic data (tests, CI, scripts/smoke_test.py).

Results of a smoke run are meaningless as model performance; they only prove the pipeline runs.
"""

from __future__ import annotations

import copy


def smoke_params(params: dict) -> dict:
    p = copy.deepcopy(params)
    p["run_label"] = "SMOKE TEST ON SYNTHETIC RANDOM-NOISE IMAGES: these numbers are NOT model results"
    p["image_stats"]["workers"] = 1
    p["preprocess"].update(cache_size=40, workers=1)
    p["train"].update(pretrained=False, image_size=32, epochs=2, batch_size=16, num_workers=0,
                      early_stopping_patience=2, amp=False)
    p["train"]["mlflow"]["enabled"] = False
    p["annotation"]["n_boot"] = 100
    p["eval"].update(n_boot=100, batch_size=32, gradcam_review_sample=4)
    p["failure"]["review_sheet_size"] = 5
    p["report"]["prior_test_runs"] = []  # a synthetic run has no earlier test scorings
    return p
