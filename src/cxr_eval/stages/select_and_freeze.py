"""Stage: choose the model by validation AUROC, then freeze temperature and operating threshold on validation.

Writes reports/frozen/operating_point.json. After this file exists nothing is tuned again;
the test set is scored exactly once with these values (ACCEPTANCE_CRITERIA.md sections 4-5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.eval import metrics as m
from cxr_eval.eval.operating_point import freeze_thresholds, row_thresholds
from cxr_eval.stages.common import write_json
from cxr_eval.stages.train_model import paths_for

# Just inside the search range of metrics.fit_temperature (0.05 to 20): a fitted value beyond these sits on a bound,
# so the fit did not find a real minimum. A test checks that they still match that range.
TEMPERATURE_LOW, TEMPERATURE_HIGH = 0.051, 19.9


def temperature_at_bound(temperature: float) -> bool:
    return bool(temperature < TEMPERATURE_LOW or temperature > TEMPERATURE_HIGH)


def run(params: dict, root: str | Path = ".") -> dict:
    cols = ["patientId", "split", "label", "in_intended_use", "view"]
    splits = pd.read_parquet(resolve(params, "splits", root), columns=cols)
    val = splits[(splits["split"] == "val") & splits["in_intended_use"]]
    candidates = {}
    for arch in params["train"]["archs"]:
        preds = pd.read_parquet(paths_for(params, arch, root)["val_pred"])
        frame = val.merge(preds, on="patientId", validate="one_to_one")
        candidates[arch] = {"val_auroc": m.auroc(frame["label"], frame["logit"]), "frame": frame}

    ranked = sorted(candidates, key=lambda a: (-np.nan_to_num(candidates[a]["val_auroc"], nan=-1),
                                              params["train"]["archs"].index(a)))
    selected = ranked[0]
    frame = candidates[selected]["frame"]
    y, logits = frame["label"].to_numpy(), frame["logit"].to_numpy()

    temperature = m.fit_temperature(logits, y)
    prob = m.sigmoid(logits / temperature)
    frozen = freeze_thresholds(y, prob, frame["view"].to_numpy(), params["eval"]["target_specificity"],
                               params["eval"]["threshold_mode"], params["cohorts"]["views"])
    pred = (prob >= row_thresholds(frame, frozen)).astype(int)
    pred_global = (prob >= frozen["threshold_probability"]).astype(int)

    result = {
        "rule": "model with highest validation AUROC (intended-use cohort); ties -> order in train.archs",
        "candidates_val_auroc": {a: round(float(c["val_auroc"]), 4) for a, c in candidates.items()},
        "selected_arch": selected,
        "secondary_archs": ranked[1:],
        "temperature": round(temperature, 6),
        "temperature_at_search_bound": temperature_at_bound(temperature),
        "target_specificity": params["eval"]["target_specificity"],
        **frozen,
        "val_n": len(frame),
        "val_positives": int(y.sum()),
        "val_specificity_at_threshold": round(m.specificity(y, pred), 4),
        "val_sensitivity_at_threshold": round(m.sensitivity(y, pred), 4),
        "val_specificity_at_global_threshold": round(m.specificity(y, pred_global), 4),
        "val_sensitivity_at_global_threshold": round(m.sensitivity(y, pred_global), 4),
        "val_ece_raw": round(m.expected_calibration_error(y, m.sigmoid(logits), params["eval"]["ece_bins"]), 4),
        "val_ece_temperature_scaled": round(m.expected_calibration_error(y, prob, params["eval"]["ece_bins"]), 4),
    }
    write_json(result, Path(root) / "reports" / "frozen" / "operating_point.json")
    return result


def main() -> None:
    args = cli_args(__doc__)
    r = run(load_params(args.params), args.root)
    print(f"selected {r['selected_arch']}; threshold {r['threshold_probability']:.4f} "
          f"{r.get('threshold_by_view', '')} "
          f"(val spec {r['val_specificity_at_threshold']}, sens {r['val_sensitivity_at_threshold']})")


if __name__ == "__main__":
    main()
