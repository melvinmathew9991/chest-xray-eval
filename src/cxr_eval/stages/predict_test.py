"""Stage: score the test split ONCE per model, clean and under each pre-declared perturbation.

Runs only after reports/frozen/operating_point.json exists (DVC dependency), so the threshold and
temperature cannot be influenced by test results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.model.dataset import CXRDataset
from cxr_eval.model.nets import load_checkpoint
from cxr_eval.model.train import make_loader, pick_device, predict_logits
from cxr_eval.stages.train_model import paths_for


def conditions(params: dict) -> dict[str, tuple[str, float] | None]:
    cfg = params["eval"]
    conds: dict[str, tuple[str, float] | None] = {"clean": None, f"noise_{cfg['noise_sigma']}": ("noise",
                                                                                                cfg["noise_sigma"])}
    for factor in cfg["contrast_factors"]:
        conds[f"contrast_{factor}"] = ("contrast", factor)
    return conds


def run(params: dict, root: str | Path = ".") -> dict:
    frozen = Path(root) / "reports" / "frozen" / "operating_point.json"
    if not frozen.exists():
        raise FileNotFoundError("operating point not frozen yet; run select_and_freeze first")
    splits = pd.read_parquet(resolve(params, "splits", root), columns=["patientId", "split", "label"])
    index = pd.read_parquet(resolve(params, "image_cache_index", root))
    test = splits[splits["split"] == "test"].merge(index, on="patientId", validate="one_to_one").reset_index(drop=True)
    device = pick_device()
    cache = resolve(params, "image_cache", root)
    written = {}
    for arch in params["train"]["archs"]:
        p = paths_for(params, arch, root)
        model, ckpt = load_checkpoint(p["ckpt"], device)
        out = test[["patientId"]].copy()
        for name, perturb in conditions(params).items():
            ds = CXRDataset(cache, test["cache_row"], test["label"], ckpt["image_size"], train=False,
                            perturb=perturb, seed=params["seed"])
            loader = make_loader(ds, params["eval"]["batch_size"], False, params["train"]["num_workers"],
                                 params["seed"])
            out[f"logit_{name}"] = predict_logits(model, loader, device, params["train"]["amp"])
        p["test_pred"].parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p["test_pred"], index=False)
        written[arch] = len(out)
    return written


def main() -> None:
    args = cli_args(__doc__)
    print(f"test predictions: {run(load_params(args.params), args.root)}")


if __name__ == "__main__":
    main()
