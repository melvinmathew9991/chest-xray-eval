"""Stage: Grad-CAM pointing game on test true positives (AC-9) + marker-review sample.

Committed outputs hold only aggregates. Overlay images are derived from patient X-rays and go to
reports/private/ (git-ignored, never zipped).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cxr_eval import viz
from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.eval.gradcam import (
    GradCAM,
    border_mass,
    box_area_fraction,
    peak_in_original,
    point_in_boxes,
    summarise_border_mass,
)
from cxr_eval.eval.metrics import sigmoid
from cxr_eval.eval.operating_point import ORIGINAL, row_thresholds, uses_deviation
from cxr_eval.model.dataset import CXRDataset
from cxr_eval.model.nets import gradcam_layer, load_checkpoint
from cxr_eval.model.train import pick_device
from cxr_eval.stages.common import write_json
from cxr_eval.stages.evaluate import load_test_frame
from cxr_eval.stages.train_model import paths_for

REVIEW_CATEGORIES = ["lungs", "markers_or_text", "tubes_or_lines", "outside_thorax", "other"]


def _cams(model, arch, ds: CXRDataset, idx: np.ndarray, device, batch: int) -> list[np.ndarray]:
    cam_fn = GradCAM(model, gradcam_layer(model, arch))
    out = []
    try:
        for start in range(0, len(idx), batch):
            chunk = idx[start:start + batch]
            x = torch.stack([ds[int(i)][0] for i in chunk]).to(device)
            cams, _ = cam_fn(x)
            out.extend(cams)
    finally:
        cam_fn.close()
    return out


def _save_overlay(ds: CXRDataset, i: int, cam: np.ndarray, path: Path) -> None:
    img = ds.unit_image(i)[0].numpy()
    fig, ax = viz.plt.subplots(figsize=(3, 3))
    ax.imshow(img, cmap="gray")
    ax.imshow(cam, cmap="magma", alpha=0.45)
    ax.axis("off")
    viz.save(fig, path)


def run(params: dict, root: str | Path = ".") -> dict:
    viz.apply_style()
    root = Path(root)
    op = json.loads((root / "reports" / "frozen" / "operating_point.json").read_text())
    arch = op["selected_arch"]
    device = pick_device()
    model, ckpt = load_checkpoint(paths_for(params, arch, root)["ckpt"], device)
    frame = load_test_frame(params, arch, root)
    index = pd.read_parquet(resolve(params, "image_cache_index", root))
    frame = frame.merge(index, on="patientId", validate="one_to_one")
    ds = CXRDataset(resolve(params, "image_cache", root), frame["cache_row"], frame["label"], ckpt["image_size"],
                    train=False, seed=params["seed"])
    prob = sigmoid(frame["logit_clean"].to_numpy() / op["temperature"])
    boxed_pos = (frame["label"].to_numpy() == 1) & (frame["n_boxes"].to_numpy() > 0)
    tp = np.flatnonzero((prob >= row_thresholds(frame, op)) & boxed_pos)
    tp_original = np.flatnonzero((prob >= row_thresholds(frame, op, ORIGINAL)) & boxed_pos)
    batch = max(1, params["eval"]["batch_size"] // 4)

    # One map per true positive of either rule; each rule is then scored on its own true positives.
    union = np.union1d(tp, tp_original)
    per_image = {}
    for i, cam in zip(union, _cams(model, arch, ds, union, device, batch), strict=True):
        row = frame.iloc[int(i)]
        boxes = [list(b) for b in row["boxes"]]
        x, y = peak_in_original(cam, int(row["rows"]), int(row["cols"]))
        per_image[int(i)] = (point_in_boxes(x, y, boxes), box_area_fraction(boxes, int(row["rows"]), int(row["cols"])),
                             border_mass(cam))
    hits = [per_image[int(i)][0] for i in tp]
    chance = [per_image[int(i)][1] for i in tp]
    borders = [per_image[int(i)][2] for i in tp]

    rng = np.random.default_rng(params["seed"])
    k = min(params["eval"]["gradcam_review_sample"], len(frame))
    sample = np.sort(rng.choice(len(frame), size=k, replace=False)) if k else np.array([], dtype=int)
    private = root / "reports" / "private" / "gradcam_review"
    private.mkdir(parents=True, exist_ok=True)
    sheet = []
    for n, (i, cam) in enumerate(zip(sample, _cams(model, arch, ds, sample, device, batch), strict=True)):
        name = f"review_{n:03d}.png"
        _save_overlay(ds, int(i), cam, private / name)
        sheet.append({"image_file": name, "patientId": frame.iloc[int(i)]["patientId"], "category": "",
                      "notes": ""})
    sheet_path = root / "reports" / "private" / "gradcam_review.csv"
    if not sheet_path.exists():  # never overwrite a review the owner has already filled in
        pd.DataFrame(sheet).to_csv(sheet_path, index=False, lineterminator="\n")

    border_mean, empty_cams = summarise_border_mass(borders)
    result = {
        "selected_arch": arch,
        "true_positives_with_boxes": len(tp),
        "pointing_game_hit_rate": round(float(np.mean(hits)), 4) if hits else None,
        "pointing_game_chance_rate": round(float(np.mean(chance)), 4) if chance else None,
        # Mean over non-empty maps only; None if every map was empty. Empty maps still count as pointing-game
        # misses (AC-9 is defined on all true positives with boxes), and their number is reported.
        "border_cam_mass_mean": None if border_mean is None else round(border_mean, 4),
        "empty_cams": empty_cams,
        "border_band_fraction_of_side": 0.125,
        "review_sample_size": int(k),
        "review_categories": REVIEW_CATEGORIES,
        "review_sheet": "reports/private/gradcam_review.csv (fill the 'category' column, then rerun `report`)",
    }
    if uses_deviation(op):
        hits0 = [per_image[int(i)][0] for i in tp_original]
        chance0 = [per_image[int(i)][1] for i in tp_original]
        result["original_rule"] = {
            "true_positives_with_boxes": len(tp_original),
            "pointing_game_hit_rate": round(float(np.mean(hits0)), 4) if hits0 else None,
            "pointing_game_chance_rate": round(float(np.mean(chance0)), 4) if chance0 else None,
        }
    write_json(result, root / "reports" / "eval" / "gradcam.json")
    return result


def main() -> None:
    args = cli_args(__doc__)
    r = run(load_params(args.params), args.root)
    print(f"pointing game {r['pointing_game_hit_rate']} (chance {r['pointing_game_chance_rate']}) "
          f"on {r['true_positives_with_boxes']} true positives")


if __name__ == "__main__":
    main()
