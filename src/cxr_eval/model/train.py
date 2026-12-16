"""Training loop: fixed seeds, mixed precision on CUDA, early stopping on validation AUROC, MLflow logging."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler

from cxr_eval.eval.metrics import auroc
from cxr_eval.model.dataset import CXRDataset
from cxr_eval.model.nets import build_model


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(ds: CXRDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int,
                persistent: bool = True, sampler: Sampler | None = None) -> DataLoader:
    """persistent=False for the training loader: persistent workers keep the copy of the dataset they
    started with, so ds.set_epoch() would never reach them and every epoch would reuse epoch 0's
    augmentation. A sampler replaces shuffling."""
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=persistent and num_workers > 0,
                      generator=torch.Generator().manual_seed(seed))


def view_balance_weights(views: pd.Series, labels: pd.Series) -> np.ndarray:
    """Per-image sampling weights P(y) / P(y | view).

    Under these weights every view has the same expected positive rate (the overall prevalence),
    so view stops predicting the label in the training stream, while the overall prevalence and each
    view's share of images are unchanged. Missing views form their own group.
    """
    frame = pd.DataFrame({"view": views.fillna("unknown").to_numpy(), "y": labels.to_numpy()})
    p_y = frame["y"].map(frame["y"].value_counts(normalize=True))
    p_y_given_view = frame.groupby("view")["y"].transform(lambda s: s.map(s.value_counts(normalize=True)))
    return (p_y / p_y_given_view).to_numpy(dtype=np.float64)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> np.ndarray:
    model.eval()
    out = []
    ctx = torch.autocast("cuda", dtype=torch.float16) if (amp and device.type == "cuda") else nullcontext()
    with ctx:
        for x, _ in loader:
            out.append(model(x.to(device, non_blocking=True)).float().squeeze(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


class _Tracker:
    """Thin MLflow wrapper; if MLflow is disabled or missing, logging becomes a no-op."""

    def __init__(self, enabled: bool, uri: str, experiment: str, run_name: str):
        self.mlflow = None
        self.run_id = None
        if not enabled:
            return
        try:
            import mlflow
        except ImportError:
            print("MLflow not installed; continuing without experiment tracking")
            return
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        self.mlflow = mlflow
        self.run_id = mlflow.start_run(run_name=run_name).info.run_id

    def params(self, values: dict) -> None:
        if self.mlflow:
            self.mlflow.log_params(values)

    def metrics(self, values: dict, step: int) -> None:
        if self.mlflow:
            self.mlflow.log_metrics(values, step=step)

    def artifact(self, path: Path) -> None:
        if self.mlflow:
            self.mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()


def train_model(arch: str, splits: pd.DataFrame, cache_index: pd.DataFrame, params: dict, root: Path,
                ckpt_path: Path, val_pred_path: Path, history_path: Path, show_progress: bool = True) -> dict:
    cfg = params["train"]
    seed = params["seed"]
    set_seed(seed, cfg["deterministic"])
    device = pick_device()
    amp = bool(cfg["amp"]) and device.type == "cuda"

    frame = splits.merge(cache_index, on="patientId", validate="one_to_one")
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    val_eval = val["in_intended_use"].to_numpy()  # selection metric on the intended-use population
    cache = root / params["paths"]["image_cache"]

    train_ds = CXRDataset(cache, train["cache_row"], train["label"], cfg["image_size"], train=True, seed=seed,
                          noise_sigma_max=cfg["noise_aug_max_sigma"], noise_prob=cfg["noise_aug_prob"])
    val_ds = CXRDataset(cache, val["cache_row"], val["label"], cfg["image_size"], train=False, seed=seed)
    sampler = None
    if cfg["view_balanced_sampling"]:
        sampler = WeightedRandomSampler(torch.tensor(view_balance_weights(train["view"], train["label"])),
                                        num_samples=len(train), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    train_loader = make_loader(train_ds, cfg["batch_size"], True, cfg["num_workers"], seed, persistent=False,
                               sampler=sampler)
    val_loader = make_loader(val_ds, cfg["batch_size"], False, cfg["num_workers"], seed)

    model = build_model(arch, pretrained=cfg["pretrained"]).to(device)
    # pos_weight shifts every logit by ~log(neg/pos), which temperature scaling cannot undo (AC-6),
    # so it is off by default; train.pos_weight: true restores it.
    n_pos = float(train["label"].sum())
    pos_weight = torch.tensor([(len(train) - n_pos) / n_pos], device=device) if cfg["pos_weight"] else None
    pos_weight_value = None if pos_weight is None else round(pos_weight.item(), 4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tracker = _Tracker(cfg["mlflow"]["enabled"], cfg["mlflow"]["tracking_uri"], cfg["mlflow"]["experiment"], arch)
    tracker.params({"arch": arch, "device": device.type, "amp": amp, "pos_weight_value": pos_weight_value,
                    "n_train": len(train), "n_val": len(val), "seed": seed,
                    **{k: v for k, v in cfg.items() if not isinstance(v, dict)}})

    history, best, best_epoch, stale = [], -np.inf, -1, 0
    for epoch in range(cfg["epochs"]):
        start = time.time()
        model.train()
        train_ds.set_epoch(epoch)
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
            with ctx:
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        val_logits = predict_logits(model, val_loader, device, amp)
        val_auroc = auroc(val["label"].to_numpy()[val_eval], val_logits[val_eval])
        record = {"epoch": epoch, "train_loss": running / max(seen, 1), "val_auroc": val_auroc,
                  "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - start, 1)}
        history.append(record)
        tracker.metrics({k: v for k, v in record.items() if k != "epoch" and np.isfinite(v)}, step=epoch)
        if show_progress:
            print(f"[{arch}] epoch {epoch}: loss {record['train_loss']:.4f} val AUROC {val_auroc:.4f} "
                  f"({record['seconds']}s)")

        if np.isfinite(val_auroc) and val_auroc > best:
            best, best_epoch, stale = val_auroc, epoch, 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": arch, "state_dict": model.state_dict(), "epoch": epoch,
                        "val_auroc": val_auroc, "image_size": cfg["image_size"]}, ckpt_path)
            val_pred_path.parent.mkdir(parents=True, exist_ok=True)
            val[["patientId"]].assign(logit=val_logits).to_parquet(val_pred_path, index=False)
        else:
            stale += 1
            if stale >= cfg["early_stopping_patience"]:
                break

    if best_epoch < 0:  # e.g. single-class validation in a degenerate smoke run: keep the last model
        best_epoch = len(history) - 1
        torch.save({"arch": arch, "state_dict": model.state_dict(), "epoch": best_epoch, "val_auroc": float("nan"),
                    "image_size": cfg["image_size"]}, ckpt_path)
        val[["patientId"]].assign(logit=val_logits).to_parquet(val_pred_path, index=False)

    summary = {"arch": arch, "device": device.type, "amp": amp, "best_epoch": best_epoch,
               "best_val_auroc_intended_use": None if not np.isfinite(best) else round(float(best), 4),
               "epochs_run": len(history), "pos_weight": pos_weight_value,
               "view_balanced_sampling": bool(cfg["view_balanced_sampling"]),
               "noise_aug_max_sigma": cfg["noise_aug_max_sigma"],
               "tracking": "mlflow" if tracker.mlflow else "none", "mlflow_run_id": tracker.run_id,
               "torch_version": torch.__version__, "history": history}
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    tracker.artifact(history_path)
    tracker.end()
    return summary
