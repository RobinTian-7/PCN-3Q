"""Training, evaluation, reproducibility, and logging utilities for 3Q / PDM."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .diagnostics import compute_collapse_diagnostics
from .model import AntiCollapseHook, ThreeQNetwork


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def predictions_to_classes(preds: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    if preds.dim() == 1 or preds.shape[-1] == 1:
        return (preds.reshape(-1) > threshold).long()
    return preds.argmax(dim=-1)


@torch.no_grad()
def targets_to_classes(targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    if targets.dim() == 1 or targets.shape[-1] == 1:
        return (targets.reshape(-1) > threshold).long()
    return targets.argmax(dim=-1)


@torch.no_grad()
def evaluate_dataset(
    model: ThreeQNetwork,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int = 256,
    threshold: float = 0.5,
    collect_diagnostics: bool = True,
) -> dict[str, Any]:
    """Evaluate free-phase prediction accuracy, MSE, free-phase energy, and collapse diagnostics."""
    n = x.shape[0]
    preds_all: list[torch.Tensor] = []
    hidden_chunks: list[list[torch.Tensor]] = [[] for _ in range(model.num_layers)]
    energy_weighted = 0.0

    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size]
        pred_b = model.predict(xb)
        preds_all.append(pred_b.detach().cpu())
        bs = xb.shape[0]
        energy_weighted += model.energy(refresh_predictions=False) * bs
        if collect_diagnostics:
            for l in range(model.num_layers):
                # .clone(): on CPU, .cpu() returns the same storage, and the next
                # batch's reset_state() zeroes it in place.
                hidden_chunks[l].append(model.xs[l].detach().cpu().clone())

    preds = torch.cat(preds_all, dim=0)
    y_cpu = y.detach().cpu()
    mse = float(torch.mean((preds - y_cpu) ** 2).item())
    acc = float(
        (predictions_to_classes(preds, threshold) == targets_to_classes(y_cpu, threshold))
        .float()
        .mean()
        .item()
    )

    result: dict[str, Any] = {
        "accuracy": acc,
        "mse": mse,
        "free_energy": energy_weighted / float(n),
        "predictions": preds,
    }

    if collect_diagnostics:
        xs_full = [torch.cat(chunks, dim=0) for chunks in hidden_chunks]
        diag = compute_collapse_diagnostics(
            xs=xs_full,
            forward_weights=[layer.weight for layer in model.forward_layers],
            backward_weights=[layer.weight for layer in model.backward_layers],
        )
        result["diagnostics"] = diag
        result["zero_activation_ratio"] = diag.mean_zero_activation_ratio
        result["dead_neuron_ratio"] = diag.mean_dead_neuron_ratio
        result["activation_variance"] = diag.mean_activation_variance
        result["mean_abs_activation"] = diag.mean_abs_activation
        result["wf_wb_identity_err"] = diag.mean_wf_wb_identity_err
        result["wf_wb_angle_deg"] = diag.mean_wf_wb_angle_deg

    return result


def train_model(
    model: ThreeQNetwork,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    x_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    x_test: torch.Tensor | None = None,
    y_test: torch.Tensor | None = None,
    epochs: int = 20,
    batch_size: int = 32,
    shuffle: bool = True,
    lr_decay: float = 1.0,
    eval_batch_size: int = 512,
    eval_every: int = 1,
    reg_fn: AntiCollapseHook | None = None,
    seed: int | None = None,
    verbose: bool = True,
    on_epoch_end: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run standard mini-batch 3Q training and record epoch-level metrics & collapse diagnostics."""
    base_lr_ff = list(model.lr_ff)
    base_lr_fb = list(model.lr_fb)

    loader_gen = torch.Generator()
    if seed is not None:
        loader_gen.manual_seed(seed)

    train_ds = TensorDataset(x_train, y_train)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=loader_gen if shuffle else None,
        drop_last=False,
    )

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _record_eval(
        epoch_idx: int, train_energy: float, train_hidden_energy: float, elapsed: float
    ) -> dict[str, Any]:
        tr_eval = evaluate_dataset(
            model, x_train, y_train, batch_size=eval_batch_size, collect_diagnostics=True
        )
        row: dict[str, Any] = {
            "epoch": epoch_idx,
            "elapsed_sec": round(elapsed, 3),
            "clamped_energy": float(train_energy),
            "clamped_hidden_energy": float(train_hidden_energy),
            "train_acc": tr_eval["accuracy"],
            "train_mse": tr_eval["mse"],
            "train_free_energy": tr_eval["free_energy"],
            "zero_activation_ratio": tr_eval["zero_activation_ratio"],
            "dead_neuron_ratio": tr_eval["dead_neuron_ratio"],
            "activation_variance": tr_eval["activation_variance"],
            "mean_abs_activation": tr_eval["mean_abs_activation"],
            "wf_wb_identity_err": tr_eval["wf_wb_identity_err"],
            "wf_wb_angle_deg": tr_eval["wf_wb_angle_deg"],
        }
        diag = tr_eval["diagnostics"]
        for hm in diag.hidden_layers:
            row[f"h{hm.layer_index}_dead_ratio"] = hm.dead_neuron_ratio
            row[f"h{hm.layer_index}_zero_ratio"] = hm.zero_activation_ratio
            row[f"h{hm.layer_index}_var"] = hm.activation_variance
            row[f"h{hm.layer_index}_mean_abs"] = hm.mean_abs_activation

        if x_val is not None and y_val is not None:
            va_eval = evaluate_dataset(
                model, x_val, y_val, batch_size=eval_batch_size, collect_diagnostics=False
            )
            row["val_acc"] = va_eval["accuracy"]
            row["val_mse"] = va_eval["mse"]

        if x_test is not None and y_test is not None:
            te_eval = evaluate_dataset(
                model, x_test, y_test, batch_size=eval_batch_size, collect_diagnostics=False
            )
            row["test_acc"] = te_eval["accuracy"]
            row["test_mse"] = te_eval["mse"]

        history.append(row)
        if on_epoch_end is not None:
            on_epoch_end(epoch_idx, row)
        if verbose:
            parts = [
                f"Epoch {epoch_idx:3d}/{epochs}",
                f"E={row['clamped_energy']:.4f}",
                f"tr_acc={row['train_acc']:.4f}",
            ]
            if "val_acc" in row:
                parts.append(f"val_acc={row['val_acc']:.4f}")
            if "test_acc" in row:
                parts.append(f"te_acc={row['test_acc']:.4f}")
            parts.extend(
                [
                    f"dead={row['dead_neuron_ratio']:.2%}",
                    f"zero={row['zero_activation_ratio']:.2%}",
                    f"var={row['activation_variance']:.4e}",
                    f"t={elapsed:.1f}s",
                ]
            )
            print(" | ".join(parts), flush=True)
        return row

    # Epoch 0 baseline before any weight updates (clamped energy on sample subset)
    with torch.no_grad():
        x0_sub = x_train[: min(256, x_train.shape[0])]
        y0_sub = y_train[: min(256, y_train.shape[0])]
        x0_dev = model._prepare_tensor(x0_sub, model.dims[0], "inputs")
        y0_dev = model._prepare_tensor(y0_sub, model.dims[-1], "targets")
        model.reset_state(batch_size=x0_dev.shape[0], inputs=x0_dev)
        model.xs[-1].copy_(y0_dev)
        model.us[-1].copy_(y0_dev)
        model.relax(clamp_output=True)
        init_e_info = model.layer_energies(refresh_predictions=False)
        init_e = float(init_e_info["total"])
        init_hid_e = float(init_e_info["hidden"])
    _record_eval(0, init_e, init_hid_e, 0.0)

    for epoch in range(1, epochs + 1):
        decay_factor = lr_decay ** (epoch - 1)
        lr_ff_cur = [lr * decay_factor for lr in base_lr_ff]
        lr_fb_cur = [lr * decay_factor for lr in base_lr_fb]

        energy_sum = 0.0
        hidden_energy_sum = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            e_batch = model.learn(
                xb,
                yb,
                reg_fn=reg_fn,
                lr_ff=lr_ff_cur,
                lr_fb=lr_fb_cur,
            )
            bs = xb.shape[0]
            energy_sum += e_batch * bs
            hidden_energy_sum += model.last_clamped_hidden_energy * bs
            n_seen += bs

        mean_clamped_e = energy_sum / float(max(n_seen, 1))
        mean_hidden_e = hidden_energy_sum / float(max(n_seen, 1))
        if (epoch % eval_every == 0) or (epoch == epochs):
            _record_eval(epoch, mean_clamped_e, mean_hidden_e, time.perf_counter() - t0)

    return history


def save_history_csv(history: Sequence[dict[str, Any]], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        out_path.write_text("", encoding="utf-8")
        return out_path
    fieldnames = list(history[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    return out_path


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path
