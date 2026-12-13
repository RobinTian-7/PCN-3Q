"""Systematic single-phase JEPA / VICReg anti-collapse ablation experiments for 3Q / PDM.

Strictly preserves single-phase temporal locality (no free phase, no two-phase contrastive
subtraction, no global backpropagation).

Experiments saved under `threeq_clean/results/jepa/`:
  - Exp 1: Deep Two-Moons collapse rescue (`2-16-8-2`, CPU)
           Baseline vs +Cov only vs +Var only vs +VICReg (Var+Cov) vs +Single-Phase Lateral
  - Exp 2: Single-hidden-layer MNIST (`784-500-10`, 15 epochs, GPU)
           Standard Single-Phase 3Q vs +VICReg (val-selected) vs +Single-Phase Lateral (val-selected)
  - Exp 3: Deep two-hidden-layer MNIST (`784-500-256-10`, 12 epochs, GPU)
           Deep Standard 3Q vs Deep +VICReg (Var+Cov) vs Deep +Single-Phase Lateral
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.anti_collapse import SinglePhaseLateralEntropyDrive, VICRegHook
from threeq_clean.datasets import load_mnist_datasets, make_two_moons_datasets
from threeq_clean.model import ThreeQNetwork
from threeq_clean.train import (
    evaluate_dataset,
    resolve_device,
    save_history_csv,
    save_json,
    seed_everything,
    train_model,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "jepa"

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


# ---------------------------------------------------------------------------
# Fast device-resident epoch trainer for MNIST (uses identical model.learn)
# ---------------------------------------------------------------------------


def _train_mnist_variant(
    model: ThreeQNetwork,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    epochs: int,
    batch_size: int = 20,
    lr_decay: float = 0.95,
    eval_batch_size: int = 512,
    seed: int = 0,
    label: str = "",
) -> list[dict[str, Any]]:
    dev = model.device
    x_tr = x_train.to(dev)
    y_tr = y_train.to(dev)
    x_va = x_val.to(dev)
    y_va = y_val.to(dev)
    x_te = x_test.to(dev)
    y_te = y_test.to(dev)

    base_lr_ff = list(model.lr_ff)
    base_lr_fb = list(model.lr_fb)
    n_train = x_tr.shape[0]
    perm_gen = torch.Generator(device=dev).manual_seed(seed)

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _eval_epoch(ep_idx: int, clamped_e: float, clamped_hid_e: float, elapsed: float) -> dict[str, Any]:
        tr_ev = evaluate_dataset(model, x_tr, y_tr, batch_size=eval_batch_size, collect_diagnostics=False)
        va_ev = evaluate_dataset(model, x_va, y_va, batch_size=eval_batch_size, collect_diagnostics=False)
        te_ev = evaluate_dataset(model, x_te, y_te, batch_size=eval_batch_size, collect_diagnostics=True)
        row: dict[str, Any] = {
            "epoch": ep_idx,
            "elapsed_sec": round(elapsed, 2),
            "clamped_energy": float(clamped_e),
            "clamped_hidden_energy": float(clamped_hid_e),
            "train_acc": tr_ev["accuracy"],
            "val_acc": va_ev["accuracy"],
            "test_acc": te_ev["accuracy"],
            "test_mse": te_ev["mse"],
            "dead_neuron_ratio": te_ev["dead_neuron_ratio"],
            "zero_activation_ratio": te_ev["zero_activation_ratio"],
            "activation_variance": te_ev["activation_variance"],
            "mean_abs_activation": te_ev["mean_abs_activation"],
            "wf_wb_angle_deg": te_ev["wf_wb_angle_deg"],
        }
        diag = te_ev["diagnostics"]
        for hm in diag.hidden_layers:
            row[f"h{hm.layer_index}_dead_ratio"] = hm.dead_neuron_ratio
            row[f"h{hm.layer_index}_zero_ratio"] = hm.zero_activation_ratio
            row[f"h{hm.layer_index}_var"] = hm.activation_variance
            row[f"h{hm.layer_index}_mean_abs"] = hm.mean_abs_activation
        history.append(row)
        print(
            f"[{label}] Ep {ep_idx:2d}/{epochs} | tr={row['train_acc']:.4f} "
            f"val={row['val_acc']:.4f} test={row['test_acc']:.4f} | "
            f"dead={row['dead_neuron_ratio']:.2%} zero={row['zero_activation_ratio']:.2%} "
            f"var={row['activation_variance']:.3e} | E={row['clamped_energy']:.4f} | {elapsed:.1f}s",
            flush=True,
        )
        return row

    # Epoch 0 snapshot before updates
    with torch.no_grad():
        x0 = x_tr[:256]
        y0 = y_tr[:256]
        model.reset_state(batch_size=x0.shape[0], inputs=x0)
        model.xs[-1].copy_(y0)
        model.us[-1].copy_(y0)
        model.relax(clamp_output=True)
        e0 = model.layer_energies(refresh_predictions=False)
    _eval_epoch(0, float(e0["total"]), float(e0["hidden"]), 0.0)

    for ep in range(1, epochs + 1):
        decay = lr_decay ** (ep - 1)
        lff = [v * decay for v in base_lr_ff]
        lfb = [v * decay for v in base_lr_fb]
        perm = torch.randperm(n_train, generator=perm_gen, device=dev)

        e_sum = 0.0
        eh_sum = 0.0
        seen = 0
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            eb = model.learn(xb, yb, lr_ff=lff, lr_fb=lfb)
            bs = xb.shape[0]
            e_sum += eb * bs
            eh_sum += model.last_clamped_hidden_energy * bs
            seen += bs

        _eval_epoch(ep, e_sum / seen, eh_sum / seen, time.perf_counter() - t0)

    return history


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------


def plot_exp1_deep_rescue(
    histories: dict[str, list[dict[str, Any]]],
    save_path: Path,
) -> Path:
    """Four-panel ablation plot for deep Two-Moons 2-16-8-2 collapse rescue."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    styles = {
        "Baseline (no reg)": ("#7f7f7f", "--", 2.2),
        "+Cov only (Barlow-like)": ("#d62728", ":", 2.4),
        "+Var only (floor)": ("#1f77b4", "-.", 2.3),
        "+VICReg (Var+Cov)": ("#2ca02c", "-", 2.6),
        "+Single-Phase Lateral": ("#9467bd", "--", 2.0),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))

    for name, hist in histories.items():
        color, ls, lw = styles.get(name, ("black", "-", 2.0))
        ep = [r["epoch"] for r in hist]
        axes[0, 0].plot(ep, [r["test_acc"] * 100 for r in hist], color=color, ls=ls, lw=lw, label=name)
        axes[0, 1].plot(ep, [r["clamped_energy"] for r in hist], color=color, ls=ls, lw=lw, label=name)
        axes[1, 0].plot(
            ep, [r["dead_neuron_ratio"] * 100 for r in hist], color=color, ls=ls, lw=lw, label=name
        )
        axes[1, 1].semilogy(
            ep, [max(r["activation_variance"], 1e-16) for r in hist], color=color, ls=ls, lw=lw, label=name
        )

    axes[0, 0].axhline(50.0, color="black", ls=":", lw=1.1, alpha=0.6, label="Random Chance (50%)")
    axes[0, 0].set_title("(a) Test Accuracy (%) — Deep 2-16-8-2 Rescue")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Test Accuracy (%)")
    axes[0, 0].set_ylim(38, 102)
    axes[0, 0].legend(loc="best", fontsize=8.2)

    axes[0, 1].axhline(1.5, color="gray", ls=":", lw=1.1, alpha=0.7, label="Collapsed Boundary Floor (1.5)")
    axes[0, 1].set_title("(b) Total Prediction Energy E (Lower = Real Fit)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Clamped Energy E")
    axes[0, 1].legend(loc="best", fontsize=8.2)

    axes[1, 0].set_title("(c) Always-Dead Hidden Neuron Ratio (%)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Dead Ratio (%)")
    axes[1, 0].set_ylim(-4, 106)
    axes[1, 0].legend(loc="best", fontsize=8.2)

    axes[1, 1].set_title("(d) Hidden Cross-Sample Variance (log scale)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Mean Var(x_hidden)")
    axes[1, 1].legend(loc="best", fontsize=8.2)

    fig.suptitle(
        "Exp 1 — Deep Two-Moons (2-16-8-2): Why Variance Floor Is Essential to Rescue 3Q Collapse",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_exp2_mnist_single(
    histories: dict[str, list[dict[str, Any]]],
    save_path: Path,
    official_peak_ref: float = 0.8284,
) -> Path:
    """Three-panel comparison for 15-epoch single-hidden-layer MNIST (784-500-10)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    styles = {
        "Standard Single-Phase 3Q": ("#1f77b4", "-", "o"),
        "+VICReg (Var+Cov, Scheme A)": ("#2ca02c", "-", "^"),
        "+Single-Phase Lateral (Scheme B)": ("#9467bd", "--", "s"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    for name, hist in histories.items():
        color, ls, mk = styles.get(name, ("black", "-", "o"))
        ep = [r["epoch"] for r in hist]
        peak = max(r["test_acc"] for r in hist) * 100
        axes[0].plot(
            ep, [r["test_acc"] * 100 for r in hist],
            color=color, ls=ls, lw=2.2, marker=mk, ms=4.5,
            label=f"{name} (peak {peak:.2f}%)",
        )
        axes[1].semilogy(
            ep, [max(r["activation_variance"], 1e-12) for r in hist],
            color=color, ls=ls, lw=2.2, marker=mk, ms=4.0, label=name,
        )
        axes[2].plot(
            ep, [r["zero_activation_ratio"] * 100 for r in hist],
            color=color, ls=ls, lw=2.2, marker=mk, ms=4.0, label=f"{name} (Zero %)",
        )
        axes[2].plot(
            ep, [r["dead_neuron_ratio"] * 100 for r in hist],
            color=color, ls=":", lw=1.6, alpha=0.8, label=f"{name} (Dead %)",
        )

    axes[0].axhline(
        official_peak_ref * 100, color="gray", ls="--", lw=1.3,
        label=f"Official 5-seed Peak ({official_peak_ref * 100:.2f}%)",
    )
    axes[0].set_title("(a) MNIST Test Accuracy (784-500-10)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(10, 95)
    axes[0].legend(loc="lower right", fontsize=8.0)

    axes[1].set_title("(b) Hidden Activation Variance (log scale)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Var(x_hidden)")
    axes[1].legend(loc="best", fontsize=8.2)

    axes[2].set_title("(c) Zero-Activation & Always-Dead Ratios (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Ratio (%)")
    axes[2].set_ylim(-3, 65)
    axes[2].legend(loc="best", fontsize=7.5)

    fig.suptitle(
        "Exp 2 — Single-Phase MNIST (784-500-10, 15 Epochs): VICReg vs Lateral vs Standard 3Q",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_exp3_mnist_deep(
    histories: dict[str, list[dict[str, Any]]],
    save_path: Path,
) -> Path:
    """Three-panel comparison for deep two-hidden-layer MNIST (784-500-256-10)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    styles = {
        "Deep Standard 3Q": ("#1f77b4", "-", "o"),
        "Deep +VICReg (Var+Cov)": ("#2ca02c", "-", "^"),
        "Deep +Single-Phase Lateral": ("#9467bd", "--", "s"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    for name, hist in histories.items():
        color, ls, mk = styles.get(name, ("black", "-", "o"))
        ep = [r["epoch"] for r in hist]
        peak = max(r["test_acc"] for r in hist) * 100
        axes[0].plot(
            ep, [r["test_acc"] * 100 for r in hist],
            color=color, ls=ls, lw=2.2, marker=mk, ms=4.5,
            label=f"{name} (peak {peak:.2f}%)",
        )
        axes[1].semilogy(
            ep, [max(r["h1_var"], 1e-14) for r in hist],
            color=color, ls="-", lw=2.1, marker=mk, ms=3.8, label=f"{name} (L1: 500)",
        )
        axes[1].semilogy(
            ep, [max(r["h2_var"], 1e-14) for r in hist],
            color=color, ls="--", lw=1.9, alpha=0.85, label=f"{name} (L2: 256)",
        )
        axes[2].plot(
            ep, [r["h1_dead_ratio"] * 100 for r in hist],
            color=color, ls="-", lw=2.0, label=f"{name} L1 Dead%",
        )
        axes[2].plot(
            ep, [r["h2_dead_ratio"] * 100 for r in hist],
            color=color, ls="--", lw=2.0, label=f"{name} L2 Dead%",
        )

    axes[0].set_title("(a) Deep MNIST Test Accuracy (784-500-256-10)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(5, 95)
    axes[0].legend(loc="lower right", fontsize=8.2)

    axes[1].set_title("(b) Per-Layer Hidden Variance (L1 & L2, log scale)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Var(x)")
    axes[1].legend(loc="best", fontsize=7.5)

    axes[2].set_title("(c) Per-Layer Always-Dead Neuron Ratio (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dead Ratio (%)")
    axes[2].set_ylim(-3, 105)
    axes[2].legend(loc="best", fontsize=7.5)

    fig.suptitle(
        "Exp 3 — Deep Two-Hidden-Layer Single-Phase MNIST (784-500-256-10)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------


def run_exp1_deep_moons(out_dir: Path, epochs: int = 60, seed: int = 42) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 1: Deep Two-Moons Collapse Rescue (2-16-8-2)", flush=True)
    print("=" * 72, flush=True)
    bundle = make_two_moons_datasets(n_samples=400, noise=0.12, test_size=0.25, seed=seed, one_hot=True)
    base_kw = dict(
        dims=[2, 16, 8, 2],
        lr_ff=0.05,
        lr_fb=0.05,
        update_u_with="mean",
        update_scheme="sequential",
        num_inference_steps=25,
        activation="relu",
        output_activation="identity",
        use_gating=False,
        weight_init="xavier_uniform",
        init_scale=0.35,
        seed=seed,
    )

    specs = [
        ("Baseline (no reg)", "exp1_baseline", None, None, None),
        (
            "+Cov only (Barlow-like)",
            "exp1_cov_only",
            VICRegHook(lam_var=0.0, lam_cov=1.0, target_std=0.2, mode="cov_only"),
            None,
            0.05,
        ),
        (
            "+Var only (floor)",
            "exp1_var_only",
            VICRegHook(lam_var=1.0, lam_cov=0.0, target_std=0.2, mode="var_only"),
            None,
            0.05,
        ),
        (
            "+VICReg (Var+Cov)",
            "exp1_vicreg",
            VICRegHook(lam_var=1.0, lam_cov=0.5, target_std=0.2, mode="var+cov"),
            None,
            0.05,
        ),
        (
            "+Single-Phase Lateral",
            "exp1_lateral",
            None,
            SinglePhaseLateralEntropyDrive([2, 16, 8, 2], strength=0.08, ema_decay=0.95, epsilon=0.1),
            None,
        ),
    ]

    histories: dict[str, list[dict[str, Any]]] = {}
    metrics_summary: dict[str, Any] = {}
    csv_paths: dict[str, str] = {}

    for label, slug, reg_fn, dyn_fn, reg_lr in specs:
        seed_everything(seed)
        model = ThreeQNetwork(**base_kw, reg_fn=reg_fn, dynamics_fn=dyn_fn, reg_lr=reg_lr)
        hist = train_model(
            model,
            bundle.x_train,
            bundle.y_train,
            x_test=bundle.x_test,
            y_test=bundle.y_test,
            epochs=epochs,
            batch_size=16,
            shuffle=True,
            eval_every=1,
            seed=seed,
            verbose=False,
        )
        histories[label] = hist
        csv_paths[slug] = str(save_history_csv(hist, out_dir / f"{slug}.csv"))
        last = hist[-1]
        peak_te = max(r["test_acc"] for r in hist)
        metrics_summary[label] = {
            "final_train_acc": last["train_acc"],
            "final_test_acc": last["test_acc"],
            "peak_test_acc": peak_te,
            "final_clamped_energy": last["clamped_energy"],
            "final_hidden_energy": last["clamped_hidden_energy"],
            "final_dead_neuron_ratio": last["dead_neuron_ratio"],
            "final_zero_activation_ratio": last["zero_activation_ratio"],
            "final_activation_variance": last["activation_variance"],
            "h1_dead_ratio": last["h1_dead_ratio"],
            "h2_dead_ratio": last["h2_dead_ratio"],
            "h1_var": last["h1_var"],
            "h2_var": last["h2_var"],
        }
        print(
            f"[Exp1] {label:25s} | tr={last['train_acc']:.2%} te={last['test_acc']:.2%} (peak={peak_te:.2%}) | "
            f"dead={last['dead_neuron_ratio']:.2%} zero={last['zero_activation_ratio']:.2%} | "
            f"var={last['activation_variance']:.3e} | E_hid={last['clamped_hidden_energy']:.3e} | E={last['clamped_energy']:.4f}",
            flush=True,
        )

    fig_path = plot_exp1_deep_rescue(histories, out_dir / "jepa_deep_collapse_rescue.png")
    payload = {
        "experiment": "exp1_deep_two_moons_rescue",
        "config": {**base_kw, "epochs": epochs, "batch_size": 16},
        "results": metrics_summary,
        "artifacts": {"figure_png": str(fig_path), "csv": csv_paths},
    }
    save_json(payload, out_dir / "exp1_deep_moons_summary.json")
    print(f"[Exp1] Saved figure -> {fig_path}", flush=True)
    return payload


def run_exp2_mnist_single(
    out_dir: Path,
    *,
    epochs: int = 15,
    device: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print(f"EXP 2: Single-Hidden-Layer MNIST 784-500-10 ({epochs} epochs)", flush=True)
    print("=" * 72, flush=True)
    dev = resolve_device(device)
    bundle = load_mnist_datasets(n_val=10000, val_split_seed=0, one_hot=True)
    assert bundle.x_val is not None and bundle.y_val is not None

    base_kw = dict(
        dims=[784, 500, 10],
        lr_ff=[0.005, 0.005],
        lr_fb=[0.001, 0.001],
        gamma_f=0.5,
        gamma_b=0.5,
        update_u_with="increment",
        update_scheme="sequential",
        x_lr=0.6,
        x_lr_stop=0.02,
        x_lr_rule="divide_by_slow_loop_index",
        x_lr_decay_multiplier=0.01,
        num_inference_steps=20,
        activation="relu",
        output_activation="relu",
        use_gating=False,
        weight_init="xavier_uniform",
        device=dev,
        seed=seed,
    )

    # Validation-selected winners (chosen strictly on 5-epoch val_acc, never test set):
    #   Scheme A: lam_var=1.0, lam_cov=0.1, target_std=0.25, reg_lr=0.003 (val_ep5=84.98%)
    #   Scheme B: strength=0.03, ema_decay=0.99, epsilon=0.1 (val_ep5=81.51%)
    specs = [
        ("Standard Single-Phase 3Q", "exp2_mnist_standard", None, None, None),
        (
            "+VICReg (Var+Cov, Scheme A)",
            "exp2_mnist_vicreg",
            VICRegHook(lam_var=1.0, lam_cov=0.1, target_std=0.25, mode="var+cov"),
            None,
            0.003,
        ),
        (
            "+Single-Phase Lateral (Scheme B)",
            "exp2_mnist_lateral",
            None,
            SinglePhaseLateralEntropyDrive(
                [784, 500, 10], strength=0.03, ema_decay=0.99, epsilon=0.1, device=dev
            ),
            None,
        ),
    ]

    histories: dict[str, list[dict[str, Any]]] = {}
    results_summary: dict[str, Any] = {}
    csv_paths: dict[str, str] = {}

    for label, slug, reg_fn, dyn_fn, reg_lr in specs:
        seed_everything(seed)
        model = ThreeQNetwork(**base_kw, reg_fn=reg_fn, dynamics_fn=dyn_fn, reg_lr=reg_lr)
        hist = _train_mnist_variant(
            model,
            bundle.x_train,
            bundle.y_train,
            bundle.x_val,
            bundle.y_val,
            bundle.x_test,
            bundle.y_test,
            epochs=epochs,
            batch_size=20,
            lr_decay=0.95,
            seed=seed,
            label=slug,
        )
        histories[label] = hist
        csv_paths[slug] = str(save_history_csv(hist, out_dir / f"{slug}.csv"))
        last = hist[-1]
        peak_val_row = max(hist, key=lambda r: r["val_acc"])
        peak_te_row = max(hist, key=lambda r: r["test_acc"])
        results_summary[label] = {
            "final_train_acc": last["train_acc"],
            "final_val_acc": last["val_acc"],
            "final_test_acc": last["test_acc"],
            "peak_val_acc": peak_val_row["val_acc"],
            "peak_val_epoch": peak_val_row["epoch"],
            "peak_test_acc": peak_te_row["test_acc"],
            "peak_test_epoch": peak_te_row["epoch"],
            "test_acc_at_best_val": peak_val_row["test_acc"],
            "initial_var": hist[0]["activation_variance"],
            "final_var": last["activation_variance"],
            "final_dead_ratio": last["dead_neuron_ratio"],
            "final_zero_ratio": last["zero_activation_ratio"],
            "final_energy": last["clamped_energy"],
            "elapsed_sec": last["elapsed_sec"],
        }

    fig_path = plot_exp2_mnist_single(histories, out_dir / "jepa_mnist_comparison.png")
    payload = {
        "experiment": "exp2_mnist_784_500_10",
        "device": str(dev),
        "epochs": epochs,
        "val_selection_note": (
            "Hyperparameters were selected solely on 5-epoch validation accuracy (10k val split, seed=0): "
            "Baseline val_ep5=79.93%, Scheme A (t=0.25, lc=0.1, rlr=0.003) val_ep5=84.98%, "
            "Scheme B (s=0.03, eps=0.1) val_ep5=81.51%."
        ),
        "results": results_summary,
        "artifacts": {"figure_png": str(fig_path), "csv": csv_paths},
    }
    save_json(payload, out_dir / "exp2_mnist_single_summary.json")
    print(f"[Exp2] Saved figure -> {fig_path}", flush=True)
    return payload


def run_exp3_mnist_deep(
    out_dir: Path,
    *,
    epochs: int = 12,
    device: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print(f"EXP 3: Deep Two-Hidden-Layer MNIST 784-500-256-10 ({epochs} epochs)", flush=True)
    print("=" * 72, flush=True)
    dev = resolve_device(device)
    bundle = load_mnist_datasets(n_val=10000, val_split_seed=0, one_hot=True)
    assert bundle.x_val is not None and bundle.y_val is not None

    dims = [784, 500, 256, 10]
    base_kw = dict(
        dims=dims,
        lr_ff=[0.005, 0.005, 0.005],
        lr_fb=[0.001, 0.001, 0.001],
        gamma_f=0.5,
        gamma_b=0.5,
        update_u_with="increment",
        update_scheme="sequential",
        x_lr=0.6,
        x_lr_stop=0.02,
        x_lr_rule="divide_by_slow_loop_index",
        x_lr_decay_multiplier=0.01,
        num_inference_steps=20,
        activation="relu",
        output_activation="relu",
        use_gating=False,
        weight_init="xavier_uniform",
        device=dev,
        seed=seed,
    )

    specs = [
        ("Deep Standard 3Q", "exp3_deep_standard", None, None, None),
        (
            "Deep +VICReg (Var+Cov)",
            "exp3_deep_vicreg",
            VICRegHook(lam_var=1.0, lam_cov=0.1, target_std=0.25, mode="var+cov"),
            None,
            0.003,
        ),
        (
            "Deep +Single-Phase Lateral",
            "exp3_deep_lateral",
            None,
            SinglePhaseLateralEntropyDrive(
                dims, strength=0.02, ema_decay=0.99, epsilon=0.1, device=dev
            ),
            None,
        ),
    ]

    histories: dict[str, list[dict[str, Any]]] = {}
    results_summary: dict[str, Any] = {}
    csv_paths: dict[str, str] = {}

    for label, slug, reg_fn, dyn_fn, reg_lr in specs:
        seed_everything(seed)
        model = ThreeQNetwork(**base_kw, reg_fn=reg_fn, dynamics_fn=dyn_fn, reg_lr=reg_lr)
        hist = _train_mnist_variant(
            model,
            bundle.x_train,
            bundle.y_train,
            bundle.x_val,
            bundle.y_val,
            bundle.x_test,
            bundle.y_test,
            epochs=epochs,
            batch_size=20,
            lr_decay=0.95,
            seed=seed,
            label=slug,
        )
        histories[label] = hist
        csv_paths[slug] = str(save_history_csv(hist, out_dir / f"{slug}.csv"))
        last = hist[-1]
        peak_val_row = max(hist, key=lambda r: r["val_acc"])
        peak_te_row = max(hist, key=lambda r: r["test_acc"])
        results_summary[label] = {
            "final_train_acc": last["train_acc"],
            "final_val_acc": last["val_acc"],
            "final_test_acc": last["test_acc"],
            "peak_val_acc": peak_val_row["val_acc"],
            "peak_val_epoch": peak_val_row["epoch"],
            "peak_test_acc": peak_te_row["test_acc"],
            "peak_test_epoch": peak_te_row["epoch"],
            "test_acc_at_best_val": peak_val_row["test_acc"],
            "h1_initial_var": hist[0]["h1_var"],
            "h1_final_var": last["h1_var"],
            "h2_initial_var": hist[0]["h2_var"],
            "h2_final_var": last["h2_var"],
            "h1_final_dead_ratio": last["h1_dead_ratio"],
            "h2_final_dead_ratio": last["h2_dead_ratio"],
            "h1_final_zero_ratio": last["h1_zero_ratio"],
            "h2_final_zero_ratio": last["h2_zero_ratio"],
            "final_energy": last["clamped_energy"],
            "elapsed_sec": last["elapsed_sec"],
        }

    fig_path = plot_exp3_mnist_deep(histories, out_dir / "jepa_mnist_deep_comparison.png")
    payload = {
        "experiment": "exp3_mnist_784_500_256_10",
        "dims": dims,
        "device": str(dev),
        "epochs": epochs,
        "results": results_summary,
        "artifacts": {"figure_png": str(fig_path), "csv": csv_paths},
    }
    save_json(payload, out_dir / "exp3_mnist_deep_summary.json")
    print(f"[Exp3] Saved figure -> {fig_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-phase JEPA/VICReg 3Q ablation suite.")
    parser.add_argument(
        "--exp",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which experiment to run (1=deep moons, 2=MNIST 784-500-10, 3=deep MNIST 784-500-256-10, all).",
    )
    parser.add_argument("--mnist-epochs", type=int, default=15)
    parser.add_argument("--deep-mnist-epochs", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.exp in ("1", "all"):
        run_exp1_deep_moons(args.out_dir)
    if args.exp in ("2", "all"):
        run_exp2_mnist_single(args.out_dir, epochs=args.mnist_epochs, device=args.device)
    if args.exp in ("3", "all"):
        run_exp3_mnist_deep(args.out_dir, epochs=args.deep_mnist_epochs, device=args.device)


if __name__ == "__main__":
    main()
