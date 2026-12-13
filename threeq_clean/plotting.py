"""Publication-quality plotting helpers for 3Q / PDM baseline and collapse experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .model import ThreeQNetwork
from .train import predictions_to_classes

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


@torch.no_grad()
def _predict_grid(model: ThreeQNetwork, grid_np: np.ndarray, chunk_size: int = 1024) -> np.ndarray:
    outs = []
    for start in range(0, len(grid_np), chunk_size):
        xb = torch.from_numpy(grid_np[start : start + chunk_size].astype(np.float32))
        outs.append(model.predict(xb).detach().cpu())
    return torch.cat(outs, dim=0).numpy()


def plot_xor_results(
    model: ThreeQNetwork,
    x_points: np.ndarray,
    y_points: np.ndarray,
    history: Sequence[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Plot XOR 2D decision boundary + prediction-error energy & accuracy convergence."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pad = 0.6
    x_min, x_max = float(x_points[:, 0].min() - pad), float(x_points[:, 0].max() + pad)
    y_min, y_max = float(x_points[:, 1].min() - pad), float(x_points[:, 1].max() + pad)
    steps = 200
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, steps), np.linspace(y_min, y_max, steps))
    grid = np.c_[xx.ravel(), yy.ravel()]
    raw_grid = _predict_grid(model, grid)
    if raw_grid.shape[1] == 1:
        zz = raw_grid.reshape(steps, steps)
        point_pred = _predict_grid(model, x_points).reshape(-1)
        boundary_level = 0.5
        cbar_label = "3Q Raw Output"
    else:
        zz = (raw_grid[:, 1] - raw_grid[:, 0]).reshape(steps, steps)
        point_pred = _predict_grid(model, x_points)[:, 1]
        boundary_level = 0.0
        cbar_label = "Class-1 Margin (y1 - y0)"

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Panel A: Decision boundary
    ax = axes[0]
    cf = ax.contourf(xx, yy, zz, levels=30, cmap="RdBu_r", alpha=0.78)
    ax.contour(xx, yy, zz, levels=[boundary_level], colors="black", linewidths=1.5, linestyles="--")
    ax.scatter(
        x_points[:, 0],
        x_points[:, 1],
        c=y_points,
        cmap="RdBu_r",
        edgecolors="black",
        linewidths=1.4,
        s=130,
        zorder=5,
    )
    for idx, (px, py) in enumerate(x_points):
        ax.annotate(
            f"y={int(y_points[idx])}, pred={point_pred[idx]:.3f}",
            (px, py),
            textcoords="offset points",
            xytext=(0, 14 if py > 0 else -20),
            ha="center",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "alpha": 0.90, "ec": "gray"},
        )
    fig.colorbar(cf, ax=ax, label=cbar_label)
    final_acc = history[-1]["train_acc"]
    ax.set_title(f"3Q XOR Decision Boundary (Acc = {final_acc:.1%})")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    # Panel B: Energy & MSE convergence
    ax2 = axes[1]
    epochs = [row["epoch"] for row in history]
    clamped_e = [row["clamped_energy"] for row in history]
    mse = [row["train_mse"] for row in history]
    acc = [row["train_acc"] for row in history]

    l1 = ax2.plot(epochs, clamped_e, color="#1f77b4", lw=2.0, label="Clamped Energy E")
    l2 = ax2.plot(epochs, mse, color="#ff7f0e", lw=2.0, ls="--", label="Prediction MSE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Energy / MSE")
    ax2.set_title("XOR Convergence: Energy, MSE & Accuracy")

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    l3 = ax2_r.plot(epochs, acc, color="#2ca02c", lw=2.0, label="Accuracy")
    ax2_r.set_ylabel("Accuracy", color="#2ca02c")
    ax2_r.set_ylim(-0.05, 1.08)
    ax2_r.grid(False)

    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="center right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_two_moons_results(
    model: ThreeQNetwork,
    meta: dict[str, Any],
    history: Sequence[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Plot Two-Moons decision boundary + train/test accuracy and energy curves."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x_tr_raw = meta["x_train_raw"]
    x_te_raw = meta["x_test_raw"]
    y_tr_idx = meta["y_train_index"]
    y_te_idx = meta["y_test_index"]
    x_mean = meta["x_mean"]
    x_scale = meta["x_scale"]

    x_all = np.concatenate([x_tr_raw, x_te_raw], axis=0)
    x_min, x_max = float(x_all[:, 0].min() - 0.5), float(x_all[:, 0].max() + 0.5)
    y_min, y_max = float(x_all[:, 1].min() - 0.5), float(x_all[:, 1].max() + 0.5)
    steps = 220
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, steps), np.linspace(y_min, y_max, steps))
    grid_raw = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    grid_scaled = (grid_raw - x_mean) / x_scale
    preds = torch.from_numpy(_predict_grid(model, grid_scaled))
    zz = predictions_to_classes(preds).numpy().reshape(steps, steps)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))

    # Panel A: Decision boundary
    ax = axes[0]
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.35)
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.2, linestyles="--")
    ax.scatter(
        x_tr_raw[:, 0], x_tr_raw[:, 1], c=y_tr_idx, cmap="coolwarm",
        s=26, edgecolors="k", linewidths=0.45, alpha=0.85, label="Train",
    )
    ax.scatter(
        x_te_raw[:, 0], x_te_raw[:, 1], c=y_te_idx, cmap="coolwarm",
        s=42, marker="^", edgecolors="k", linewidths=0.6, alpha=0.95, label="Test",
    )
    tr_acc = history[-1]["train_acc"]
    te_acc = history[-1]["test_acc"]
    ax.set_title(f"3Q Two-Moons Boundary (Train {tr_acc:.1%}, Test {te_acc:.1%})")
    ax.set_xlabel("x1 (original scale)")
    ax.set_ylabel("x2 (original scale)")
    ax.legend(loc="best")

    # Panel B: Train/Test accuracy & energy
    ax2 = axes[1]
    epochs = [row["epoch"] for row in history]
    ax2.plot(epochs, [r["train_acc"] for r in history], lw=2.0, color="#1f77b4", label="Train Acc")
    ax2.plot(epochs, [r["test_acc"] for r in history], lw=2.0, color="#d62728", ls="--", label="Test Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.4, 1.03)
    ax2.set_title("Two-Moons Training Dynamics")

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    ax2_r.plot(
        epochs, [r["clamped_energy"] for r in history],
        lw=1.8, color="#2ca02c", ls=":", label="Clamped Energy E",
    )
    ax2_r.set_ylabel("Clamped Energy E", color="#2ca02c")
    ax2_r.grid(False)

    h1, lab1 = ax2.get_legend_handles_labels()
    h2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lab1 + lab2, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_mnist_results(
    history: Sequence[dict[str, Any]],
    save_path: str | Path,
    official_peak_ref: float = 0.8284,
) -> Path:
    """Plot MNIST 784-500-10 train/val/test accuracy, energy, and hidden diagnostics."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # Panel A: Accuracies
    ax = axes[0]
    ax.plot(epochs, [r["train_acc"] * 100 for r in history], lw=2.0, marker="o", ms=4, label="Train Acc")
    if "val_acc" in history[0]:
        ax.plot(epochs, [r["val_acc"] * 100 for r in history], lw=2.0, marker="s", ms=4, label="Val Acc")
    ax.plot(epochs, [r["test_acc"] * 100 for r in history], lw=2.2, marker="^", ms=4.5, label="Test Acc")
    ax.axhline(
        official_peak_ref * 100, color="gray", ls="--", lw=1.3,
        label=f"Official PDM 5-seed Peak ({official_peak_ref * 100:.2f}%)",
    )
    peak_test = max(r["test_acc"] for r in history) * 100
    ax.set_title(f"MNIST 3Q Baseline (784-500-10) | Peak Test = {peak_test:.2f}%")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")

    # Panel B: Energy & Representation Health
    ax2 = axes[1]
    l1 = ax2.plot(
        epochs, [r["clamped_energy"] for r in history],
        lw=2.0, color="#1f77b4", label="Clamped Energy E",
    )
    l2 = ax2.plot(
        epochs, [r["activation_variance"] for r in history],
        lw=2.0, color="#ff7f0e", ls="--", label="Hidden Act Variance",
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Energy / Variance")
    ax2.set_title("Energy & Hidden Representation Diagnostics")

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    l3 = ax2_r.plot(
        epochs, [r["dead_neuron_ratio"] * 100 for r in history],
        lw=1.8, color="#d62728", ls=":", label="Always-Dead Units (%)",
    )
    l4 = ax2_r.plot(
        epochs, [r["zero_activation_ratio"] * 100 for r in history],
        lw=1.8, color="#9467bd", ls="-.", label="Zero Activations (%)",
    )
    ax2_r.set_ylabel("Zero / Dead Ratio (%)", color="#d62728")
    ax2_r.set_ylim(-2, 105)
    ax2_r.grid(False)

    lines = l1 + l2 + l3 + l4
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="center right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_collapse_comparison_111(
    normal_hist: Sequence[dict[str, Any]],
    collapse_gated_hist: Sequence[dict[str, Any]],
    collapse_ungated_hist: Sequence[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Plot 1-1-1 Normal Convergence vs Dead-ReLU Gated Trap vs Ungated Shrink-to-Zero Collapse."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    series = [
        ("Normal Convergence (w_init > 0)", normal_hist, "#1f77b4", "-"),
        ("Collapse A: Negative Init (ungated, w -> 0)", collapse_ungated_hist, "#d62728", "--"),
        ("Collapse B: Negative Init (gated, frozen dead unit)", collapse_gated_hist, "#ff7f0e", ":"),
    ]

    for label, hist, color, ls in series:
        steps = [r["step"] for r in hist]
        axes[0, 0].plot(steps, [r["pred_y"] for r in hist], color=color, ls=ls, lw=2.2, label=label)
        axes[0, 1].plot(steps, [r["hidden_x1"] for r in hist], color=color, ls=ls, lw=2.2, label=label)
        axes[1, 0].plot(steps, [r["hidden_energy"] for r in hist], color=color, ls=ls, lw=2.2, label=label)
        axes[1, 1].plot(steps, [r["wf0_wb0_prod"] for r in hist], color=color, ls=ls, lw=2.2, label=label)

    axes[0, 0].axhline(2.0, color="green", ls="-.", lw=1.2, alpha=0.8, label="Target y = 2.0")
    axes[0, 0].set_title("(a) Free-Phase Output Prediction y_hat")
    axes[0, 0].set_xlabel("Training Step")
    axes[0, 0].set_ylabel("Predicted Output")
    axes[0, 0].legend(loc="best", fontsize=8.5)

    axes[0, 1].set_title("(b) Hidden Activity x1 (Clamped Phase)")
    axes[0, 1].set_xlabel("Training Step")
    axes[0, 1].set_ylabel("x1")

    axes[1, 0].set_title("(c) Hidden-Layer Prediction Energy E_hidden")
    axes[1, 0].set_xlabel("Training Step")
    axes[1, 0].set_ylabel("MSE(x1, vf1) + MSE(x1, vb1)")

    axes[1, 1].axhline(1.0, color="green", ls="-.", lw=1.2, alpha=0.8, label="Ideal w_f * w_b = 1")
    axes[1, 1].set_title("(d) Forward-Backward Alignment w_f0 * w_b0")
    axes[1, 1].set_xlabel("Training Step")
    axes[1, 1].set_ylabel("w_f0 * w_b0")
    axes[1, 1].legend(loc="best", fontsize=8.5)

    fig.suptitle("3Q (1-1-1): Normal Convergence vs Trivial Zero-State Collapse", fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_collapse_comparison_network(
    normal_hist: Sequence[dict[str, Any]],
    collapse_hist: Sequence[dict[str, Any]],
    normal_label: str,
    collapse_label: str,
    save_path: str | Path,
) -> Path:
    """Four-panel quantitative comparison of Normal Convergence vs Trivial-Zero Collapse on Two-Moons."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    ep_n = [r["epoch"] for r in normal_hist]
    ep_c = [r["epoch"] for r in collapse_hist]

    # (a) Test Accuracy
    ax = axes[0, 0]
    ax.plot(ep_n, [r["test_acc"] * 100 for r in normal_hist], color="#1f77b4", lw=2.3, label=normal_label)
    ax.plot(ep_c, [r["test_acc"] * 100 for r in collapse_hist], color="#d62728", lw=2.3, ls="--", label=collapse_label)
    ax.axhline(50.0, color="gray", ls=":", lw=1.3, label="Random Chance (50%)")
    ax.set_title("(a) Test Accuracy (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(35, 102)
    ax.legend(loc="best", fontsize=8.5)

    # (b) Hidden Prediction Energy E_hidden vs Total Energy E
    ax = axes[0, 1]
    if "clamped_hidden_energy" in normal_hist[0] and "clamped_hidden_energy" in collapse_hist[0]:
        ax.plot(
            ep_n, [r["clamped_hidden_energy"] for r in normal_hist],
            color="#1f77b4", lw=2.3, label=f"{normal_label} (E_hidden)",
        )
        ax.plot(
            ep_c, [r["clamped_hidden_energy"] for r in collapse_hist],
            color="#d62728", lw=2.3, ls="--", label=f"{collapse_label} (E_hidden -> 0!)",
        )
        ax.plot(
            ep_n, [r["clamped_energy"] for r in normal_hist],
            color="#1f77b4", lw=1.3, ls=":", alpha=0.65, label="Normal Total E",
        )
        ax.plot(
            ep_c, [r["clamped_energy"] for r in collapse_hist],
            color="#d62728", lw=1.3, ls=":", alpha=0.65, label="Collapsed Total E (boundary floor)",
        )
        ax.set_title("(b) Hidden Energy E_hidden -> 0 Illusion vs Total E")
    else:
        ax.plot(ep_n, [r["clamped_energy"] for r in normal_hist], color="#1f77b4", lw=2.3, label=normal_label)
        ax.plot(ep_c, [r["clamped_energy"] for r in collapse_hist], color="#d62728", lw=2.3, ls="--", label=collapse_label)
        ax.set_title("(b) Clamped Prediction Energy E")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Energy")
    ax.legend(loc="best", fontsize=8.0)

    # (c) Hidden Dead / Zero Ratio
    ax = axes[1, 0]
    ax.plot(
        ep_n, [r["zero_activation_ratio"] * 100 for r in normal_hist],
        color="#1f77b4", lw=2.3, label=f"{normal_label} (Zero %)",
    )
    ax.plot(
        ep_c, [r["zero_activation_ratio"] * 100 for r in collapse_hist],
        color="#d62728", lw=2.3, ls="--", label=f"{collapse_label} (Zero %)",
    )
    ax.plot(
        ep_c, [r["dead_neuron_ratio"] * 100 for r in collapse_hist],
        color="#ff7f0e", lw=2.0, ls=":", label=f"{collapse_label} (Always-Dead %)",
    )
    ax.set_title("(c) Hidden Layer Dead / Zero Activation Ratio (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Ratio (%)")
    ax.set_ylim(-3, 105)
    ax.legend(loc="best", fontsize=8.5)

    # (d) Cross-Sample Activation Variance (log scale)
    ax = axes[1, 1]
    eps = 1e-12
    ax.semilogy(
        ep_n, [max(r["activation_variance"], eps) for r in normal_hist],
        color="#1f77b4", lw=2.3, label=normal_label,
    )
    ax.semilogy(
        ep_c, [max(r["activation_variance"], eps) for r in collapse_hist],
        color="#d62728", lw=2.3, ls="--", label=collapse_label,
    )
    ax.set_title("(d) Hidden Cross-Sample Activation Variance (log scale)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Var(x_hidden)")
    ax.legend(loc="best", fontsize=8.5)

    fig.suptitle(
        "Quantitative Collapse Diagnosis: Normal Convergence vs Trivial Zero Representation",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
