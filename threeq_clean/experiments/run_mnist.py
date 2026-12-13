"""Experiment 3: Standard 3Q MNIST baseline (784 -> 500 -> 10, full clamp, no free phase).

Hyperparameters follow the official best Standard (full-clamp, no-free-phase) PDM configuration in
third_party/PDM/contrastive_pdm/README.md and Simulations/MNIST/PredictiveErrorPropagationFullClampNoFreePhase_experiment.py:
  - Architecture: [784, 500, 10], ReLU, use_gating=False
  - Decoupled learning rates: lr_ff = [0.005, 0.005], lr_fb = [0.001, 0.001], epoch decay 0.95^epoch
  - Neural relaxation: x_lr_start=0.6, x_lr_stop=0.02, divide_by_slow_loop_index (mult=0.01), 20 steps
  - Batch size: 20, Epochs: 15, Split: 50k train / 10k val / 10k test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.datasets import load_mnist_datasets
from threeq_clean.model import ThreeQNetwork
from threeq_clean.plotting import plot_mnist_results
from threeq_clean.train import (
    evaluate_dataset,
    resolve_device,
    save_history_csv,
    save_json,
    seed_everything,
    train_model,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "mnist"


def run_mnist_experiment(
    *,
    epochs: int = 15,
    batch_size: int = 20,
    lr_ff: tuple[float, float] = (0.005, 0.005),
    lr_fb: tuple[float, float] = (0.001, 0.001),
    lr_decay: float = 0.95,
    x_lr: float = 0.6,
    x_lr_stop: float = 0.02,
    x_lr_rule: str = "divide_by_slow_loop_index",
    x_lr_decay_multiplier: float = 0.01,
    num_inference_steps: int = 20,
    activation: str = "relu",
    output_activation: str = "relu",
    use_gating: bool = False,
    seed: int = 0,
    max_train: int | None = None,
    max_test: int | None = None,
    data_dir: str | Path | None = None,
    device: str = "auto",
    out_dir: str | Path = DEFAULT_OUT_DIR,
    verbose: bool = True,
) -> dict:
    t_start = time.perf_counter()
    seed_everything(seed)
    dev = resolve_device(device)

    bundle = load_mnist_datasets(
        data_dir=data_dir,
        n_val=10000,
        val_split_seed=0,
        one_hot=True,
        max_train=max_train,
        max_test=max_test,
    )
    if verbose:
        print(
            f"[MNIST] Loaded from {bundle.meta['source']} | "
            f"train={bundle.meta['n_train']}, val={bundle.meta['n_val']}, test={bundle.meta['n_test']} | "
            f"device={dev}"
        )

    model = ThreeQNetwork(
        dims=[784, 500, 10],
        lr_ff=list(lr_ff),
        lr_fb=list(lr_fb),
        gamma_f=0.5,
        gamma_b=0.5,
        update_u_with="increment",
        update_scheme="sequential",
        x_lr=x_lr,
        x_lr_stop=x_lr_stop,
        x_lr_rule=x_lr_rule,
        x_lr_decay_multiplier=x_lr_decay_multiplier,
        num_inference_steps=num_inference_steps,
        activation=activation,
        output_activation=output_activation,
        use_gating=use_gating,
        weight_init="xavier_uniform",
        reset_before_learn=True,
        reset_before_predict=True,
        update_input_feedback=True,
        device=dev,
        seed=seed,
    )

    history = train_model(
        model,
        bundle.x_train,
        bundle.y_train,
        x_val=bundle.x_val,
        y_val=bundle.y_val,
        x_test=bundle.x_test,
        y_test=bundle.y_test,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        lr_decay=lr_decay,
        eval_batch_size=512,
        eval_every=1,
        seed=seed,
        verbose=verbose,
    )

    total_sec = time.perf_counter() - t_start
    te_eval = evaluate_dataset(model, bundle.x_test, bundle.y_test, batch_size=512, collect_diagnostics=True)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_history_csv(history, out_path / "mnist_history.csv")
    fig_path = plot_mnist_results(history, out_path / "mnist_baseline_curves.png")

    peak_test_acc = max(r["test_acc"] for r in history)
    peak_val_acc = max(r["val_acc"] for r in history) if "val_acc" in history[0] else None
    peak_epoch = max(history, key=lambda r: r["test_acc"])["epoch"]

    summary = {
        "experiment": "mnist_baseline",
        "config": {
            "dims": model.dims,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_ff": list(lr_ff),
            "lr_fb": list(lr_fb),
            "lr_decay": lr_decay,
            "x_lr": x_lr,
            "x_lr_stop": x_lr_stop,
            "x_lr_rule": x_lr_rule,
            "x_lr_decay_multiplier": x_lr_decay_multiplier,
            "num_inference_steps": num_inference_steps,
            "activation": activation,
            "output_activation": output_activation,
            "use_gating": use_gating,
            "seed": seed,
            "device": str(dev),
            "data_source": bundle.meta["source"],
            "n_train": bundle.meta["n_train"],
            "n_val": bundle.meta["n_val"],
            "n_test": bundle.meta["n_test"],
        },
        "metrics": {
            "total_elapsed_sec": round(total_sec, 2),
            "final_train_acc": history[-1]["train_acc"],
            "final_val_acc": history[-1].get("val_acc"),
            "final_test_acc": te_eval["accuracy"],
            "peak_val_acc": peak_val_acc,
            "peak_test_acc": peak_test_acc,
            "peak_test_epoch": peak_epoch,
            "official_5seed_peak_ref": 0.8284,
            "initial_clamped_energy": history[0]["clamped_energy"],
            "final_clamped_energy": history[-1]["clamped_energy"],
            "test_dead_neuron_ratio": te_eval["dead_neuron_ratio"],
            "test_zero_activation_ratio": te_eval["zero_activation_ratio"],
            "test_activation_variance": te_eval["activation_variance"],
            "wf_wb_angle_deg": te_eval["wf_wb_angle_deg"],
        },
        "artifacts": {
            "history_csv": str(csv_path),
            "figure_png": str(fig_path),
        },
    }
    json_path = save_json(summary, out_path / "mnist_summary.json")
    summary["artifacts"]["summary_json"] = str(json_path)

    if verbose:
        print(
            f"[MNIST] Done in {total_sec:.1f}s | Final Test={te_eval['accuracy']:.2%} | "
            f"Peak Test={peak_test_acc:.2%} (ep {peak_epoch}) | Official ref=82.84%"
        )
        print(f"[MNIST] Saved outputs to {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3Q MNIST 784-500-10 standard baseline.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr-ff", type=float, nargs=2, default=[0.005, 0.005])
    parser.add_argument("--lr-fb", type=float, nargs=2, default=[0.001, 0.001])
    parser.add_argument("--lr-decay", type=float, default=0.95)
    parser.add_argument("--x-lr", type=float, default=0.6)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_mnist_experiment(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_ff=(args.lr_ff[0], args.lr_ff[1]),
        lr_fb=(args.lr_fb[0], args.lr_fb[1]),
        lr_decay=args.lr_decay,
        x_lr=args.x_lr,
        num_inference_steps=args.steps,
        seed=args.seed,
        max_train=args.max_train,
        max_test=args.max_test,
        data_dir=args.data_dir,
        device=args.device,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
