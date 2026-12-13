"""Experiment 2: Two-Moons nonlinear classification baseline with 3Q / PDM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.datasets import make_two_moons_datasets
from threeq_clean.model import ThreeQNetwork
from threeq_clean.plotting import plot_two_moons_results
from threeq_clean.train import (
    evaluate_dataset,
    resolve_device,
    save_history_csv,
    save_json,
    seed_everything,
    train_model,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "two_moons"


def run_two_moons_experiment(
    *,
    n_samples: int = 400,
    noise: float = 0.12,
    hidden_dim: int = 32,
    epochs: int = 60,
    batch_size: int = 16,
    lr_ff: float = 0.05,
    lr_fb: float = 0.002,
    x_lr: float = 0.6,
    num_inference_steps: int = 20,
    update_u_with: str = "increment",
    use_gating: bool = True,
    lr_decay: float = 1.0,
    seed: int = 1,
    device: str = "cpu",
    out_dir: str | Path = DEFAULT_OUT_DIR,
    verbose: bool = True,
) -> dict:
    seed_everything(seed)
    dev = resolve_device(device)
    bundle = make_two_moons_datasets(
        n_samples=n_samples, noise=noise, test_size=0.25, seed=seed, one_hot=True
    )

    model = ThreeQNetwork(
        dims=[2, hidden_dim, 2],
        lr_ff=lr_ff,
        lr_fb=lr_fb,
        update_u_with=update_u_with,
        update_scheme="sequential",
        x_lr=x_lr,
        num_inference_steps=num_inference_steps,
        activation="relu",
        output_activation="identity",
        use_gating=use_gating,
        weight_init="xavier_uniform",
        reset_before_learn=True,
        reset_before_predict=True,
        device=dev,
        seed=seed,
    )

    history = train_model(
        model,
        bundle.x_train,
        bundle.y_train,
        x_test=bundle.x_test,
        y_test=bundle.y_test,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        lr_decay=lr_decay,
        eval_every=1,
        seed=seed,
        verbose=False,
    )

    tr_eval = evaluate_dataset(model, bundle.x_train, bundle.y_train, collect_diagnostics=True)
    te_eval = evaluate_dataset(model, bundle.x_test, bundle.y_test, collect_diagnostics=False)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_history_csv(history, out_path / "two_moons_history.csv")
    fig_path = plot_two_moons_results(
        model,
        bundle.meta,
        history,
        out_path / "two_moons_boundary_and_curves.png",
    )

    peak_test_acc = max(r["test_acc"] for r in history)
    summary = {
        "experiment": "two_moons",
        "config": {
            "n_samples": n_samples,
            "noise": noise,
            "dims": model.dims,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_ff": lr_ff,
            "lr_fb": lr_fb,
            "lr_decay": lr_decay,
            "x_lr": x_lr,
            "num_inference_steps": num_inference_steps,
            "update_u_with": update_u_with,
            "use_gating": use_gating,
            "seed": seed,
            "device": str(dev),
        },
        "metrics": {
            "final_train_acc": tr_eval["accuracy"],
            "final_test_acc": te_eval["accuracy"],
            "peak_test_acc": peak_test_acc,
            "final_train_mse": tr_eval["mse"],
            "final_test_mse": te_eval["mse"],
            "initial_clamped_energy": history[0]["clamped_energy"],
            "final_clamped_energy": history[-1]["clamped_energy"],
            "dead_neuron_ratio": tr_eval["dead_neuron_ratio"],
            "zero_activation_ratio": tr_eval["zero_activation_ratio"],
            "activation_variance": tr_eval["activation_variance"],
            "wf_wb_identity_err": tr_eval["wf_wb_identity_err"],
            "wf_wb_angle_deg": tr_eval["wf_wb_angle_deg"],
        },
        "artifacts": {
            "history_csv": str(csv_path),
            "figure_png": str(fig_path),
        },
    }
    json_path = save_json(summary, out_path / "two_moons_summary.json")
    summary["artifacts"]["summary_json"] = str(json_path)

    if verbose:
        print(
            f"[Two-Moons] Train Acc={tr_eval['accuracy']:.2%} | Test Acc={te_eval['accuracy']:.2%} "
            f"(Peak={peak_test_acc:.2%}) | Dead={tr_eval['dead_neuron_ratio']:.2%} | "
            f"Var={tr_eval['activation_variance']:.4f}"
        )
        print(f"[Two-Moons] Saved outputs to {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3Q Two-Moons baseline experiment.")
    parser.add_argument("--n-samples", type=int, default=400)
    parser.add_argument("--noise", type=float, default=0.12)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-ff", type=float, default=0.05)
    parser.add_argument("--lr-fb", type=float, default=0.002)
    parser.add_argument("--x-lr", type=float, default=0.6)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--update-u-with", choices=["mean", "increment"], default="increment")
    parser.add_argument("--no-gating", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_two_moons_experiment(
        n_samples=args.n_samples,
        noise=args.noise,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_ff=args.lr_ff,
        lr_fb=args.lr_fb,
        x_lr=args.x_lr,
        num_inference_steps=args.steps,
        update_u_with=args.update_u_with,
        use_gating=not args.no_gating,
        seed=args.seed,
        device=args.device,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
