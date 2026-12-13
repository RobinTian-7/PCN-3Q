"""Experiment 1: XOR nonlinear classification baseline with 3Q / PDM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.datasets import make_xor_dataset
from threeq_clean.model import ThreeQNetwork
from threeq_clean.plotting import plot_xor_results
from threeq_clean.train import (
    evaluate_dataset,
    resolve_device,
    save_history_csv,
    save_json,
    seed_everything,
    train_model,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "xor"


def run_xor_experiment(
    *,
    hidden_dim: int = 16,
    epochs: int = 300,
    lr_ff: float = 0.15,
    lr_fb: float = 0.15,
    x_lr: float = 0.6,
    num_inference_steps: int = 30,
    update_u_with: str = "mean",
    use_gating: bool = True,
    centered: bool = True,
    batch_size: int = 4,
    seed: int = 42,
    device: str = "cpu",
    out_dir: str | Path = DEFAULT_OUT_DIR,
    verbose: bool = True,
) -> dict:
    seed_everything(seed)
    dev = resolve_device(device)
    bundle = make_xor_dataset(centered=centered, one_hot=False)

    model = ThreeQNetwork(
        dims=[2, hidden_dim, 1],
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
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        eval_every=max(1, epochs // 60),
        seed=seed,
        verbose=False,
    )

    final_eval = evaluate_dataset(model, bundle.x_train, bundle.y_train, collect_diagnostics=True)
    preds_list = [round(float(v), 5) for v in final_eval["predictions"].reshape(-1).tolist()]
    targets_list = [float(v) for v in bundle.y_train.reshape(-1).tolist()]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_history_csv(history, out_path / "xor_history.csv")
    fig_path = plot_xor_results(
        model,
        bundle.x_train.numpy(),
        bundle.meta["y_index"],
        history,
        out_path / "xor_decision_boundary_and_energy.png",
    )

    summary = {
        "experiment": "xor",
        "config": {
            "dims": model.dims,
            "epochs": epochs,
            "lr_ff": lr_ff,
            "lr_fb": lr_fb,
            "x_lr": x_lr,
            "num_inference_steps": num_inference_steps,
            "update_u_with": update_u_with,
            "use_gating": use_gating,
            "centered_inputs": centered,
            "batch_size": batch_size,
            "seed": seed,
            "device": str(dev),
        },
        "metrics": {
            "final_accuracy": final_eval["accuracy"],
            "final_mse": final_eval["mse"],
            "initial_clamped_energy": history[0]["clamped_energy"],
            "final_clamped_energy": history[-1]["clamped_energy"],
            "final_free_energy": final_eval["free_energy"],
            "dead_neuron_ratio": final_eval["dead_neuron_ratio"],
            "zero_activation_ratio": final_eval["zero_activation_ratio"],
            "activation_variance": final_eval["activation_variance"],
            "wf_wb_identity_err": final_eval["wf_wb_identity_err"],
            "wf_wb_angle_deg": final_eval["wf_wb_angle_deg"],
            "predictions": preds_list,
            "targets": targets_list,
        },
        "artifacts": {
            "history_csv": str(csv_path),
            "figure_png": str(fig_path),
        },
    }
    json_path = save_json(summary, out_path / "xor_summary.json")
    summary["artifacts"]["summary_json"] = str(json_path)

    if verbose:
        print(
            f"[XOR] Acc={final_eval['accuracy']:.2%} | MSE={final_eval['mse']:.6f} | "
            f"E: {history[0]['clamped_energy']:.4f} -> {history[-1]['clamped_energy']:.6f} | "
            f"preds={preds_list}"
        )
        print(f"[XOR] Saved outputs to {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3Q XOR baseline experiment.")
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr-ff", type=float, default=0.15)
    parser.add_argument("--lr-fb", type=float, default=0.15)
    parser.add_argument("--x-lr", type=float, default=0.6)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--update-u-with", choices=["mean", "increment"], default="mean")
    parser.add_argument("--no-gating", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_xor_experiment(
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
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
