"""Experiment 4: Controlled reproduction of trivial zero-representation collapse in 3Q / PDM.

Includes two complementary quantitative comparisons:
  4A. 1-1-1 Analytical Toy (directly aligned with Teammate B's interactive animation):
      - Normal convergence (positive init -> y_hat -> 2.0, E -> 0, wf * wb -> 1)
      - Collapse A (negative init, ungated -> x1 = 0, hidden weights shrink to 0, E_hidden -> 0, y_hat = 0)
      - Collapse B (negative init, gated   -> x1 = 0, gate = 0 freezes weights permanently, y_hat = 0)
  4B. Multi-layer Network on Two-Moons (directly motivates Teammate A's JEPA / anti-collapse task):
      - Normal Convergence (2-16-2, healthy Xavier init & decoupled lr)
      - Trivial-Zero Collapse (deep 2-16-8-2 with attenuated init / ungated shrink-to-zero dynamics):
        clamped prediction energy E drops sharply, yet hidden dead/zero ratio approaches ~100%,
        cross-sample activation variance collapses toward 0, and test accuracy stalls near 50%.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.datasets import make_two_moons_datasets
from threeq_clean.model import ThreeQNetwork
from threeq_clean.plotting import plot_collapse_comparison_111, plot_collapse_comparison_network
from threeq_clean.train import (
    resolve_device,
    save_history_csv,
    save_json,
    seed_everything,
    train_model,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "collapse"


def _run_111_trajectory(
    *,
    wf0_init: float,
    wf1_init: float,
    wb0_init: float,
    wb1_init: float,
    use_gating: bool,
    steps: int = 80,
    lr: float = 0.12,
) -> list[dict]:
    x = torch.tensor([[1.0]])
    y = torch.tensor([[2.0]])
    model = ThreeQNetwork(
        dims=[1, 1, 1],
        lr_ff=lr,
        lr_fb=lr,
        update_u_with="mean",
        num_inference_steps=25,
        activation="relu",
        output_activation="identity",
        use_gating=use_gating,
    )
    with torch.no_grad():
        model.forward_layers[0].weight.fill_(wf0_init)
        model.forward_layers[1].weight.fill_(wf1_init)
        model.backward_layers[0].weight.fill_(wb0_init)
        model.backward_layers[1].weight.fill_(wb1_init)

    records: list[dict] = []

    def _snapshot(step_idx: int) -> dict:
        pred_y = float(model.predict(x).item())
        # Evaluate clamped hidden state & energies without modifying weights
        with torch.no_grad():
            model.reset_state(batch_size=1, inputs=x)
            model.xs[-1].copy_(y)
            model.relax(clamp_output=True)
            layer_e = model.layer_energies(refresh_predictions=False)
            hidden_x1 = float(model.xs[1].item())
            hidden_e = float(layer_e["forward"][0] + layer_e["backward"][1])
            total_e = float(layer_e["total"])
            wf0 = float(model.forward_layers[0].weight.item())
            wf1 = float(model.forward_layers[1].weight.item())
            wb0 = float(model.backward_layers[0].weight.item())
            wb1 = float(model.backward_layers[1].weight.item())
        return {
            "step": step_idx,
            "pred_y": pred_y,
            "hidden_x1": hidden_x1,
            "hidden_energy": hidden_e,
            "total_energy": total_e,
            "wf0": wf0,
            "wf1": wf1,
            "wb0": wb0,
            "wb1": wb1,
            "wf0_wb0_prod": wf0 * wb0,
            "wf1_wb1_prod": wf1 * wb1,
        }

    records.append(_snapshot(0))
    for step in range(1, steps + 1):
        model.learn(x, y)
        records.append(_snapshot(step))
    return records


def run_collapse_experiment(
    *,
    steps_111: int = 80,
    moons_epochs: int = 60,
    seed: int = 42,
    device: str = "cpu",
    out_dir: str | Path = DEFAULT_OUT_DIR,
    verbose: bool = True,
) -> dict:
    seed_everything(seed)
    dev = resolve_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part 4A: 1-1-1 Normal vs Negative-Init Collapse (Ungated & Gated)
    # ------------------------------------------------------------------
    hist_111_normal = _run_111_trajectory(
        wf0_init=1.0, wf1_init=0.5, wb0_init=0.5, wb1_init=0.5, use_gating=True, steps=steps_111
    )
    hist_111_ungated = _run_111_trajectory(
        wf0_init=-0.5, wf1_init=0.5, wb0_init=0.5, wb1_init=-0.5, use_gating=False, steps=steps_111
    )
    hist_111_gated = _run_111_trajectory(
        wf0_init=-0.5, wf1_init=0.5, wb0_init=0.5, wb1_init=-0.5, use_gating=True, steps=steps_111
    )

    csv_111_norm = save_history_csv(hist_111_normal, out_path / "collapse_111_normal.csv")
    csv_111_ung = save_history_csv(hist_111_ungated, out_path / "collapse_111_ungated.csv")
    csv_111_gat = save_history_csv(hist_111_gated, out_path / "collapse_111_gated.csv")
    fig_111 = plot_collapse_comparison_111(
        hist_111_normal,
        hist_111_gated,
        hist_111_ungated,
        out_path / "collapse_111_comparison.png",
    )

    # ------------------------------------------------------------------
    # Part 4B: Multi-Layer Two-Moons Normal vs Deep Trivial-Zero Collapse
    # ------------------------------------------------------------------
    bundle = make_two_moons_datasets(
        n_samples=400, noise=0.12, test_size=0.25, seed=seed, one_hot=True
    )

    # Healthy baseline: shallow 2-32-2 with decoupled lr_fb << lr_ff and gated updates
    model_normal = ThreeQNetwork(
        dims=[2, 32, 2],
        lr_ff=0.05,
        lr_fb=0.002,
        update_u_with="increment",
        update_scheme="sequential",
        x_lr=0.6,
        num_inference_steps=20,
        activation="relu",
        output_activation="identity",
        use_gating=True,
        weight_init="xavier_uniform",
        init_scale=1.0,
        device=dev,
        seed=seed,
    )
    hist_net_normal = train_model(
        model_normal,
        bundle.x_train,
        bundle.y_train,
        x_test=bundle.x_test,
        y_test=bundle.y_test,
        epochs=moons_epochs,
        batch_size=16,
        shuffle=True,
        seed=seed,
        verbose=False,
    )

    # Collapsed deep network: 2-16-8-2 with attenuated weights & symmetric large lr_fb=lr_ff
    # Under multi-layer 0.5-damped relaxation, inner hidden layers shrink toward 0, pulling
    # weights toward 0 so clamped energy E drops while hidden representation collapses completely.
    model_collapse = ThreeQNetwork(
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
        device=dev,
        seed=seed,
    )
    hist_net_collapse = train_model(
        model_collapse,
        bundle.x_train,
        bundle.y_train,
        x_test=bundle.x_test,
        y_test=bundle.y_test,
        epochs=moons_epochs,
        batch_size=16,
        shuffle=True,
        seed=seed,
        verbose=False,
    )

    csv_net_norm = save_history_csv(hist_net_normal, out_path / "collapse_moons_normal.csv")
    csv_net_col = save_history_csv(hist_net_collapse, out_path / "collapse_moons_deep.csv")
    fig_net = plot_collapse_comparison_network(
        hist_net_normal,
        hist_net_collapse,
        normal_label="Normal (2-32-2, lr_fb<<lr_ff, gated)",
        collapse_label="Collapsed (2-16-8-2, init 0.35, lr=0.05)",
        save_path=out_path / "collapse_network_comparison.png",
    )

    summary = {
        "experiment": "collapse_comparison",
        "part_111": {
            "normal_final": hist_111_normal[-1],
            "collapse_ungated_init": hist_111_ungated[0],
            "collapse_ungated_final": hist_111_ungated[-1],
            "collapse_gated_final": hist_111_gated[-1],
        },
        "part_network_two_moons": {
            "normal": {
                "dims": model_normal.dims,
                "initial_energy": hist_net_normal[0]["clamped_energy"],
                "final_energy": hist_net_normal[-1]["clamped_energy"],
                "initial_hidden_energy": hist_net_normal[0]["clamped_hidden_energy"],
                "final_hidden_energy": hist_net_normal[-1]["clamped_hidden_energy"],
                "final_train_acc": hist_net_normal[-1]["train_acc"],
                "final_test_acc": hist_net_normal[-1]["test_acc"],
                "final_dead_neuron_ratio": hist_net_normal[-1]["dead_neuron_ratio"],
                "final_zero_activation_ratio": hist_net_normal[-1]["zero_activation_ratio"],
                "final_activation_variance": hist_net_normal[-1]["activation_variance"],
                "final_mean_abs_activation": hist_net_normal[-1]["mean_abs_activation"],
            },
            "collapsed": {
                "dims": model_collapse.dims,
                "initial_energy": hist_net_collapse[0]["clamped_energy"],
                "final_energy": hist_net_collapse[-1]["clamped_energy"],
                "initial_hidden_energy": hist_net_collapse[0]["clamped_hidden_energy"],
                "final_hidden_energy": hist_net_collapse[-1]["clamped_hidden_energy"],
                "final_train_acc": hist_net_collapse[-1]["train_acc"],
                "final_test_acc": hist_net_collapse[-1]["test_acc"],
                "final_dead_neuron_ratio": hist_net_collapse[-1]["dead_neuron_ratio"],
                "final_zero_activation_ratio": hist_net_collapse[-1]["zero_activation_ratio"],
                "final_activation_variance": hist_net_collapse[-1]["activation_variance"],
                "final_mean_abs_activation": hist_net_collapse[-1]["mean_abs_activation"],
                "h1_dead_ratio": hist_net_collapse[-1]["h1_dead_ratio"],
                "h2_dead_ratio": hist_net_collapse[-1]["h2_dead_ratio"],
            },
        },
        "artifacts": {
            "figure_111_png": str(fig_111),
            "figure_network_png": str(fig_net),
            "csv_111_normal": str(csv_111_norm),
            "csv_111_ungated": str(csv_111_ung),
            "csv_111_gated": str(csv_111_gat),
            "csv_network_normal": str(csv_net_norm),
            "csv_network_collapse": str(csv_net_col),
        },
    }
    json_path = save_json(summary, out_path / "collapse_summary.json")
    summary["artifacts"]["summary_json"] = str(json_path)

    if verbose:
        print(
            f"[Collapse 1-1-1] Normal: pred={hist_111_normal[-1]['pred_y']:.4f}, "
            f"E_hid={hist_111_normal[-1]['hidden_energy']:.2e}, wf0*wb0={hist_111_normal[-1]['wf0_wb0_prod']:.4f}"
        )
        print(
            f"[Collapse 1-1-1] Ungated: pred={hist_111_ungated[-1]['pred_y']:.4f}, "
            f"x1={hist_111_ungated[-1]['hidden_x1']:.4f}, "
            f"E_hid: {hist_111_ungated[0]['hidden_energy']:.4f} -> {hist_111_ungated[-1]['hidden_energy']:.2e}, "
            f"wf0={hist_111_ungated[-1]['wf0']:.2e}"
        )
        print(
            f"[Collapse 2-Moons] Normal (2-32-2): test_acc={hist_net_normal[-1]['test_acc']:.2%}, "
            f"dead={hist_net_normal[-1]['dead_neuron_ratio']:.2%}, "
            f"zero={hist_net_normal[-1]['zero_activation_ratio']:.2%}, "
            f"var={hist_net_normal[-1]['activation_variance']:.4e}, "
            f"E_hid={hist_net_normal[-1]['clamped_hidden_energy']:.4f}, "
            f"E={hist_net_normal[-1]['clamped_energy']:.4f}"
        )
        print(
            f"[Collapse 2-Moons] Deep (2-16-8-2): test_acc={hist_net_collapse[-1]['test_acc']:.2%}, "
            f"dead={hist_net_collapse[-1]['dead_neuron_ratio']:.2%}, "
            f"zero={hist_net_collapse[-1]['zero_activation_ratio']:.2%}, "
            f"var={hist_net_collapse[-1]['activation_variance']:.4e}, "
            f"E_hid: {hist_net_collapse[0]['clamped_hidden_energy']:.4f} -> {hist_net_collapse[-1]['clamped_hidden_energy']:.2e}, "
            f"E={hist_net_collapse[-1]['clamped_energy']:.4f}"
        )
        print(f"[Collapse] Saved outputs to {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3Q normal vs trivial-zero collapse experiments.")
    parser.add_argument("--steps-111", type=int, default=80)
    parser.add_argument("--moons-epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_collapse_experiment(
        steps_111=args.steps_111,
        moons_epochs=args.moons_epochs,
        seed=args.seed,
        device=args.device,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
