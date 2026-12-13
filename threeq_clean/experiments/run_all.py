"""One-click runner for all four 3Q / PDM baseline and collapse experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.experiments.run_collapse import run_collapse_experiment
from threeq_clean.experiments.run_mnist import run_mnist_experiment
from threeq_clean.experiments.run_two_moons import run_two_moons_experiment
from threeq_clean.experiments.run_xor import run_xor_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 3Q baseline and collapse experiments.")
    parser.add_argument("--mnist-epochs", type=int, default=15)
    parser.add_argument("--mnist-max-train", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    print("=" * 72)
    print("1/4 Running XOR Baseline")
    print("=" * 72)
    run_xor_experiment()

    print("\n" + "=" * 72)
    print("2/4 Running Two-Moons Baseline")
    print("=" * 72)
    run_two_moons_experiment()

    print("\n" + "=" * 72)
    print("3/4 Running Collapse Comparison (1-1-1 & Deep Network)")
    print("=" * 72)
    run_collapse_experiment()

    print("\n" + "=" * 72)
    print("4/4 Running MNIST 784-500-10 Baseline")
    print("=" * 72)
    run_mnist_experiment(
        epochs=args.mnist_epochs,
        max_train=args.mnist_max_train,
        device=args.device,
    )


if __name__ == "__main__":
    main()
