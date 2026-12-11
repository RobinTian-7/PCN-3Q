#!/usr/bin/env python3
"""PCN Visualization — nn.svg style

Usage
─────
python generate_vis.py
python generate_vis.py --dataset linear --dims 2 4 1
python generate_vis.py --mode train --dataset linear --batch_size 8 --sample mean
python generate_vis.py --granularity batch
"""

import argparse

from generate_vis_support import build_payload, write_html


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", default="inline", choices=["inline", "linear", "housing"])
    parser.add_argument("--input_dim", type=int, default=2)
    parser.add_argument("--output_dim", type=int, default=1)
    parser.add_argument("--train_size", type=int, default=100)
    parser.add_argument("--test_size", type=int, default=20)
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument(
        "--housing_data_home",
        default=None,
        help="Optional cache directory for California Housing dataset.",
    )
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 3, 1])
    parser.add_argument("--x_lr", type=float, default=0.1)
    parser.add_argument("--w_lr", type=float, default=0.05)
    parser.add_argument("--iters", type=int, default=30, help="inference iterations per step")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        default="demo",
        choices=["demo", "train"],
        help="demo: repeat one sample for N rounds; train: loop dataset batches",
    )
    parser.add_argument("--rounds", type=int, default=20, help="[demo] number of learn rounds")
    parser.add_argument("--samples", type=int, default=12, help="[train] number of batches to capture")
    parser.add_argument(
        "--granularity",
        default="inference",
        choices=["inference", "batch"],
        help="inference: record each iter; batch: record once per step",
    )
    parser.add_argument(
        "--sample",
        default="first",
        choices=["first", "mean"],
        help="first: show xs[0]; mean: show batch average",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--warm_start",
        action="store_true",
        help="skip reset_xs between batches; xs carries over from previous step",
    )
    parser.add_argument(
        "--energy_early_stop_tol",
        type=float,
        default=1e-4,
        help="Truncate the current inference phase if energy changes less than this threshold.",
    )
    parser.add_argument(
        "--energy_early_stop_patience",
        type=int,
        default=3,
        help="Number of consecutive low-change inference iterations before truncating. Use 0 to disable.",
    )
    parser.add_argument("--out", default="pcn_vis.html")
    return parser.parse_args()


def main():
    args = parse_args()
    payload = build_payload(args)
    out = write_html(payload, args.out)
    print(f"Saved : {out.resolve()}")
    print(f"Open  : open {out}")


if __name__ == "__main__":
    main()
