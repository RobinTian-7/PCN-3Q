"""
PCN 训练过程可视化 —— 误差连线图（batch 级细粒度版）

对每个 batch 可视化完整流程：
  1. batch 开始前的状态
  2. predict 阶段 inference 迭代过程（xs 逐步收敛）
  3. learn 之前的状态
  4. learn 阶段 inference 迭代过程
  5. weight update 之后的状态

用法：
    python vis_pcn_state.py [--epochs 1] [--batch_size 64] [--output pcn_train.gif] ...
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import imageio
from torch.utils.data import DataLoader
from tqdm import tqdm

from PCN import PCN, build_california_housing_datasets, build_linear_datasets


# ── 颜色工具 ──────────────────────────────────────────────

def error_color(err: float, max_err: float = 1.0):
    """误差越大越红，越小越绿。"""
    t = min(abs(err) / max_err, 1.0)
    return (t, 1.0 - t, 0.0)


# ── 状态记录器 ────────────────────────────────────────────

class StateRecorder:
    """记录 PCN 各层 xs/vs 快照。"""

    def __init__(self):
        self.snapshots = []  # list of (xs, vs, label)

    @torch.no_grad()
    def capture_current(self, model, label: str = "", sample_idx: int = 0):
        """只读取当前模型 xs/vs 的快照，不修改模型状态。"""
        xs = [model.xs[l][sample_idx].detach().cpu().numpy().copy()
              for l in range(model.num_layers)]
        vs = [model.vs[l][sample_idx].detach().cpu().numpy().copy()
              for l in range(model.num_layers)]
        self.snapshots.append((xs, vs, label))


# ── 单帧绘制 ─────────────────────────────────────────────

def _node_positions(dims):
    """经典神经网络布局：每层竖直排列，层间水平排开，各层竖直居中。
    返回 dict: (layer, dim) -> (x, y)
    """
    num_layers = len(dims)
    max_dim = max(dims)
    layer_gap = 4.0        # 层间水平间距
    node_gap = 1.2         # 同层节点竖直间距

    pos = {}
    for l in range(num_layers):
        n = dims[l]
        cx = l * layer_gap
        total_h = (n - 1) * node_gap
        top = total_h / 2.0
        for d in range(n):
            pos[(l, d)] = (cx, top - d * node_gap)
    return pos, layer_gap, node_gap


def draw_snapshot(
    xs: list,
    vs: list,
    dims: list,
    title: str = "",
    max_error_for_color: float = 1.5,
):
    """经典神经网络误差连线图。"""
    num_layers = len(dims)
    max_dim = max(dims)
    pos, layer_gap, node_gap = _node_positions(dims)

    fig_w = max(num_layers * 3.0, 8)
    fig_h = max(max_dim * 1.0 + 1.5, 5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    err_scale = 5
    ball_size = 18

    for l in range(num_layers - 1):
        for d_src in range(dims[l]):
            sx, sy = pos[(l, d_src)]
            for d_dst in range(dims[l + 1]):
                dx, dy = pos[(l + 1, d_dst)]
                ax.plot([sx, dx], [sy, dy], color="#d0d0d0", linewidth=0.3, zorder=1)

    for l in range(num_layers):
        for d in range(dims[l]):
            cx, cy = pos[(l, d)]
            if l == 0:
                ax.scatter(cx, cy, s=ball_size, c="royalblue", zorder=5, edgecolors="none")
            else:
                err = abs(float(xs[l][d]) - float(vs[l][d]))
                half = err * err_scale / 2.0
                ec = error_color(err, max_error_for_color)
                x_px = cx - half
                v_px = cx + half
                ax.plot([x_px, v_px], [cy, cy], color=ec, linewidth=2, zorder=3,
                        solid_capstyle="round")
                ax.scatter(x_px, cy, s=ball_size, c="royalblue", zorder=5, edgecolors="none")
                ax.scatter(v_px, cy, s=ball_size, facecolors="none",
                           edgecolors="red", linewidths=1.0, zorder=5)

    for l in range(num_layers):
        cx = l * layer_gap
        name = "input" if l == 0 else ("output" if l == num_layers - 1 else "hidden")
        bottom_y = -(max_dim - 1) * node_gap / 2.0 - 1.0
        ax.text(cx, bottom_y, f"L{l} ({name})\ndim={dims[l]}",
                ha="center", va="top", fontsize=7, fontweight="bold", color="#555")

    pad = 1.5
    x_max = (num_layers - 1) * layer_gap
    y_ext = (max_dim - 1) * node_gap / 2.0
    ax.set_xlim(-pad, x_max + pad)
    ax.set_ylim(-y_ext - 1.8, y_ext + pad)
    ax.set_aspect("equal")
    ax.axis("off")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="royalblue",
               markersize=6, label="State x"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="red", markeredgewidth=1.0, markersize=6, label="Prediction v"),
        Line2D([0], [0], color="red", linewidth=2, label="|x-v| large"),
        Line2D([0], [0], color="green", linewidth=2, label="|x-v| small"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=6, framealpha=0.9)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def fig_to_rgb(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf.reshape(h, w, 4)[:, :, :3]


# ── GIF 合成 ─────────────────────────────────────────────

def compose_gif(snapshots, dims, output_path="pcn_train.gif", fps=4, max_error_for_color=1.5):
    frames = []
    for i, (xs, vs, label) in enumerate(snapshots):
        fig = draw_snapshot(xs, vs, dims, title=label,
                            max_error_for_color=max_error_for_color)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    imageio.mimsave(output_path, frames, fps=fps, loop=0)
    print(f"Saved {len(frames)} frames -> {output_path}")


# ── 带可视化的训练 ────────────────────────────────────────

@torch.no_grad()
def train_with_vis(args):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")

    if args.dataset == "linear":
        train_dataset, test_dataset, input_dim, output_dim = build_linear_datasets(
            train_size=args.train_data_size,
            test_size=args.test_data_size,
            seed=args.seed,
            input_dim=args.dims[0],
            output_dim=args.dims[-1],
            noise_std=args.noise_std,
        )
    else:
        train_dataset, test_dataset, input_dim, output_dim = build_california_housing_datasets(
            train_size=args.train_data_size,
            test_size=args.test_data_size,
            seed=args.seed,
            data_home=args.housing_data_home,
        )
    if args.dims[0] != input_dim or args.dims[-1] != output_dim:
        hidden = args.dims[1:-1] if len(args.dims) > 2 else [16]
        args.dims = [input_dim, *hidden, output_dim]
        print(f"Adjusted --dims to match dataset: {args.dims}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = PCN(
        dims=args.dims,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        x_lr=args.x_lr,
        w_lr=args.w_lr,
        num_inference_iterations=args.num_inference_iterations,
    )

    recorder = StateRecorder()
    n_iters = model.num_inference_iterations
    cap_every = args.capture_every_iter  # 每隔多少 inference 迭代拍一帧

    best_val_loss = float("inf")

    cap_batch = args.capture_every_batch  # 每隔多少 batch 做一次细粒度记录

    for epoch in range(args.epochs):
        train_loss = 0.0
        total = 0
        for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)):
            x = x.to(device)
            y = y.to(device)
            should_capture = (batch_idx % cap_batch == 0)

            if not should_capture:
                # 普通训练，不拍快照
                pred = model.predict(x)
                model.learn(x, y)
            else:
                batch_tag = f"E{epoch} B{batch_idx}"

                # ── 1. Predict 阶段：手动拆开 predict() ──
                inputs = model._ensure_batch_size(x)
                model._ensure_capacity(inputs.size(0))
                model.reset_xs()
                model.xs[0].copy_(inputs)

                recorder.capture_current(model, label=f"{batch_tag} | predict init")

                for it in range(n_iters):
                    model.update_vs()
                    model.update_xs(is_include_input_layer=False, is_include_last_layer=True)
                    if it % cap_every == 0 or it == n_iters - 1:
                        recorder.capture_current(model, label=f"{batch_tag} | predict iter {it}")

                pred = model.xs[-1].clone()

                # ── 2. Learn 阶段：手动拆开 learn() ──
                model.reset_xs()
                model.xs[0].copy_(inputs)
                targets = model._ensure_batch_size(y)
                model.xs[-1].copy_(targets)

                recorder.capture_current(model, label=f"{batch_tag} | learn init")

                for it in range(n_iters):
                    model.update_vs()
                    model.update_xs(is_include_input_layer=False, is_include_last_layer=False)
                    if it % cap_every == 0 or it == n_iters - 1:
                        recorder.capture_current(model, label=f"{batch_tag} | learn iter {it}")

                # ── 3. Weight update ──
                model.update_ws()
                recorder.capture_current(model, label=f"{batch_tag} | after weight update")

            train_loss += model.mse(pred, y)
            total += 1

        train_loss /= total

        # ── eval ──
        val_loss = 0.0
        val_total = 0
        for vx, vy in test_loader:
            vx = vx.to(device)
            vy = vy.to(device)
            vp = model.predict(vx)
            val_loss += model.mse(vp, vy)
            val_total += 1
        val_loss /= val_total

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                         "best_val_loss": best_val_loss}, "best.ckpt")
            print("  saved best.ckpt")

    # ── 合成 GIF ──
    print(f"\nCaptured {len(recorder.snapshots)} snapshots, composing GIF...")
    compose_gif(recorder.snapshots, model.dims, args.output, fps=args.fps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCN training with error-line visualization.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train_data_size", type=int, default=1000)
    parser.add_argument("--test_data_size", type=int, default=200)
    parser.add_argument("--dims", type=int, nargs="+", default=[8, 16, 1])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--w_lr", type=float, default=0.05)
    parser.add_argument("--x_lr", type=float, default=0.01)
    parser.add_argument("--num_inference_iterations", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--housing_data_home", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="housing",
                        choices=["housing", "linear"])
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--capture_every_iter", type=int, default=10,
                        help="Every N inference iterations within predict/learn, capture one snapshot")
    parser.add_argument("--capture_every_batch", type=int, default=5,
                        help="Every N batches, do detailed capture (others train without snapshots)")
    parser.add_argument("--output", type=str, default="pcn_train.gif")
    parser.add_argument("--fps", type=int, default=4)
    args = parser.parse_args()

    train_with_vis(args)
