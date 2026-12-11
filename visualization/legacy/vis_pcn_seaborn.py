"""
PCN / ThreeQ 训练过程可视化 —— Seaborn 美化版

用 seaborn 主题 + 渐变色调 + heatmap 误差条，支持 PCN 和 ThreeQV4Model。
通过 --model pcn|threeq 切换模型类型。

用法：
    python vis_pcn_seaborn.py --model pcn --dataset linear --dims 2 8 2 --epochs 1 ...
    python vis_pcn_seaborn.py --model threeq --dataset housing --dims 8 16 1 --epochs 1 ...
"""

import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import seaborn as sns
import imageio
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── seaborn 全局主题 ──────────────────────────────────────
sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=0.9,
    rc={
        "axes.facecolor": "#f8f9fa",
        "figure.facecolor": "#ffffff",
        "grid.color": "#e0e0e0",
        "grid.linewidth": 0.5,
    },
)

ERROR_CMAP = sns.color_palette("YlOrRd", as_cmap=True)
PAL = sns.color_palette("muted")
CLR_X = PAL[0]
CLR_V = PAL[3]
CLR_PREDICT = sns.color_palette("pastel")[0]
CLR_LEARN = sns.color_palette("pastel")[2]
CLR_UPDATE = sns.color_palette("pastel")[4]


# ══════════════════════════════════════════════════════════
#  Adapter：统一 PCN 和 ThreeQ 的接口
# ══════════════════════════════════════════════════════════

class PCNAdapter:
    """PCN 模型适配器。"""

    def __init__(self, model):
        self.model = model

    @property
    def dims(self):
        return list(self.model.dims)

    @property
    def num_layers(self):
        return self.model.num_layers

    @property
    def num_inference_iterations(self):
        return self.model.num_inference_iterations

    @property
    def device(self):
        return self.model.device

    def get_xs_vs(self, sample_idx=0):
        """返回 (xs_list, vs_list)，每个元素是 numpy array。"""
        xs = [self.model.xs[l][sample_idx].detach().cpu().numpy().copy()
              for l in range(self.num_layers)]
        vs = [self.model.vs[l][sample_idx].detach().cpu().numpy().copy()
              for l in range(self.num_layers)]
        return xs, vs

    def setup_predict(self, x):
        inputs = self.model._ensure_batch_size(x)
        self.model._ensure_capacity(inputs.size(0))
        self.model.reset_xs()
        self.model.xs[0].copy_(inputs)

    def predict_step(self):
        self.model.update_vs()
        self.model.update_xs(is_include_input_layer=False, is_include_last_layer=True)

    def get_prediction(self):
        return self.model.xs[-1].clone()

    def setup_learn(self, x, y):
        inputs = self.model._ensure_batch_size(x)
        targets = self.model._ensure_batch_size(y)
        self.model._ensure_capacity(inputs.size(0))
        self.model.reset_xs()
        self.model.xs[0].copy_(inputs)
        self.model.xs[-1].copy_(targets)

    def learn_step(self):
        self.model.update_vs()
        self.model.update_xs(is_include_input_layer=False, is_include_last_layer=False)

    def update_weights(self):
        self.model.update_ws()

    def predict_no_capture(self, x):
        return self.model.predict(x)

    def learn_no_capture(self, x, y):
        self.model.learn(x, y)

    def mse(self, a, b):
        return self.model.mse(a, b)

    def state_dict(self):
        return self.model.state_dict()


class ThreeQAdapter:
    """ThreeQV4Model 模型适配器。

    ThreeQ 的变量：
      hs  — pre-activation state (dict)
      xs  — post-activation state (dict, xs[l] = g_fn(hs[l]))
      vfs — forward prediction pre-activation (dict)
      gfs — forward prediction post-activation (dict)

    对应到可视化：
      state x  → xs[l]
      prediction v → gfs[l] (forward prediction)
    """

    def __init__(self, model):
        self.model = model

    @property
    def dims(self):
        return [self.model.layer_sizes[l] for l in range(self.model.num_layers)]

    @property
    def num_layers(self):
        return self.model.num_layers

    @property
    def num_inference_iterations(self):
        return self.model.num_inference_iterations

    @property
    def device(self):
        return self.model.device

    def get_xs_vs(self, sample_idx=0):
        """返回 (xs_list, vs_list)。

        xs[l] = model.xs[l]（post-activation state）
        vs[l] = model.gfs[l]（forward prediction，input 层为 0）
        """
        xs = []
        vs = []
        for l in range(self.num_layers):
            if l in self.model.xs:
                xs.append(self.model.xs[l][sample_idx].detach().cpu().numpy().copy())
            else:
                xs.append(np.zeros(self.model.layer_sizes[l]))
            if l in self.model.gfs:
                vs.append(self.model.gfs[l][sample_idx].detach().cpu().numpy().copy())
            else:
                vs.append(np.zeros(self.model.layer_sizes[l]))
        return xs, vs

    def setup_predict(self, x):
        self.model.reset_hs()
        self.model.hs[self.model.l_first_layer].copy_(x.to(self.device))
        if self.model.is_adaptive_hs_lr:
            self.model.hs_lr = self.model.adaptive_hs_lr_scheduler.reset()

    def predict_step(self):
        self.model.update_hs_xs_vs_gs_es()
        self.model.update_es_hs(
            is_include_last_layer=True,
            with_forces=list(self.model.predict_with_forces),
        )

    def get_prediction(self):
        return self.model.hs[self.model.l_last_layer].clone()

    def setup_learn(self, x, y):
        if self.model.is_reset_hs_before_learn:
            self.model.reset_hs()
        self.model.hs[self.model.l_first_layer].copy_(x.to(self.device))
        clamp_targets = self.model.get_clamp_targets(targets=y.to(self.device))
        self.model.hs[self.model.l_last_layer].copy_(clamp_targets)
        if self.model.is_adaptive_hs_lr:
            self.model.hs_lr = self.model.adaptive_hs_lr_scheduler.reset()

    def learn_step(self):
        self.model.update_hs_xs_vs_gs_es()
        self.model.update_es_hs(
            is_include_last_layer=False,
            with_forces=["f", "b"],
        )

    def update_weights(self):
        for _ in range(self.model.num_update_ws_iterations):
            self.model.update_ws()

    def predict_no_capture(self, x):
        return self.model.predict(x.to(self.device))

    def learn_no_capture(self, x, y):
        self.model.learn(x.to(self.device), y.to(self.device))

    def mse(self, a, b):
        return float(torch.mean((a - b) ** 2).item())

    def state_dict(self):
        return {}


# ══════════════════════════════════════════════════════════
#  状态记录器（通用，通过 adapter 工作）
# ══════════════════════════════════════════════════════════

class StateRecorder:
    def __init__(self):
        self.snapshots = []  # list of (xs, vs, label)

    @torch.no_grad()
    def capture(self, adapter, label: str = "", sample_idx: int = 0):
        xs, vs = adapter.get_xs_vs(sample_idx)
        self.snapshots.append((xs, vs, label))


# ══════════════════════════════════════════════════════════
#  绘图（和原来一样，只需要 xs, vs, dims）
# ══════════════════════════════════════════════════════════

def _node_positions(dims):
    num_layers = len(dims)
    layer_gap = 4.0
    node_gap = 1.2
    pos = {}
    for l in range(num_layers):
        n = dims[l]
        cx = l * layer_gap
        total_h = (n - 1) * node_gap
        top = total_h / 2.0
        for d in range(n):
            pos[(l, d)] = (cx, top - d * node_gap)
    return pos, layer_gap, node_gap


def _parse_phase(label: str):
    low = label.lower()
    if "predict" in low:
        return "predict"
    elif "learn" in low:
        return "learn"
    elif "weight update" in low:
        return "update"
    return "neutral"


def draw_snapshot(xs, vs, dims, title="", max_error_for_color=1.5):
    num_layers = len(dims)
    max_dim = max(dims)
    pos, layer_gap, node_gap = _node_positions(dims)

    fig_w = max(num_layers * 3.5, 9)
    fig_h = max(max_dim * 1.1 + 2.5, 5.5)
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = fig.add_gridspec(2, 1, height_ratios=[5, 1], hspace=0.25)
    ax = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])

    err_scale = 5
    ball_size = 30
    norm = mcolors.Normalize(vmin=0, vmax=max_error_for_color)

    phase = _parse_phase(title)
    phase_colors = {
        "predict": CLR_PREDICT, "learn": CLR_LEARN,
        "update": CLR_UPDATE, "neutral": "#f8f9fa",
    }
    ax.set_facecolor((*mcolors.to_rgb(phase_colors[phase]), 0.35))

    for l in range(num_layers - 1):
        for d_src in range(dims[l]):
            sx, sy = pos[(l, d_src)]
            for d_dst in range(dims[l + 1]):
                dx, dy = pos[(l + 1, d_dst)]
                ax.plot([sx, dx], [sy, dy], color="#cccccc", linewidth=0.4,
                        zorder=1, alpha=0.6)

    for l in range(num_layers):
        for d in range(dims[l]):
            cx, cy = pos[(l, d)]
            if l == 0:
                ax.scatter(cx, cy, s=ball_size, c=[CLR_X], zorder=5,
                           edgecolors="white", linewidths=0.5)
            else:
                err = abs(float(xs[l][d]) - float(vs[l][d]))
                half = err * err_scale / 2.0
                ec = ERROR_CMAP(norm(err))
                x_px = cx - half
                v_px = cx + half
                ax.plot([x_px, v_px], [cy, cy], color=ec, linewidth=2.5,
                        zorder=3, solid_capstyle="round", alpha=0.85)
                ax.scatter(x_px, cy, s=ball_size, c=[CLR_X], zorder=5,
                           edgecolors="white", linewidths=0.5)
                ax.scatter(v_px, cy, s=ball_size, facecolors="none",
                           edgecolors=CLR_V, linewidths=1.2, zorder=5)

    for l in range(num_layers):
        cx = l * layer_gap
        name = "input" if l == 0 else ("output" if l == num_layers - 1 else "hidden")
        bottom_y = -(max_dim - 1) * node_gap / 2.0 - 1.0
        ax.text(cx, bottom_y, f"L{l}  {name}\n({dims[l]}d)",
                ha="center", va="top", fontsize=7.5,
                fontweight="semibold", color="#444",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd",
                          alpha=0.7, lw=0.5))

    phase_label = {"predict": "PREDICT", "learn": "LEARN",
                   "update": "W UPDATE", "neutral": ""}
    if phase_label[phase]:
        ax.text(0.01, 0.98, phase_label[phase], transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top", ha="left",
                color="white",
                bbox=dict(boxstyle="round,pad=0.3",
                          fc=mcolors.to_hex(phase_colors[phase]),
                          ec="none", alpha=0.9))

    pad = 1.5
    x_max = (num_layers - 1) * layer_gap
    y_ext = (max_dim - 1) * node_gap / 2.0
    ax.set_xlim(-pad, x_max + pad)
    ax.set_ylim(-y_ext - 1.8, y_ext + pad)
    ax.set_aspect("equal")
    ax.axis("off")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLR_X,
               markersize=7, label="State $x$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor=CLR_V, markeredgewidth=1.2, markersize=7,
               label="Prediction $v$"),
        Line2D([0], [0], color=ERROR_CMAP(0.1), linewidth=2.5, label="$|x{-}v|$ small"),
        Line2D([0], [0], color=ERROR_CMAP(0.9), linewidth=2.5, label="$|x{-}v|$ large"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=7,
              framealpha=0.85, edgecolor="#ccc", fancybox=True)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12, color="#333")

    # per-layer 误差热力条
    layer_errors = []
    for l in range(num_layers):
        if l == 0:
            layer_errors.append(0.0)
        else:
            layer_errors.append(float(np.mean((xs[l] - vs[l]) ** 2)))
    err_matrix = np.array(layer_errors).reshape(1, -1)
    sns.heatmap(err_matrix, ax=ax_bar, cmap="YlOrRd", vmin=0,
                vmax=max_error_for_color,
                annot=True, fmt=".3f", annot_kws={"fontsize": 7},
                cbar=True, cbar_kws={"shrink": 0.8, "label": "MSE per layer"},
                xticklabels=[f"L{l}" for l in range(num_layers)],
                yticklabels=["error"], linewidths=1, linecolor="white")
    ax_bar.set_title("Per-layer  $\\mathrm{MSE}(x_l, v_l)$",
                     fontsize=8, fontweight="bold", color="#555")
    ax_bar.tick_params(labelsize=7)

    fig.tight_layout()
    return fig


def fig_to_rgb(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf.reshape(h, w, 4)[:, :, :3]


def compose_gif(snapshots, dims, output_path="pcn_train.gif", fps=4,
                max_error_for_color=1.5):
    frames = []
    for xs, vs, label in tqdm(snapshots, desc="Rendering"):
        fig = draw_snapshot(xs, vs, dims, title=label,
                            max_error_for_color=max_error_for_color)
        frames.append(fig_to_rgb(fig))
        plt.close(fig)
    imageio.mimsave(output_path, frames, fps=fps, loop=0)
    print(f"Saved {len(frames)} frames -> {output_path}")


# ══════════════════════════════════════════════════════════
#  模型构建工厂
# ══════════════════════════════════════════════════════════

def build_pcn_model(args, device, input_dim, output_dim):
    from PCN import PCN
    hidden = args.dims[1:-1] if len(args.dims) > 2 else [16]
    dims = [input_dim, *hidden, output_dim]
    model = PCN(
        dims=dims,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        x_lr=args.x_lr,
        w_lr=args.w_lr,
        num_inference_iterations=args.num_inference_iterations,
    )
    return PCNAdapter(model), dims


def build_threeq_model(args, device, input_dim, output_dim):
    sys.path.insert(0, str(
        __import__("pathlib").Path(__file__).resolve().parents[2] / "predictive_dendrite"
    ))
    from predictive_dendrite.models import ThreeQV4Model

    hidden = args.dims[1:-1] if len(args.dims) > 2 else [16]
    assert len(hidden) >= 1, "ThreeQ requires at least 1 hidden layer"
    hidden_size = hidden[0]
    num_hidden = len(hidden)
    dims = [input_dim, *hidden, output_dim]

    model = ThreeQV4Model(
        batch_size=args.batch_size,
        inputs_size=input_dim,
        targets_size=output_dim,
        num_hidden_layers=num_hidden,
        hidden_layer_size=hidden_size,
        ws_lr=args.w_lr,
        device=torch.device(device),
        num_inference_iterations=args.num_inference_iterations,
        hs_lr=args.x_lr,
    )
    return ThreeQAdapter(model), dims


# ══════════════════════════════════════════════════════════
#  通用训练循环
# ══════════════════════════════════════════════════════════

@torch.no_grad()
def train_with_vis(args):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")

    from PCN import build_california_housing_datasets, build_linear_datasets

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
        )

    # 构建模型
    if args.model == "pcn":
        adapter, dims = build_pcn_model(args, device, input_dim, output_dim)
    else:
        adapter, dims = build_threeq_model(args, device, input_dim, output_dim)
    print(f"Model: {args.model}, dims: {dims}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    recorder = StateRecorder()
    n_iters = adapter.num_inference_iterations
    cap_every = args.capture_every_iter
    cap_batch = args.capture_every_batch

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        train_loss = 0.0
        total = 0
        for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)):
            x = x.to(device)
            y = y.to(device)

            if batch_idx % cap_batch != 0:
                pred = adapter.predict_no_capture(x)
                adapter.learn_no_capture(x, y)
            else:
                batch_tag = f"E{epoch} B{batch_idx}"

                # ── Predict ──
                adapter.setup_predict(x)
                recorder.capture(adapter, label=f"{batch_tag} | predict init")

                for it in range(n_iters):
                    adapter.predict_step()
                    if it % cap_every == 0 or it == n_iters - 1:
                        recorder.capture(adapter, label=f"{batch_tag} | predict iter {it}")

                pred = adapter.get_prediction()

                # ── Learn ──
                adapter.setup_learn(x, y)
                recorder.capture(adapter, label=f"{batch_tag} | learn init")

                for it in range(n_iters):
                    adapter.learn_step()
                    if it % cap_every == 0 or it == n_iters - 1:
                        recorder.capture(adapter, label=f"{batch_tag} | learn iter {it}")

                # ── Weight update ──
                adapter.update_weights()
                recorder.capture(adapter, label=f"{batch_tag} | after weight update")

            train_loss += adapter.mse(pred, y)
            total += 1

        train_loss /= total

        val_loss = 0.0
        val_total = 0
        for vx, vy in test_loader:
            vx = vx.to(device)
            vy = vy.to(device)
            vp = adapter.predict_no_capture(vx)
            val_loss += adapter.mse(vp, vy)
            val_total += 1
        val_loss /= val_total

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    print(f"\nCaptured {len(recorder.snapshots)} snapshots, composing GIF...")
    compose_gif(recorder.snapshots, dims, args.output, fps=args.fps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCN/ThreeQ training — Seaborn visualization.")
    parser.add_argument("--model", type=str, default="pcn", choices=["pcn", "threeq"],
                        help="Model type: 'pcn' or 'threeq'")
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
    parser.add_argument("--dataset", type=str, default="housing",
                        choices=["housing", "linear"])
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--capture_every_iter", type=int, default=10)
    parser.add_argument("--capture_every_batch", type=int, default=5)
    parser.add_argument("--output", type=str, default="pcn_train.gif")
    parser.add_argument("--fps", type=int, default=4)
    args = parser.parse_args()

    train_with_vis(args)
