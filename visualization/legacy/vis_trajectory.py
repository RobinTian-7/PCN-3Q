"""
PCN / ThreeQ 通用可视化 —— Hidden Layer x 轨迹（PCA 降维到 2D）

对每个 captured batch，画出 hidden layer 的 x 在 inference 迭代中的 2D 轨迹：
  - predict 阶段：蓝色轨迹（从零开始，自由演化）
  - learn 阶段：橙色轨迹（input+target 夹住，中间层演化）
  - 起点 ●，终点 ★

支持 PCN 和 ThreeQV4Model，通过 --model 参数选择。

用法：
    python vis_trajectory.py --model pcn --dataset linear --dims 2 8 2 --epochs 1 ...
    python vis_trajectory.py --model threeq --dataset housing --epochs 1 ...
"""

import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
import imageio
from torch.utils.data import DataLoader
from tqdm import tqdm

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)


# ══════════════════════════════════════════════════════════
#  模型适配器：统一 PCN 和 ThreeQ 的接口
# ══════════════════════════════════════════════════════════

class PCNAdapter:
    """把 PCN 包装成统一接口。"""

    def __init__(self, model):
        self.model = model

    @property
    def hidden_layers(self):
        """返回 hidden layer 的 index 列表（不含 input/output）。"""
        return list(range(1, self.model.num_layers - 1))

    @property
    def device(self):
        return self.model.device

    def get_hidden_x(self, layer_idx, sample_idx=0):
        return self.model.xs[layer_idx][sample_idx].detach().cpu().numpy().copy()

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

    @property
    def num_inference_iterations(self):
        return self.model.num_inference_iterations

    def predict_no_capture(self, x):
        return self.model.predict(x)

    def learn_no_capture(self, x, y):
        self.model.learn(x, y)

    def mse(self, a, b):
        return self.model.mse(a, b)


class ThreeQAdapter:
    """把 ThreeQV4Model 包装成统一接口。"""

    def __init__(self, model):
        self.model = model

    @property
    def hidden_layers(self):
        return list(range(self.model.l_first_hidden_layer,
                          self.model.l_last_hidden_layer + 1))

    @property
    def device(self):
        return self.model.device

    def get_hidden_x(self, layer_idx, sample_idx=0):
        return self.model.xs[layer_idx][sample_idx].detach().cpu().numpy().copy()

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

    @property
    def num_inference_iterations(self):
        return self.model.num_inference_iterations

    def predict_no_capture(self, x):
        return self.model.predict(x.to(self.device))

    def learn_no_capture(self, x, y):
        self.model.learn(x.to(self.device), y.to(self.device))

    def mse(self, a, b):
        return float(torch.mean((a - b) ** 2).item())


# ══════════════════════════════════════════════════════════
#  轨迹记录
# ══════════════════════════════════════════════════════════

class TrajectoryRecorder:
    """记录 hidden layer x 的 inference 轨迹。"""

    def __init__(self):
        # 每个元素: {
        #   "label": str,
        #   "predict": {layer_idx: np.array(n_steps, dim)},
        #   "learn":   {layer_idx: np.array(n_steps, dim)},
        # }
        self.batches = []

    def record_batch(self, adapter, x, y, batch_tag, cap_every):
        n_iters = adapter.num_inference_iterations
        hidden_ls = adapter.hidden_layers
        record = {"label": batch_tag, "predict": {}, "learn": {}}

        for l in hidden_ls:
            record["predict"][l] = []
            record["learn"][l] = []

        # ── predict ──
        adapter.setup_predict(x)
        for l in hidden_ls:
            record["predict"][l].append(adapter.get_hidden_x(l))

        for it in range(n_iters):
            adapter.predict_step()
            if it % cap_every == 0 or it == n_iters - 1:
                for l in hidden_ls:
                    record["predict"][l].append(adapter.get_hidden_x(l))

        pred = adapter.get_prediction()

        # ── learn ──
        adapter.setup_learn(x, y)
        for l in hidden_ls:
            record["learn"][l].append(adapter.get_hidden_x(l))

        for it in range(n_iters):
            adapter.learn_step()
            if it % cap_every == 0 or it == n_iters - 1:
                for l in hidden_ls:
                    record["learn"][l].append(adapter.get_hidden_x(l))

        adapter.update_weights()

        # list -> np.array
        for phase in ["predict", "learn"]:
            for l in hidden_ls:
                record[phase][l] = np.array(record[phase][l])

        self.batches.append(record)
        return pred


# ══════════════════════════════════════════════════════════
#  绘图
# ══════════════════════════════════════════════════════════

def draw_trajectory_frame(record, pca_dict, all_ranges, frame_title=""):
    """
    为一个 batch 画一帧：每个 hidden layer 一个子图，
    predict 蓝轨迹 + learn 橙轨迹。
    """
    hidden_ls = sorted(record["predict"].keys())
    n_hidden = len(hidden_ls)

    fig, axes = plt.subplots(1, n_hidden, figsize=(5 * n_hidden, 5), squeeze=False)
    axes = axes[0]

    pal = sns.color_palette("muted")
    clr_predict = pal[0]   # 蓝
    clr_learn = pal[1]     # 橙

    for idx, l in enumerate(hidden_ls):
        ax = axes[idx]
        pca = pca_dict[l]
        rng = all_ranges[l]

        for phase, color, phase_name in [
            ("predict", clr_predict, "predict"),
            ("learn", clr_learn, "learn"),
        ]:
            traj = record[phase][l]  # (n_steps, dim)
            proj = pca.transform(traj)  # (n_steps, 2)

            # 轨迹线
            ax.plot(proj[:, 0], proj[:, 1], color=color, linewidth=1.5,
                    alpha=0.7, zorder=3, label=phase_name)

            # 箭头方向
            n = len(proj)
            for i in range(n - 1):
                ax.annotate("", xy=proj[i + 1], xytext=proj[i],
                            arrowprops=dict(arrowstyle="-|>", color=color,
                                            lw=1.0, mutation_scale=8),
                            zorder=4)

            # 起点 ●
            ax.scatter(proj[0, 0], proj[0, 1], color=color, s=60, zorder=5,
                       edgecolors="white", linewidths=0.8)
            # 终点 ★
            ax.scatter(proj[-1, 0], proj[-1, 1], color=color, s=120, zorder=5,
                       marker="*", edgecolors="white", linewidths=0.5)

        ax.set_xlim(rng[0], rng[1])
        ax.set_ylim(rng[2], rng[3])
        ax.set_xlabel("PC1", fontsize=9)
        ax.set_ylabel("PC2", fontsize=9)
        ax.set_title(f"Hidden Layer {l}  (dim={len(traj[0])})",
                     fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.8)
        ax.set_aspect("equal")
        sns.despine(ax=ax)

    fig.suptitle(frame_title, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def fig_to_rgb(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf.reshape(h, w, 4)[:, :, :3]


def compose_gif(recorder, output_path="pcn_trajectory.gif", fps=2):
    if not recorder.batches:
        print("No batches recorded.")
        return

    hidden_ls = sorted(recorder.batches[0]["predict"].keys())

    # ── 全局 PCA：在所有 batch 所有 phase 的数据上拟合 ──
    pca_dict = {}
    all_ranges = {}
    for l in hidden_ls:
        all_points = []
        for rec in recorder.batches:
            all_points.append(rec["predict"][l])
            all_points.append(rec["learn"][l])
        all_points = np.concatenate(all_points, axis=0)

        dim = all_points.shape[1]
        if dim >= 2:
            pca = PCA(n_components=2)
            pca.fit(all_points)
            projected = pca.transform(all_points)
        else:
            # dim=1，补零做第二维
            pca = None
            projected = np.column_stack([all_points[:, 0],
                                         np.zeros(len(all_points))])

        pad = max((projected[:, 0].max() - projected[:, 0].min()) * 0.15, 0.5)
        x_min, x_max = projected[:, 0].min() - pad, projected[:, 0].max() + pad
        y_min, y_max = projected[:, 1].min() - pad, projected[:, 1].max() + pad
        all_ranges[l] = (x_min, x_max, y_min, y_max)

        if pca is None:
            # 伪 PCA for dim=1
            class FakePCA:
                def transform(self, x):
                    return np.column_stack([x[:, 0], np.zeros(len(x))])
            pca = FakePCA()
        pca_dict[l] = pca

    # ── 逐 batch 渲染 ──
    frames = []
    for i, rec in enumerate(tqdm(recorder.batches, desc="Rendering")):
        fig = draw_trajectory_frame(rec, pca_dict, all_ranges,
                                    frame_title=rec["label"])
        frames.append(fig_to_rgb(fig))
        plt.close(fig)

    imageio.mimsave(output_path, frames, fps=fps, loop=0)
    print(f"Saved {len(frames)} frames -> {output_path}")


# ══════════════════════════════════════════════════════════
#  训练主循环
# ══════════════════════════════════════════════════════════

@torch.no_grad()
def train_with_vis(args):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")

    from PCN import PCN, build_california_housing_datasets, build_linear_datasets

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
    adapter = PCNAdapter(model)
    recorder = TrajectoryRecorder()
    cap_batch = args.capture_every_batch
    cap_iter = args.capture_every_iter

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
                batch_tag = f"Epoch {epoch}  Batch {batch_idx}"
                pred = recorder.record_batch(adapter, x, y, batch_tag, cap_iter)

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

        print(f"Epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    print(f"\nRecorded {len(recorder.batches)} batch trajectories, composing GIF...")
    compose_gif(recorder, args.output, fps=args.fps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCN/ThreeQ hidden-layer trajectory visualization.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train_data_size", type=int, default=500)
    parser.add_argument("--test_data_size", type=int, default=100)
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
    parser.add_argument("--capture_every_iter", type=int, default=5,
                        help="Every N inference iters, record one point on trajectory")
    parser.add_argument("--capture_every_batch", type=int, default=5,
                        help="Every N batches, record trajectory")
    parser.add_argument("--output", type=str, default="pcn_trajectory.gif")
    parser.add_argument("--fps", type=int, default=2)
    args = parser.parse_args()

    train_with_vis(args)
