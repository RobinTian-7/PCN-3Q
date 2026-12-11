import argparse
import torch
import torch.nn as nn
import numpy as np
import os
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import sys

# ThreeQ 模型代码在仓库的 threeq/ 目录
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "threeq"))

try:
    from ThreeQ_predictive_demo import (
        ThreeQPredictiveDemo as SharedThreeQPredictiveDemo,
        build_california_housing_datasets as shared_build_california_housing_datasets,
        run_demo as shared_run_demo,
    )
except Exception:
    SharedThreeQPredictiveDemo = None
    shared_build_california_housing_datasets = None
    shared_run_demo = None

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "data" / "mplconfig"))


def gate(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).to(x.dtype)


def get_dw(pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    # Same local rule used by predictive_dendrite: batch outer-product sum.
    return torch.bmm(pre.unsqueeze(2), post.unsqueeze(1)).sum(dim=0).t()


class ThreeQPredictiveDemo(nn.Module):
    """
    A compact, standalone ThreeQ demo aligned with predictive_dendrite/legacy/core.py.
    Key flow:
      - update_vs() -> update_xs() for relaxation
      - update_ws() with local rules
      - predict(): free phase
      - learn(): clamped phase
    """

    def __init__(
        self,
        dims,
        *,
        batch_size=1,
        device="cpu",
        seed=43,
        ws_lr=0.01,
        vf_coeff=0.5,
        is_apply_v_coeff_on_e=True,
        num_inference_iterations=100,
        num_predict_iterations=1,
        num_learn_iterations=1,
        num_update_ws_iterations_in_predict_iterations=0,
        num_update_ws_iterations_in_learn_iterations=1,
        is_x_gated_by_u=True,
        is_v_gated_by_v=False,
        is_post_gated_by_post_x=True,
        is_post_v_gated_by_post_v=False,
        is_post_gated_by_post_v=False,
        e_come_from="x",
        update_xs_scheme="async",
        is_update_u_gated_by_its_initial_value_when_learn=False,
        update_u_with="mean",
        increment_when_update_u_with_increment=0.1,
    ):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims must be at least [input_dim, output_dim].")
        self.dims = [int(d) for d in dims]
        self.num_layers = len(self.dims)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.ws_lr = float(ws_lr)

        self.vf_coeff = float(vf_coeff)
        self.vb_coeff = 1.0 - self.vf_coeff
        self.is_apply_v_coeff_on_e = bool(is_apply_v_coeff_on_e)

        self.num_inference_iterations = int(num_inference_iterations)
        self.num_predict_iterations = int(num_predict_iterations)
        self.num_learn_iterations = int(num_learn_iterations)
        self.num_update_ws_iterations_in_predict_iterations = int(
            num_update_ws_iterations_in_predict_iterations
        )
        self.num_update_ws_iterations_in_learn_iterations = int(
            num_update_ws_iterations_in_learn_iterations
        )

        self.is_x_gated_by_u = bool(is_x_gated_by_u)
        self.is_v_gated_by_v = bool(is_v_gated_by_v)
        self.is_post_gated_by_post_x = bool(is_post_gated_by_post_x)
        self.is_post_v_gated_by_post_v = bool(is_post_v_gated_by_post_v)
        self.is_post_gated_by_post_v = bool(is_post_gated_by_post_v)
        if e_come_from not in ["x", "u"]:
            raise ValueError("e_come_from must be 'x' or 'u'.")
        self.e_come_from = e_come_from
        if update_xs_scheme not in ["all_at_once", "one_by_one"]:
            raise ValueError("update_xs_scheme must be 'all_at_once' or 'one_by_one'.")
        self.update_xs_scheme = update_xs_scheme
        self.is_update_u_gated_by_its_initial_value_when_learn = bool(
            is_update_u_gated_by_its_initial_value_when_learn
        )
        if update_u_with not in ["mean", "increment"]:
            raise ValueError("update_u_with must be 'mean' or 'increment'.")
        self.update_u_with = update_u_with
        self.increment_when_update_u_with_increment = float(
            increment_when_update_u_with_increment
        )

        torch.manual_seed(seed)

        self.forward_layers = nn.ModuleList(
            [nn.Linear(self.dims[l], self.dims[l + 1], bias=False) for l in range(self.num_layers - 1)]
        )
        self.backward_layers = nn.ModuleList(
            [nn.Linear(self.dims[l + 1], self.dims[l], bias=False) for l in range(self.num_layers - 1)]
        )
        self.to(self.device)

        self.xs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.us = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vfs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vbs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.efs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.ebs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]

    def _ensure_batch(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return x

    def _ensure_capacity(self, batch_size: int):
        if batch_size == self.batch_size:
            return
        self.batch_size = batch_size
        self.xs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.us = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vfs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vbs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.efs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.ebs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]

    def get_ls(self, is_include_last_layer: bool, is_include_first_layer: bool):
        ls = list(range(1, self.num_layers - 1))
        if is_include_last_layer:
            ls.append(self.num_layers - 1)
        if is_include_first_layer:
            ls.append(0)
        return sorted(ls)

    @torch.no_grad()
    def reset_us_xs(self):
        for l in range(self.num_layers):
            self.us[l].zero_()
            self.xs[l].zero_()

    @torch.no_grad()
    def update_vs(self, forward_ls=None, backward_ls=None):
        if forward_ls is None:
            forward_ls = range(0, self.num_layers - 1)
        for l in forward_ls:
            if not (0 <= l < self.num_layers - 1):
                continue
            self.vfs[l + 1] = self.forward_layers[l](self.xs[l])
            if (l != self.num_layers - 2) and self.is_v_gated_by_v:
                self.vfs[l + 1] *= gate(self.vfs[l + 1])

        if backward_ls is None:
            backward_ls = range(self.num_layers - 1, 0, -1)
        for l in backward_ls:
            if not (1 <= l < self.num_layers):
                continue
            self.vbs[l - 1] = self.backward_layers[l - 1](self.xs[l])
            if (l != 1) and self.is_v_gated_by_v:
                self.vbs[l - 1] *= gate(self.vbs[l - 1])

    @torch.no_grad()
    def update_x(
        self,
        l: int,
        from_vs=("f", "b"),
        is_x_gated_by_u=False,
        is_update_u_gated_by_its_initial_value=False,
    ):
        vf = self.vfs[l]
        vb = self.vbs[l]
        u = self.us[l]

        if self.update_u_with == "mean":
            values = []
            coeffs = []
            if "f" in from_vs:
                values.append(vf * self.vf_coeff)
                coeffs.append(self.vf_coeff)
            if "b" in from_vs:
                values.append(vb * self.vb_coeff)
                coeffs.append(self.vb_coeff)
            new_u = sum(values) / sum(coeffs)
            if is_update_u_gated_by_its_initial_value:
                is_active = gate(u)
                new_u = new_u * is_active + u * (1.0 - is_active)
        else:
            ef = self.vf_coeff * (u - vf)
            eb = self.vb_coeff * (u - vb)
            new_u = u + self.increment_when_update_u_with_increment * (
                (-ef if "f" in from_vs else 0.0)
                - (gate(u) * eb if "b" in from_vs else 0.0)
            )

        self.us[l] = new_u
        self.xs[l] = self.us[l]
        if is_x_gated_by_u:
            self.xs[l] *= gate(self.us[l])

    @torch.no_grad()
    def update_xs(self, is_include_last_layer=True, is_include_first_layer=False, ls=None, **kwargs):
        if ls is None:
            ls = self.get_ls(
                is_include_last_layer=is_include_last_layer,
                is_include_first_layer=is_include_first_layer,
            )
        for l in ls:
            update_x_kwargs = dict(kwargs)
            if l == self.num_layers - 1:
                update_x_kwargs["from_vs"] = ("f",)
            elif l == 0:
                update_x_kwargs["from_vs"] = ("b",)
            else:
                update_x_kwargs["from_vs"] = ("f", "b")
                update_x_kwargs["is_x_gated_by_u"] = self.is_x_gated_by_u
            self.update_x(l=l, **update_x_kwargs)

    @torch.no_grad()
    def _update_w(self, w: torch.Tensor, pre: torch.Tensor, post: torch.Tensor, w_lr: float):
        dw = get_dw(pre, post)
        w.add_(dw * w_lr)
        return dw

    @torch.no_grad()
    def update_ws(self):
        for l in range(self.num_layers - 1):
            w = self.forward_layers[l].weight.data
            pre = self.xs[l]
            post_u = self.us[l + 1]
            post_x = self.xs[l + 1]
            post_v = self.vfs[l + 1]
            if (l != self.num_layers - 2) and self.is_post_v_gated_by_post_v:
                post_v = post_v * gate(post_v)

            ef = (post_x - post_v) if self.e_come_from == "x" else (post_u - post_v)
            if self.is_apply_v_coeff_on_e:
                ef = ef * 2.0 * self.vf_coeff
            self.efs[l + 1] = ef
            post = ef

            if l != self.num_layers - 2:
                if self.is_post_gated_by_post_x:
                    post = post * gate(post_x)
                if self.is_post_gated_by_post_v:
                    post = post * gate(post_v)

            self._update_w(w=w, pre=pre, post=post, w_lr=self.ws_lr)

        for l in range(1, self.num_layers):
            w = self.backward_layers[l - 1].weight.data
            pre = self.xs[l]
            post_u = self.us[l - 1]
            post_x = self.xs[l - 1]
            post_v = self.vbs[l - 1]
            if (l != 1) and self.is_post_v_gated_by_post_v:
                post_v = post_v * gate(post_v)

            eb = (post_x - post_v) if self.e_come_from == "x" else (post_u - post_v)
            if self.is_apply_v_coeff_on_e:
                eb = eb * 2.0 * self.vb_coeff
            self.ebs[l - 1] = eb
            post = eb

            if l != 1:
                if self.is_post_gated_by_post_x:
                    post = post * gate(post_x)
                if self.is_post_gated_by_post_v:
                    post = post * gate(post_v)

            self._update_w(w=w, pre=pre, post=post, w_lr=self.ws_lr)

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self._ensure_batch(inputs)
        self._ensure_capacity(inputs.size(0))
        self.reset_us_xs()
        self.xs[0].copy_(inputs)

        for _ in range(self.num_predict_iterations):
            for _ in range(self.num_inference_iterations):
                if self.update_xs_scheme == "all_at_once":
                    self.update_vs()
                    self.update_xs(is_include_last_layer=True)
                else:
                    for l in self.get_ls(is_include_first_layer=False, is_include_last_layer=True):
                        self.update_vs(forward_ls=[l - 1], backward_ls=[l + 1])
                        self.update_xs(ls=[l])
            for _ in range(self.num_update_ws_iterations_in_predict_iterations):
                self.update_ws()

        return self.xs[-1].clone()

    @torch.no_grad()
    def learn(self, inputs: torch.Tensor, targets: torch.Tensor):
        inputs = self._ensure_batch(inputs)
        targets = self._ensure_batch(targets)
        self._ensure_capacity(inputs.size(0))
        self.xs[0].copy_(inputs)
        self.xs[-1].copy_(targets)

        for _ in range(self.num_learn_iterations):
            for _ in range(self.num_inference_iterations):
                if self.update_xs_scheme == "all_at_once":
                    self.update_vs()
                    self.update_xs(
                        is_include_last_layer=False,
                        is_update_u_gated_by_its_initial_value=self.is_update_u_gated_by_its_initial_value_when_learn,
                    )
                else:
                    for l in self.get_ls(is_include_first_layer=False, is_include_last_layer=False):
                        self.update_vs(forward_ls=[l - 1], backward_ls=[l + 1])
                        self.update_xs(
                            ls=[l],
                            is_update_u_gated_by_its_initial_value=self.is_update_u_gated_by_its_initial_value_when_learn,
                        )
            for _ in range(self.num_update_ws_iterations_in_learn_iterations):
                self.update_ws()

    @torch.no_grad()
    def mse(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.mean((a - b) ** 2).item())

    @torch.no_grad()
    def _mse_per_sample(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Returns shape [batch_size]
        return torch.mean((a - b) ** 2, dim=1)

    @torch.no_grad()
    def energy_per_sample(self) -> torch.Tensor:
        # Per-sample energy in the current model state.
        e = torch.zeros(self.batch_size, device=self.device)
        # Exclude x[0]-vf[0]
        for i in range(1, self.num_layers):
            e = e + self._mse_per_sample(self.xs[i], self.vfs[i])
        # Exclude x[-1]-vb[-1]
        for i in range(0, self.num_layers - 1):
            e = e + self._mse_per_sample(self.xs[i], self.vbs[i])
        return e

    @torch.no_grad()
    def energy(self) -> float:
        # Batch scalar energy: mean over per-sample energies.
        return float(self.energy_per_sample().mean().item())
    
    @torch.no_grad()
    def print_weights(self):
        norms_2 = []
        for i in range(self.num_layers - 1):
            wf = self.forward_layers[i].weight.detach()
            wb = self.backward_layers[i].weight.detach()

            C = wf @ wb
            I = torch.eye(C.size(0), C.size(1), device=C.device, dtype=C.dtype)

            norms_2.append(torch.linalg.matrix_norm((C - I).float().cpu(), ord=2).item())

        print(f"||C-I||_2: {norms_2}")

    def print_state(self):
        for i in range(self.num_layers):
            print(f"xs[{i}]: {self.xs[i].detach().cpu().numpy()}, vs[{i}]: {self.vfs[i].detach().cpu().numpy()}, vb[{i}]: {self.vbs[i].detach().cpu().numpy()}")


def _tensor_mean_scalar(t: torch.Tensor) -> float:
    return float(t.detach().float().mean().cpu().item())


@torch.no_grad()
def _tensor_l2_distance_scalar(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a - b).detach().float().reshape(-1)
    return float(torch.linalg.vector_norm(diff, ord=2).cpu().item())


@torch.no_grad()
def _capture_layer_triplet(model: ThreeQPredictiveDemo, layer_idx: int):
    model.update_vs()
    return {
        "vf": _tensor_mean_scalar(model.vfs[layer_idx]),
        "x": _tensor_mean_scalar(model.xs[layer_idx]),
        "vb": _tensor_mean_scalar(model.vbs[layer_idx]),
    }


@torch.no_grad()
def _weight_pair_stats(model: ThreeQPredictiveDemo, weight_idx: int):
    wf = model.forward_layers[weight_idx].weight.detach()
    wb = model.backward_layers[weight_idx].weight.detach()
    prod = wf @ wb
    ident = torch.eye(prod.size(0), prod.size(1), device=prod.device, dtype=prod.dtype)
    to_identity = float(torch.linalg.matrix_norm((prod - ident).float().cpu(), ord=2).item())
    prod_mean = float(prod.float().mean().cpu().item())
    return {"prod_mean": prod_mean, "to_identity": to_identity}


@torch.no_grad()
def _all_weight_pair_stats(model: ThreeQPredictiveDemo):
    stats = []
    for weight_idx in range(model.num_layers - 1):
        stats.append(_weight_pair_stats(model, weight_idx))
    return stats


@torch.no_grad()
def _capture_phase_stats(model: ThreeQPredictiveDemo, layer_idx: int, weight_idx: int):
    model.update_vs()
    layer_stats = {
        "vf": _tensor_mean_scalar(model.vfs[layer_idx]),
        "x": _tensor_mean_scalar(model.xs[layer_idx]),
        "vb": _tensor_mean_scalar(model.vbs[layer_idx]),
        "l2_vf_x": _tensor_l2_distance_scalar(model.vfs[layer_idx], model.xs[layer_idx]),
        "l2_vb_x": _tensor_l2_distance_scalar(model.vbs[layer_idx], model.xs[layer_idx]),
    }
    weight_stats = _weight_pair_stats(model, weight_idx)
    all_weight_stats = _all_weight_pair_stats(model)
    return {
        **layer_stats,
        "energy": float(model.energy()),
        "wprod_mean": weight_stats["prod_mean"],
        "wprod_to_identity": weight_stats["to_identity"],
        "wprod_all_to_identity": [s["to_identity"] for s in all_weight_stats],
        "wprod_all_mean": [s["prod_mean"] for s in all_weight_stats],
    }


def build_california_housing_datasets(train_size: int, test_size: int, seed: int, data_home=None):
    try:
        from sklearn.datasets import fetch_california_housing
    except ImportError as e:
        raise RuntimeError(
            "Missing dependency: scikit-learn is required for California Housing dataset."
        ) from e

    if data_home is None:
        repo_root = Path(__file__).resolve().parents[1]
        data_home = str(repo_root / "data" / "sklearn")

    X, y = fetch_california_housing(data_home=data_home, return_X_y=True, as_frame=False)
    y = y.reshape(-1, 1)

    total_size = train_size + test_size
    if total_size > len(X):
        raise ValueError(
            f"Requested train+test size={total_size}, but California Housing only has {len(X)} samples."
        )

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[:total_size]
    x_sel = X[idx]
    y_sel = y[idx]

    x_train = x_sel[:train_size]
    y_train = y_sel[:train_size]
    x_test = x_sel[train_size:]
    y_test = y_sel[train_size:]

    # Normalize by train statistics for stabler regression visualization.
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_std = x_train.std(axis=0, keepdims=True) + 1e-8
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True) + 1e-8

    x_train = (x_train - x_mean) / x_std
    y_train = (y_train - y_mean) / y_std
    x_test = (x_test - x_mean) / x_std
    y_test = (y_test - y_mean) / y_std

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    return train_dataset, test_dataset, x_train.shape[1], y_train.shape[1]


def save_layer_trends_plot(history, save_path, layer_idx: int, plot_mode: str = "full", x_label: str = "Step"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    steps = np.asarray(history["step"], dtype=int)

    if plot_mode == "energy":
        fig, ax = plt.subplots(1, 1, figsize=(9, 5))
        ax.plot(steps, history["learn_energy"], label="learn energy")
        ax.plot(steps, history["predict_energy"], label="predict energy")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Energy")
        ax.set_title("Energy trend")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
        return

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)

    axes[0, 0].plot(steps, history["learn_vf"], label=f"learn vf[{layer_idx}]")
    axes[0, 0].plot(steps, history["learn_x"], label=f"learn x[{layer_idx}]")
    axes[0, 0].plot(steps, history["learn_vb"], label=f"learn vb[{layer_idx}]")
    axes[0, 0].set_ylabel("Value (mean)")
    axes[0, 0].set_title("After learn: vf/x/vb")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(steps, history["predict_vf"], label=f"predict vf[{layer_idx}]")
    axes[0, 1].plot(steps, history["predict_x"], label=f"predict x[{layer_idx}]")
    axes[0, 1].plot(steps, history["predict_vb"], label=f"predict vb[{layer_idx}]")
    axes[0, 1].set_ylabel("Value (mean)")
    axes[0, 1].set_title("After predict: vf/x/vb")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(steps, history["learn_l2_vf_x"], label=f"learn ||vf[{layer_idx}] - x[{layer_idx}]||2")
    axes[1, 0].plot(steps, history["learn_l2_vb_x"], label=f"learn ||vb[{layer_idx}] - x[{layer_idx}]||2")
    axes[1, 0].set_ylabel("L2 Distance")
    axes[1, 0].set_title("After learn: Euclidean distance to x")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(steps, history["predict_l2_vf_x"], label=f"predict ||vf[{layer_idx}] - x[{layer_idx}]||2")
    axes[1, 1].plot(steps, history["predict_l2_vb_x"], label=f"predict ||vb[{layer_idx}] - x[{layer_idx}]||2")
    axes[1, 1].set_ylabel("L2 Distance")
    axes[1, 1].set_title("After predict: Euclidean distance to x")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    axes[2, 0].plot(steps, history["learn_energy"], label="learn energy")
    axes[2, 0].plot(steps, history["predict_energy"], label="predict energy")
    axes[2, 0].set_xlabel(x_label)
    axes[2, 0].set_ylabel("Energy")
    axes[2, 0].set_title("Energy trend")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(loc="best")

    if history["learn_wprod_to_identity_all"]:
        learn_all = np.asarray(history["learn_wprod_to_identity_all"], dtype=float)
        predict_all = np.asarray(history["predict_wprod_to_identity_all"], dtype=float)
        if learn_all.ndim == 2 and learn_all.shape[0] == len(steps):
            for w_idx in range(learn_all.shape[1]):
                axes[2, 1].plot(
                    steps,
                    learn_all[:, w_idx],
                    label=f"learn w{w_idx}",
                    linewidth=1.8,
                )
                axes[2, 1].plot(
                    steps,
                    predict_all[:, w_idx],
                    label=f"predict w{w_idx}",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.9,
                )
        else:
            axes[2, 1].plot(steps, history["learn_wprod_to_identity"], label="learn ||Wf@Wb-I||2")
            axes[2, 1].plot(steps, history["predict_wprod_to_identity"], label="predict ||Wf@Wb-I||2")
    else:
        axes[2, 1].plot(steps, history["learn_wprod_to_identity"], label="learn ||Wf@Wb-I||2")
        axes[2, 1].plot(steps, history["predict_wprod_to_identity"], label="predict ||Wf@Wb-I||2")
    axes[2, 1].set_xlabel(x_label)
    axes[2, 1].set_ylabel("Distance to I")
    axes[2, 1].set_title("Weight product trend by layer (toward I)")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_weight_alignment_plot(history, save_path, x_label: str = "Step"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    steps = np.asarray(history["step"], dtype=int)
    learn_all = np.asarray(history["learn_wprod_to_identity_all"], dtype=float)
    predict_all = np.asarray(history["predict_wprod_to_identity_all"], dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    if learn_all.ndim == 2 and learn_all.shape[0] == len(steps):
        for w_idx in range(learn_all.shape[1]):
            ax.plot(
                steps,
                learn_all[:, w_idx],
                label=f"learn w{w_idx}: ||Wf@Wb-I||2",
                linewidth=1.8,
            )
            ax.plot(
                steps,
                predict_all[:, w_idx],
                label=f"predict w{w_idx}: ||Wf@Wb-I||2",
                linestyle="--",
                linewidth=1.3,
                alpha=0.9,
            )
    else:
        ax.plot(steps, history["learn_wprod_to_identity"], label="learn ||Wf@Wb-I||2")
        ax.plot(steps, history["predict_wprod_to_identity"], label="predict ||Wf@Wb-I||2")

    ax.set_xlabel(x_label)
    ax.set_ylabel("Distance to I")
    ax.set_title("All Layers Weight Alignment Trend")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)



def run_demo(args):
    def _build_vector(values, expected_dim: int, default_fill: float, name: str, device: torch.device, batch_size: int):
        if values is None:
            return torch.full((batch_size, expected_dim), float(default_fill), device=device)
        if len(values) == expected_dim:
            one = torch.tensor([values], dtype=torch.float32, device=device)
            return one.repeat(batch_size, 1)
        if len(values) == 1:
            return torch.full((batch_size, expected_dim), float(values[0]), device=device)
        raise ValueError(
            f"--{name} 长度应为 1 或 {expected_dim}，但收到 {len(values)}。"
        )

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    model_cls = SharedThreeQPredictiveDemo or ThreeQPredictiveDemo
    dataset_builder = shared_build_california_housing_datasets or build_california_housing_datasets
    implementation_source = (
        "ThreeQ_predictive_demo.py"
        if SharedThreeQPredictiveDemo is not None
        else "visualization.py"
    )

    if args.data_mode == "housing":
        train_dataset, _, input_dim, output_dim = dataset_builder(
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
        first_x, first_y = next(iter(train_loader))
        first_x = first_x.to(device)
        first_y = first_y.to(device)
        print(
            f"Using device: {device} | impl={implementation_source} | data_mode=housing | train_mode={args.train_mode} | "
            f"batch={first_x.size(0)} | input_dim={first_x.size(1)} | output_dim={first_y.size(1)}"
        )
    else:
        print(
            f"Using device: {device} | impl={implementation_source} | data_mode=manual | train_mode={args.train_mode} | "
            f"batch={args.batch_size}"
        )
        train_loader = None
        first_x, first_y = None, None

    model = model_cls(
        dims=args.dims,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        ws_lr=args.ws_lr,
        vf_coeff=args.vf_coeff,
        num_inference_iterations=args.num_inference_iterations,
        num_predict_iterations=1,
        num_learn_iterations=1,
        num_update_ws_iterations_in_predict_iterations=args.update_ws_in_predict,
        num_update_ws_iterations_in_learn_iterations=args.update_ws_in_learn,
        update_u_with=args.update_u_with,
        update_xs_scheme=args.update_xs_scheme,
        is_x_gated_by_u=(not args.no_x_gate),
    )
    if not (0 <= args.track_layer < model.num_layers):
        raise ValueError(f"--track_layer must be in [0, {model.num_layers - 1}]")
    if not (0 <= args.track_weight_layer < model.num_layers - 1):
        raise ValueError(f"--track_weight_layer must be in [0, {model.num_layers - 2}]")

    if args.data_mode == "manual":
        x = _build_vector(
            values=args.input_values,
            expected_dim=model.dims[0],
            default_fill=1.0,
            name="input_values",
            device=torch.device(device),
            batch_size=args.batch_size,
        )
        y = _build_vector(
            values=args.target_values,
            expected_dim=model.dims[-1],
            default_fill=2.0,
            name="target_values",
            device=torch.device(device),
            batch_size=args.batch_size,
        )
        first_x, first_y = x, y

    pred_before = model.predict(first_x)
    print(f"Before learn: mse={model.mse(pred_before, first_y):.6f}")

    history = {
        "step": [],
        "learn_vf": [],
        "learn_x": [],
        "learn_vb": [],
        "learn_l2_vf_x": [],
        "learn_l2_vb_x": [],
        "learn_energy": [],
        "learn_wprod_mean": [],
        "learn_wprod_to_identity": [],
        "learn_wprod_mean_all": [],
        "learn_wprod_to_identity_all": [],
        "predict_vf": [],
        "predict_x": [],
        "predict_vb": [],
        "predict_l2_vf_x": [],
        "predict_l2_vb_x": [],
        "predict_energy": [],
        "predict_wprod_mean": [],
        "predict_wprod_to_identity": [],
        "predict_wprod_mean_all": [],
        "predict_wprod_to_identity_all": [],
    }

    def _append_history(step_idx: int, learn_snap: dict, predict_snap: dict):
        history["step"].append(step_idx)
        history["learn_vf"].append(learn_snap["vf"])
        history["learn_x"].append(learn_snap["x"])
        history["learn_vb"].append(learn_snap["vb"])
        history["learn_l2_vf_x"].append(learn_snap["l2_vf_x"])
        history["learn_l2_vb_x"].append(learn_snap["l2_vb_x"])
        history["learn_energy"].append(learn_snap["energy"])
        history["learn_wprod_mean"].append(learn_snap["wprod_mean"])
        history["learn_wprod_to_identity"].append(learn_snap["wprod_to_identity"])
        history["learn_wprod_mean_all"].append(learn_snap["wprod_all_mean"])
        history["learn_wprod_to_identity_all"].append(learn_snap["wprod_all_to_identity"])
        history["predict_vf"].append(predict_snap["vf"])
        history["predict_x"].append(predict_snap["x"])
        history["predict_vb"].append(predict_snap["vb"])
        history["predict_l2_vf_x"].append(predict_snap["l2_vf_x"])
        history["predict_l2_vb_x"].append(predict_snap["l2_vb_x"])
        history["predict_energy"].append(predict_snap["energy"])
        history["predict_wprod_mean"].append(predict_snap["wprod_mean"])
        history["predict_wprod_to_identity"].append(predict_snap["wprod_to_identity"])
        history["predict_wprod_mean_all"].append(predict_snap["wprod_all_mean"])
        history["predict_wprod_to_identity_all"].append(predict_snap["wprod_all_to_identity"])

    def _mean_snapshots(snaps):
        if not snaps:
            raise RuntimeError("No snapshots collected.")
        keys = snaps[0].keys()
        out = {}
        for key in keys:
            sample = snaps[0][key]
            if isinstance(sample, list):
                arr = np.asarray([s[key] for s in snaps], dtype=float)
                out[key] = arr.mean(axis=0).tolist()
            else:
                out[key] = float(np.mean([s[key] for s in snaps]))
        return out

    if args.train_mode == "batch_rounds":
        if (
            args.data_mode == "manual"
            and args.rounds_per_batch == 1
            and shared_run_demo is not None
        ):
            round_cache = {}

            def _shared_demo_observer(stage, round_idx, model, pred, x, y):
                if round_idx < 0:
                    return
                bucket = round_cache.setdefault(round_idx, {})
                if stage == "after_learn":
                    bucket["learn"] = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                elif stage == "after_predict":
                    bucket["predict"] = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                    bucket["mse"] = model.mse(pred, y)

            shared_result = shared_run_demo(
                args,
                observer=_shared_demo_observer,
                print_details=False,
                return_model=True,
            )
            model = shared_result["model"]

            for i in range(args.rounds):
                learn_snap = round_cache[i]["learn"]
                predict_snap = round_cache[i]["predict"]
                _append_history(i, learn_snap, predict_snap)

                if (i % args.print_every) == 0 or i == args.rounds - 1:
                    print(f"Round {i}: mse={round_cache[i]['mse']:.6f}")
                    print(
                        f"  learn  vf/x/vb[{args.track_layer}] = "
                        f"{learn_snap['vf']:.6f}, {learn_snap['x']:.6f}, {learn_snap['vb']:.6f}"
                    )
                    print(
                        f"  predict vf/x/vb[{args.track_layer}] = "
                        f"{predict_snap['vf']:.6f}, {predict_snap['x']:.6f}, {predict_snap['vb']:.6f}"
                    )
                    print(f"  learn energy = {learn_snap['energy']:.6f}")
                    print(
                        f"  learn  ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                        f"{learn_snap['l2_vf_x']:.6f} / {learn_snap['l2_vb_x']:.6f}"
                    )
                    print(
                        f"  predict ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                        f"{predict_snap['l2_vf_x']:.6f} / {predict_snap['l2_vb_x']:.6f}"
                    )
                    print(
                        f"  learn/predict ||Wf@Wb-I||2[w{args.track_weight_layer}] = "
                        f"{learn_snap['wprod_to_identity']:.6f} / {predict_snap['wprod_to_identity']:.6f}"
                    )
            x_label = "Round"
        else:
            if args.data_mode == "housing":
                x_fixed, y_fixed = first_x, first_y
            else:
                x_fixed, y_fixed = first_x, first_y

            for i in tqdm(range(args.rounds), desc="rounds", leave=False):
                learn_snap = None
                predict_snap = None
                pred = None
                for _ in range(args.rounds_per_batch):
                    model.learn(x_fixed, y_fixed)
                    learn_snap = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                    pred = model.predict(x_fixed)
                    predict_snap = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                _append_history(i, learn_snap, predict_snap)

                if (i % args.print_every) == 0 or i == args.rounds - 1:
                    print(f"Round {i}: mse={model.mse(pred, y_fixed):.6f}")
                    print(
                        f"  learn  vf/x/vb[{args.track_layer}] = "
                        f"{learn_snap['vf']:.6f}, {learn_snap['x']:.6f}, {learn_snap['vb']:.6f}"
                    )
                    print(
                        f"  predict vf/x/vb[{args.track_layer}] = "
                        f"{predict_snap['vf']:.6f}, {predict_snap['x']:.6f}, {predict_snap['vb']:.6f}"
                    )
                    print(f"  learn energy = {learn_snap['energy']:.6f}")
                    print(
                        f"  learn  ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                        f"{learn_snap['l2_vf_x']:.6f} / {learn_snap['l2_vb_x']:.6f}"
                    )
                    print(
                        f"  predict ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                        f"{predict_snap['l2_vf_x']:.6f} / {predict_snap['l2_vb_x']:.6f}"
                    )
                    print(
                        f"  learn/predict ||Wf@Wb-I||2[w{args.track_weight_layer}] = "
                        f"{learn_snap['wprod_to_identity']:.6f} / {predict_snap['wprod_to_identity']:.6f}"
                    )
            x_label = "Round"
    else:
        if args.data_mode == "housing":
            epoch_loader = train_loader
        else:
            epoch_loader = [(first_x, first_y)]

        for epoch in tqdm(range(args.epochs), desc="epochs", leave=False):
            epoch_learn_snaps = []
            epoch_predict_snaps = []
            epoch_mses = []
            last_pred = None

            for xb, yb in epoch_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                learn_snap = None
                predict_snap = None
                for _ in range(args.rounds_per_batch):
                    model.learn(xb, yb)
                    learn_snap = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                    last_pred = model.predict(xb)
                    predict_snap = _capture_phase_stats(model, args.track_layer, args.track_weight_layer)
                epoch_learn_snaps.append(learn_snap)
                epoch_predict_snaps.append(predict_snap)
                epoch_mses.append(model.mse(last_pred, yb))

            learn_mean = _mean_snapshots(epoch_learn_snaps)
            predict_mean = _mean_snapshots(epoch_predict_snaps)
            _append_history(epoch, learn_mean, predict_mean)

            if (epoch % args.print_every) == 0 or epoch == args.epochs - 1:
                mse_epoch = float(np.mean(epoch_mses))
                print(f"Epoch {epoch}: mse={mse_epoch:.6f}")
                print(
                    f"  learn  vf/x/vb[{args.track_layer}] = "
                    f"{learn_mean['vf']:.6f}, {learn_mean['x']:.6f}, {learn_mean['vb']:.6f}"
                )
                print(
                    f"  predict vf/x/vb[{args.track_layer}] = "
                    f"{predict_mean['vf']:.6f}, {predict_mean['x']:.6f}, {predict_mean['vb']:.6f}"
                )
                print(f"  learn energy = {learn_mean['energy']:.6f}")
                print(
                    f"  learn  ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                    f"{learn_mean['l2_vf_x']:.6f} / {learn_mean['l2_vb_x']:.6f}"
                )
                print(
                    f"  predict ||vf-x||2/||vb-x||2[{args.track_layer}] = "
                    f"{predict_mean['l2_vf_x']:.6f} / {predict_mean['l2_vb_x']:.6f}"
                )
                print(
                    f"  learn/predict ||Wf@Wb-I||2[w{args.track_weight_layer}] = "
                    f"{learn_mean['wprod_to_identity']:.6f} / {predict_mean['wprod_to_identity']:.6f}"
                )
        x_label = "Epoch"

    print("Final hidden states:")
    for i, x in enumerate(model.xs):
        print(f"  x[{i}] = {x.detach().cpu().numpy()}")

    save_layer_trends_plot(
        history,
        args.save_plot_path,
        layer_idx=args.track_layer,
        plot_mode=args.plot_mode,
        x_label=x_label,
    )
    print(f"Saved trend plot to: {args.save_plot_path}")
    save_weight_alignment_plot(history, args.save_weight_plot_path, x_label=x_label)
    print(f"Saved all-layer weight alignment plot to: {args.save_weight_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predictive-dendrite style ThreeQ demo.")
    # 网络各层维度: [输入维度, 隐层..., 输出维度]
    parser.add_argument("--dims", type=int, nargs="+", default=[8, 16, 1])
    # 可视化输入来源: 手工向量或 California Housing 批数据
    parser.add_argument("--data_mode", type=str, choices=["manual", "housing"], default="housing")
    # housing 模式下使用的数据大小与 batch 大小
    parser.add_argument("--train_data_size", type=int, default=1024)
    parser.add_argument("--test_data_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--housing_data_home", type=str, default=None)
    # 训练流程: 单 batch 反复训练 or 按 dataloader 走 epochs
    parser.add_argument("--train_mode", type=str, choices=["batch_rounds", "epochs"], default="epochs")
    # batch_rounds 模式下的总轮数
    parser.add_argument("--rounds", type=int, default=30)
    # epochs 模式下的总 epoch 数
    parser.add_argument("--epochs", type=int, default=30)
    # 每个 batch 内部执行 learn/predict 的轮数（默认 1，可增大）
    parser.add_argument("--rounds_per_batch", type=int, default=1)
    # 每 N 轮打印一次指标
    parser.add_argument("--print_every", type=int, default=5)
    # 权重初始化随机种子
    parser.add_argument("--seed", type=int, default=1)
    # 局部权重更新学习率
    parser.add_argument("--ws_lr", type=float, default=0.05)
    # x/u 更新中的前向系数（反向系数为 1-vf_coeff）
    parser.add_argument("--vf_coeff", type=float, default=0.5)
    # 每次 predict/learn 阶段的松弛迭代步数
    parser.add_argument("--num_inference_iterations", type=int, default=100)
    # predict 阶段每轮权重更新次数
    parser.add_argument("--update_ws_in_predict", type=int, default=0)
    # learn 阶段每轮权重更新次数
    parser.add_argument("--update_ws_in_learn", type=int, default=1)
    # u 的更新规则: 加权均值或增量动力学
    parser.add_argument("--update_u_with", type=str, choices=["mean", "increment"], default="mean")
    # 状态更新策略: 全层同时更新或逐层更新
    parser.add_argument("--update_xs_scheme", type=str, choices=["all_at_once", "one_by_one"], default="all_at_once")
    # 计算设备选择
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps"], default="auto")
    # 是否关闭基于 sign(u) 的 x 门控
    parser.add_argument("--no_x_gate", action="store_true")
    # 输入向量（长度为 1 时会广播到输入维度）
    parser.add_argument("--input_values", type=float, nargs="+", default=None)
    # 目标向量（长度为 1 时会广播到输出维度）
    parser.add_argument("--target_values", type=float, nargs="+", default=None)
    # 图中跟踪 vf/x/vb 及距离的层索引
    parser.add_argument("--track_layer", type=int, default=1)
    # 控制台单层权重摘要打印所用层索引
    parser.add_argument("--track_weight_layer", type=int, default=0)
    # 趋势图模式: 仅 energy 曲线 或 完整多子图
    parser.add_argument("--plot_mode", type=str, choices=["energy", "full"], default="energy")
    # 趋势图输出保存路径
    parser.add_argument("--save_plot_path", type=str, default="visualization/runs/threeq_predictive_trends.png")
    # 全层权重对齐曲线图输出保存路径（所有层画在同一张图）
    parser.add_argument("--save_weight_plot_path", type=str, default="visualization/runs/threeq_weight_alignment_all_layers.png")
    args = parser.parse_args()
    run_demo(args)
