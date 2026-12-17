import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

_LOCAL_MPLCONFIGDIR = Path(__file__).resolve().parent / ".mplconfig"
os.makedirs(_LOCAL_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_MPLCONFIGDIR))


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
        #keyword-only arguments after this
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
        update_xs_scheme="all_at_once",
        is_update_u_gated_by_its_initial_value_when_learn=False,
        update_u_with="mean",
        increment_when_update_u_with_increment=0.1,
        barlow_enabled=None,
        barlow_lr=0.0,
        barlow_lam=0.005,
        # ---- Opt-in parity switches (defaults keep the original behaviour). Each one
        # switches a single difference to the official PDM / threeq_clean behaviour.
        x_lr_rule="constant",
        x_lr_stop=0.02,
        x_lr_decay_multiplier=0.01,
        is_eb_gated_by_u_in_increment=True,
        is_output_x_gated_by_u=False,
        reset_before_learn=False,
        refresh_vs_before_update_ws=False,
        mean_dw=False,
        ws_lr_ff=None,
        ws_lr_fb=None,
        update_input_feedback=True,
        is_output_post_gated_by_post_x=False,
        weight_init="default",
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
        if barlow_enabled is None:
            self.barlow_enabled = float(barlow_lr) > 0.0
        else:
            self.barlow_enabled = bool(barlow_enabled)
        self.barlow_lr = float(barlow_lr)
        self.barlow_lam = float(barlow_lam)
        if self.barlow_enabled and self.barlow_lr <= 0.0:
            raise ValueError("barlow_enabled=True requires barlow_lr > 0.")
        if self.barlow_lr < 0.0:
            raise ValueError("barlow_lr must be >= 0.")
        if self.barlow_lam < 0.0:
            raise ValueError("barlow_lam must be >= 0.")

        if x_lr_rule not in ["constant", "divide_by_loop_index", "divide_by_slow_loop_index"]:
            raise ValueError(f"Unknown x_lr_rule: {x_lr_rule!r}.")
        self.x_lr_rule = x_lr_rule
        self.x_lr_stop = float(x_lr_stop)
        self.x_lr_decay_multiplier = float(x_lr_decay_multiplier)
        self._relax_step = 0
        self.is_eb_gated_by_u_in_increment = bool(is_eb_gated_by_u_in_increment)
        self.is_output_x_gated_by_u = bool(is_output_x_gated_by_u)
        self.reset_before_learn = bool(reset_before_learn)
        self.refresh_vs_before_update_ws = bool(refresh_vs_before_update_ws)
        self.mean_dw = bool(mean_dw)
        self.ws_lr_ff = None if ws_lr_ff is None else float(ws_lr_ff)
        self.ws_lr_fb = None if ws_lr_fb is None else float(ws_lr_fb)
        self.ws_lr_scale = 1.0  # per-epoch weight-lr decay factor, set by the training loop
        self.update_input_feedback = bool(update_input_feedback)
        self.is_output_post_gated_by_post_x = bool(is_output_post_gated_by_post_x)
        if weight_init not in ["default", "xavier_uniform"]:
            raise ValueError("weight_init must be 'default' or 'xavier_uniform'.")
        self.weight_init = weight_init

        torch.manual_seed(seed)

        self.forward_layers = nn.ModuleList(
            [nn.Linear(self.dims[l], self.dims[l + 1], bias=False) for l in range(self.num_layers - 1)]
        )
        self.backward_layers = nn.ModuleList(
            [nn.Linear(self.dims[l + 1], self.dims[l], bias=False) for l in range(self.num_layers - 1)]
        )
        if self.weight_init == "xavier_uniform":
            # Official PDM initialisation for both W_ff and W_fb.
            with torch.no_grad():
                for layer in list(self.forward_layers) + list(self.backward_layers):
                    nn.init.xavier_uniform_(layer.weight)
        self.to(self.device)

        self.xs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.us = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vfs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vbs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.efs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.ebs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]

    def _ensure_batch(self, x: torch.Tensor) -> torch.Tensor:
      x = x.to(self.device)      # 1) 放到模型所在设备（CPU/GPU）
      if x.dim() == 1:           # 2) 如果是单样本（一维）
          x = x.unsqueeze(0)     #    在最前面加 batch 维 => [1, feature_dim]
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

    def _neural_lr(self) -> float:
        """Step size of the increment update at the current relaxation step (PDM schedules)."""
        start = self.increment_when_update_u_with_increment
        if self.x_lr_rule == "constant":
            return start
        step = self._relax_step
        if self.x_lr_rule == "divide_by_loop_index":
            return max(start / (step + 1), self.x_lr_stop)
        return max(start / (step * self.x_lr_decay_multiplier + 1), self.x_lr_stop)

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
            eb_gate = gate(u) if self.is_eb_gated_by_u_in_increment else 1.0
            new_u = u + self._neural_lr() * (
                (-ef if "f" in from_vs else 0.0)
                - (eb_gate * eb if "b" in from_vs else 0.0)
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
                if self.is_output_x_gated_by_u:
                    # PDM applies the activation to the output layer as well.
                    update_x_kwargs["is_x_gated_by_u"] = True
            elif l == 0:
                update_x_kwargs["from_vs"] = ("b",)
            else:
                update_x_kwargs["from_vs"] = ("f", "b")
                update_x_kwargs["is_x_gated_by_u"] = self.is_x_gated_by_u
            self.update_x(l=l, **update_x_kwargs)

    @torch.no_grad()
    def _update_w(self, w: torch.Tensor, pre: torch.Tensor, post: torch.Tensor, w_lr: float):
        dw = get_dw(pre, post)
        if self.mean_dw:
            dw = dw / pre.shape[0]
        w.add_(dw * w_lr)
        return dw

    def _effective_ws_lr(self, direction: str) -> float:
        base = self.ws_lr_ff if direction == "ff" else self.ws_lr_fb
        if base is None:
            base = self.ws_lr
        return base * self.ws_lr_scale

    @torch.no_grad()
    def _barlow_decorr_signal(self, z: torch.Tensor) -> torch.Tensor:
        """
        Redundancy-reduction signal from Barlow Twins.
        z: [B, D] — activations of one hidden layer for the current batch.
        Returns a gradient-like signal [B, D] that, when used as the 'post'
        in dW = pre x post, pushes forward weights to produce decorrelated
        representations (off-diagonal cross-correlation -> 0).
        Requires B >= 2; returns zeros for a single sample.
        """
        B = z.shape[0]
        if B < 2:
            return torch.zeros_like(z)
        z_n = (z - z.mean(0)) / (z.std(0) + 1e-8)     # batch-normalize [B, D]
        C = (z_n.T @ z_n) / B                           # empirical corr matrix [D, D]
        C_off = C - torch.diag(torch.diagonal(C))        # zero the diagonal
        # gradient of lambda * sum_{i!=j} C_ij^2 w.r.t. z_n
        return (4.0 / B) * self.barlow_lam * (z_n @ C_off)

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
            elif self.is_post_gated_by_post_x and self.is_output_post_gated_by_post_x:
                # PDM use_gating=True also gates the output layer by f'(x_L).
                post = post * gate(post_x)

            self._update_w(w=w, pre=pre, post=post, w_lr=self._effective_ws_lr("ff"))

            # Barlow Twins decorrelation: only on hidden-layer post activations.
            if self.barlow_enabled and l < self.num_layers - 2:
                barlow_post = self._barlow_decorr_signal(self.xs[l + 1])
                self._update_w(w=w, pre=pre, post=barlow_post, w_lr=self.barlow_lr)

        for l in range(1, self.num_layers):
            if l == 1 and not self.update_input_feedback:
                # PDM never updates W_b(0) (x1 -> prediction of the clamped input).
                continue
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

            self._update_w(w=w, pre=pre, post=post, w_lr=self._effective_ws_lr("fb"))

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self._ensure_batch(inputs)
        self._ensure_capacity(inputs.size(0))
        self.reset_us_xs()
        self.xs[0].copy_(inputs)

        for _ in range(self.num_predict_iterations):
            for it in range(self.num_inference_iterations):
                self._relax_step = it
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
        if self.reset_before_learn:
            # PDM starts every clamped relaxation from zero hidden states.
            self.reset_us_xs()
        self.xs[0].copy_(inputs)
        self.xs[-1].copy_(targets)

        for _ in range(self.num_learn_iterations):
            for it in range(self.num_inference_iterations):
                self._relax_step = it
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
                if self.refresh_vs_before_update_ws:
                    # Errors from the final relaxed state, as in PDM (no stale v_f / v_b).
                    self.update_vs()
                self.update_ws()

    @torch.no_grad()
    def mse(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.mean((a - b) ** 2).item())

    @torch.no_grad()
    def energy(self) -> float:
        e = 0.0
        for i in range(self.num_layers - 1):
            e += self.mse(self.xs[i], self.vfs[i])
        for i in range(1, self.num_layers):
            e += self.mse(self.xs[i], self.vbs[i])
        return e
    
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

    # Normalize by train statistics for stabler regression training.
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


def build_xor_datasets(train_size: int, test_size: int, seed: int):
    del train_size, test_size, seed
    x = np.asarray(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.asarray([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32)
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    meta = {
        "x_points": x,
        "y_points": y.reshape(-1),
    }
    return dataset, dataset, x.shape[1], y.shape[1], meta


def build_two_moons_datasets(train_size: int, test_size: int, seed: int, noise: float = 0.12):
    try:
        from sklearn.datasets import make_moons
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        raise RuntimeError(
            "Missing dependency: scikit-learn is required for the two-moons dataset."
        ) from e

    total_size = train_size + test_size
    if total_size < 4:
        raise ValueError("two-moons requires at least 4 samples in total.")

    x_raw, y_index = make_moons(n_samples=total_size, noise=noise, random_state=seed)
    x_train_raw, x_test_raw, y_train_index, y_test_index = train_test_split(
        x_raw,
        y_index,
        test_size=test_size,
        random_state=seed,
        stratify=y_index,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_test = scaler.transform(x_test_raw).astype(np.float32)
    y_train = np.eye(2, dtype=np.float32)[y_train_index]
    y_test = np.eye(2, dtype=np.float32)[y_test_index]

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    meta = {
        "x_train_raw": x_train_raw.astype(np.float32),
        "x_test_raw": x_test_raw.astype(np.float32),
        "y_train_index": y_train_index.astype(np.int64),
        "y_test_index": y_test_index.astype(np.int64),
        "x_mean": scaler.mean_.astype(np.float32),
        "x_scale": scaler.scale_.astype(np.float32),
    }
    return train_dataset, test_dataset, x_train.shape[1], y_train.shape[1], meta


def build_mnist_datasets(data_dir=None, n_val: int = 10000, val_split_seed: int = 0):
    """MNIST flattened to [0, 1], official PDM split: 60k train -> 50k train / 10k val
    (randperm with a fixed generator seed 0, same as torch.utils.data.random_split), plus
    the 10k test set. Targets are one-hot."""
    try:
        import torchvision
    except ImportError as e:
        raise RuntimeError("Missing dependency: torchvision is required for MNIST.") from e

    if data_dir is None:
        repo_root = Path(__file__).resolve().parents[1]
        data_dir = str(repo_root / "data")

    train_full = torchvision.datasets.MNIST(data_dir, train=True, download=True)
    test_set = torchvision.datasets.MNIST(data_dir, train=False, download=True)
    x_train_full = train_full.data.reshape(-1, 784).float() / 255.0
    y_train_full = train_full.targets.long()
    x_test = test_set.data.reshape(-1, 784).float() / 255.0
    y_test = test_set.targets.long()

    perm = torch.randperm(x_train_full.size(0), generator=torch.Generator().manual_seed(val_split_seed))
    n_train = x_train_full.size(0) - n_val
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    def one_hot(y):
        return torch.nn.functional.one_hot(y, num_classes=10).float()

    train_dataset = TensorDataset(x_train_full[train_idx], one_hot(y_train_full[train_idx]))
    val_dataset = TensorDataset(x_train_full[val_idx], one_hot(y_train_full[val_idx]))
    test_dataset = TensorDataset(x_test, one_hot(y_test))
    meta = {"n_train": int(n_train), "n_val": int(n_val), "n_test": int(x_test.size(0))}
    return train_dataset, val_dataset, test_dataset, 784, 10, meta


def _resolve_dataset_name(args) -> str:
    raw_name = getattr(args, "dataset", None)
    is_legacy_parttern = raw_name is None
    if raw_name is None:
        raw_name = getattr(args, "parttern", "demo")

    name = str(raw_name).strip().lower().replace("-", "_")
    aliases = {
        "demo": "demo",
        "housing": "housing",
        "xor": "xor",
        "two_moon": "two_moons",
        "two_moons": "two_moons",
        "mnist": "mnist",
    }
    if name in aliases:
        return aliases[name]
    if is_legacy_parttern and name != "demo":
        return "housing"
    raise ValueError(
        f"Unknown dataset '{raw_name}'. Use one of: demo, housing, xor, two_moon, mnist."
    )


def _maybe_apply_dataset_defaults(args, dataset_name: str):
    adjusted = []
    if dataset_name == "xor":
        if args.epochs == 50:
            args.epochs = 400
            adjusted.append("epochs=400")
        if np.isclose(args.ws_lr, 0.05):
            args.ws_lr = 0.01
            adjusted.append("ws_lr=0.01")
    elif dataset_name == "two_moons":
        if args.epochs == 50:
            args.epochs = 20
            adjusted.append("epochs=20")
        if args.num_inference_iterations == 100:
            args.num_inference_iterations = 50
            adjusted.append("num_inference_iterations=50")
        if np.isclose(args.ws_lr, 0.05):
            args.ws_lr = 0.003
            adjusted.append("ws_lr=0.003")
    elif dataset_name == "mnist":
        # Official PDM MNIST settings: 15 epochs, batch 20, 20 relaxation steps,
        # lr_ff 0.005 as a batch-mean rate (= 0.005 / batch as this demo's batch-sum rate).
        if args.epochs == 50:
            args.epochs = 15
            adjusted.append("epochs=15")
        if args.batch_size == 1:
            args.batch_size = 20
            adjusted.append("batch_size=20")
        if args.num_inference_iterations == 100:
            args.num_inference_iterations = 20
            adjusted.append("num_inference_iterations=20")
        if np.isclose(args.ws_lr, 0.05):
            args.ws_lr = 0.005 if args.mean_dw else 0.005 / args.batch_size
            adjusted.append(f"ws_lr={args.ws_lr:g}")

    if adjusted:
        print(f"Adjusted defaults for {dataset_name}: {', '.join(adjusted)}")


def _resolve_update_u_with(update_u_with: str, task_type: str) -> str:
    if update_u_with == "auto":
        return "increment" if task_type == "classification" else "mean"
    return update_u_with


def _maybe_adjust_dims(args, input_dim: int, output_dim: int, dataset_name: str = ""):
    if dataset_name == "xor" and list(args.dims) == [8, 16, 1]:
        args.dims = [2, 8, 1]
        print(f"Adjusted --dims to dataset-tuned default: {args.dims}")
        return
    if dataset_name == "two_moons" and list(args.dims) == [8, 16, 1]:
        args.dims = [2, 8, 2]
        print(f"Adjusted --dims to dataset-tuned default: {args.dims}")
        return
    if dataset_name == "mnist" and list(args.dims) == [8, 16, 1]:
        args.dims = [784, 500, 10]
        print(f"Adjusted --dims to dataset-tuned default: {args.dims}")
        return

    if args.dims[0] == input_dim and args.dims[-1] == output_dim:
        return
    hidden = args.dims[1:-1] if len(args.dims) > 2 else [16]
    args.dims = [input_dim, *hidden, output_dim]
    print(f"Adjusted --dims to match dataset: {args.dims}")


def _prepare_dataset_bundle(args, dataset_name: str):
    if dataset_name == "housing":
        train_dataset, test_dataset, input_dim, output_dim = build_california_housing_datasets(
            train_size=args.train_data_size,
            test_size=args.test_data_size,
            seed=args.seed,
            data_home=args.housing_data_home,
        )
        meta = {}
        task_type = "regression"
    elif dataset_name == "xor":
        train_dataset, test_dataset, input_dim, output_dim, meta = build_xor_datasets(
            train_size=args.train_data_size,
            test_size=args.test_data_size,
            seed=args.seed,
        )
        task_type = "classification"
    elif dataset_name == "two_moons":
        train_dataset, test_dataset, input_dim, output_dim, meta = build_two_moons_datasets(
            train_size=args.train_data_size,
            test_size=args.test_data_size,
            seed=args.seed,
            noise=args.two_moons_noise,
        )
        task_type = "classification"
    else:
        raise ValueError(f"Unsupported dataset bundle request: {dataset_name}")

    return {
        "name": dataset_name,
        "task_type": task_type,
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "meta": meta,
    }


@torch.no_grad()
def _prediction_to_classes(pred: torch.Tensor) -> torch.Tensor:
    pred = pred.detach()
    if pred.dim() == 1 or pred.size(-1) == 1:
        return (pred.reshape(-1) > 0.5).long()
    return pred.argmax(dim=1)


@torch.no_grad()
def _target_to_classes(target: torch.Tensor) -> torch.Tensor:
    target = target.detach()
    if target.dim() == 1 or target.size(-1) == 1:
        return (target.reshape(-1) > 0.5).long()
    return target.argmax(dim=1)


@torch.no_grad()
def _classification_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_cls = _prediction_to_classes(pred)
    target_cls = _target_to_classes(target)
    return float((pred_cls == target_cls).float().mean().item())


@torch.no_grad()
def _predict_in_chunks(model, inputs: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    chunks = []
    for start in range(0, inputs.size(0), chunk_size):
        batch = inputs[start : start + chunk_size].to(model.device)
        chunks.append(model.predict(batch).detach().cpu())
    return torch.cat(chunks, dim=0)


def _default_visualization_path(dataset_name: str) -> str:
    runs_dir = Path(__file__).resolve().parent / "runs"
    filename = f"threeq_{dataset_name}_visualization.png"
    return str(runs_dir / filename)


@torch.no_grad()
def _save_xor_visualization(model, dataset_bundle, save_path: str, grid_steps: int = 220):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    meta = dataset_bundle["meta"]
    x_points = meta["x_points"]
    y_points = meta["y_points"]

    xs = np.linspace(-1.5, 1.5, grid_steps)
    ys = np.linspace(-1.5, 1.5, grid_steps)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.tensor(grid, dtype=torch.float32)
    zz = _predict_in_chunks(model, grid_tensor).reshape(grid_steps, grid_steps).numpy()

    point_tensor = torch.tensor(x_points, dtype=torch.float32)
    point_pred = _predict_in_chunks(model, point_tensor).reshape(-1).numpy()
    point_acc = _classification_accuracy(
        torch.tensor(point_pred[:, None], dtype=torch.float32),
        torch.tensor(y_points[:, None], dtype=torch.float32),
    )

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 6.0))
    contour = ax.contourf(xx, yy, zz, levels=30, cmap="RdBu_r", alpha=0.78)
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.3)
    scatter = ax.scatter(
        x_points[:, 0],
        x_points[:, 1],
        c=y_points,
        cmap="RdBu_r",
        edgecolors="black",
        s=120,
    )
    for idx, (x1, x2) in enumerate(x_points):
        ax.text(
            x1 + 0.05,
            x2 + 0.06,
            f"pred={point_pred[idx]:.3f}",
            fontsize=9,
            color="black",
        )
    fig.colorbar(contour, ax=ax, label="ThreeQ raw output")
    ax.set_title(f"ThreeQ on XOR | acc={point_acc:.2%}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def _save_two_moons_visualization(model, dataset_bundle, save_path: str, grid_steps: int = 260):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    meta = dataset_bundle["meta"]

    x_train_raw = meta["x_train_raw"]
    x_test_raw = meta["x_test_raw"]
    y_train_index = meta["y_train_index"]
    y_test_index = meta["y_test_index"]
    x_mean = meta["x_mean"]
    x_scale = meta["x_scale"]

    x_all = np.concatenate([x_train_raw, x_test_raw], axis=0)
    x_min = float(x_all[:, 0].min() - 0.6)
    x_max = float(x_all[:, 0].max() + 0.6)
    y_min = float(x_all[:, 1].min() - 0.6)
    y_max = float(x_all[:, 1].max() + 0.6)

    xs = np.linspace(x_min, x_max, grid_steps)
    ys = np.linspace(y_min, y_max, grid_steps)
    xx, yy = np.meshgrid(xs, ys)
    grid_raw = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    grid_scaled = (grid_raw - x_mean) / x_scale
    grid_pred = _predict_in_chunks(model, torch.tensor(grid_scaled, dtype=torch.float32))
    zz = _prediction_to_classes(grid_pred).numpy().reshape(grid_steps, grid_steps)

    x_train_scaled = (x_train_raw - x_mean) / x_scale
    x_test_scaled = (x_test_raw - x_mean) / x_scale
    train_pred = _predict_in_chunks(model, torch.tensor(x_train_scaled, dtype=torch.float32))
    test_pred = _predict_in_chunks(model, torch.tensor(x_test_scaled, dtype=torch.float32))
    train_acc = _classification_accuracy(
        train_pred,
        torch.tensor(np.eye(2, dtype=np.float32)[y_train_index], dtype=torch.float32),
    )
    test_acc = _classification_accuracy(
        test_pred,
        torch.tensor(np.eye(2, dtype=np.float32)[y_test_index], dtype=torch.float32),
    )

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 5.8))
    ax.contourf(
        xx,
        yy,
        zz,
        levels=[-0.5, 0.5, 1.5],
        cmap="coolwarm",
        alpha=0.35,
    )
    ax.scatter(
        x_train_raw[:, 0],
        x_train_raw[:, 1],
        c=y_train_index,
        cmap="coolwarm",
        s=28,
        edgecolors="black",
        linewidths=0.5,
        alpha=0.88,
        label="train",
    )
    ax.scatter(
        x_test_raw[:, 0],
        x_test_raw[:, 1],
        c=y_test_index,
        cmap="coolwarm",
        s=38,
        marker="x",
        linewidths=1.2,
        alpha=0.95,
        label="test",
    )
    ax.set_title(
        "ThreeQ decision boundary on two-moons "
        f"| train acc={train_acc:.2%}, test acc={test_acc:.2%}"
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _maybe_visualize_dataset(args, model, dataset_bundle):
    dataset_name = dataset_bundle["name"]
    if dataset_name not in {"xor", "two_moons"}:
        return
    if args.no_visualization:
        return

    save_path = args.save_vis_path or _default_visualization_path(dataset_name)
    if dataset_name == "xor":
        _save_xor_visualization(
            model,
            dataset_bundle,
            save_path=save_path,
            grid_steps=args.visualization_grid_steps,
        )
    else:
        _save_two_moons_visualization(
            model,
            dataset_bundle,
            save_path=save_path,
            grid_steps=args.visualization_grid_steps,
        )
    print(f"Saved visualization to: {save_path}")


def _build_vector(values, expected_dim: int, default_fill: float, device: str, batch_size: int):
    if values is None:
        return torch.full((batch_size, expected_dim), float(default_fill), device=device)
    if len(values) == expected_dim:
        one = torch.tensor([values], dtype=torch.float32, device=device)
        return one.repeat(batch_size, 1)
    if len(values) == 1:
        return torch.full((batch_size, expected_dim), float(values[0]), device=device)
    raise ValueError(
        f"Vector length must be 1 or {expected_dim}, but got {len(values)}."
    )


def run_demo(args, *, observer=None, print_details: bool = True, return_model: bool = False):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    batch_size = max(1, int(getattr(args, "batch_size", 1)))
    resolved_update_u_with = _resolve_update_u_with(args.update_u_with, task_type="demo")
    if print_details:
        print(f"Using device: {device}")
        print(f"Using update_u_with: {resolved_update_u_with}")
    model = ThreeQPredictiveDemo(
        dims=args.dims,
        batch_size=batch_size,
        device=device,
        seed=args.seed,
        ws_lr=args.ws_lr,
        vf_coeff=args.vf_coeff,
        num_inference_iterations=args.num_inference_iterations,
        num_predict_iterations=1,
        num_learn_iterations=1,
        num_update_ws_iterations_in_predict_iterations=args.update_ws_in_predict,
        num_update_ws_iterations_in_learn_iterations=args.update_ws_in_learn,
        update_u_with=resolved_update_u_with,
        update_xs_scheme=args.update_xs_scheme,
        is_x_gated_by_u=(not args.no_x_gate),
        barlow_enabled=getattr(args, "barlow_enabled", None),
        barlow_lr=getattr(args, "barlow_lr", 0.0),
        barlow_lam=getattr(args, "barlow_lam", 0.005),
    )
    if print_details:
        print(
            "Using Barlow Twins: "
            f"{'enabled' if model.barlow_enabled else 'disabled'} "
            f"(lr={model.barlow_lr}, lam={model.barlow_lam})"
        )

    x = _build_vector(
        getattr(args, "input_values", None),
        model.dims[0],
        1.0,
        device,
        batch_size,
    )
    y = _build_vector(
        getattr(args, "target_values", None),
        model.dims[-1],
        2.0,
        device,
        batch_size,
    )

    pred_before = model.predict(x)
    if print_details:
        print(f"Before learn: pred={pred_before.detach().cpu().numpy()}, mse={model.mse(pred_before, y):.6f}")
    if observer is not None:
        observer(stage="before_learn", round_idx=-1, model=model, pred=pred_before, x=x, y=y)

    for i in range(args.rounds):
        should_print = (i % args.print_every) == 0 or i == args.rounds - 1
        if print_details:
            print(f"\n=== Round {i} ===")
        if print_details and should_print:
            model.print_state()
        if print_details:
            model.print_state()
        model.learn(x, y)
        if observer is not None:
            observer(stage="after_learn", round_idx=i, model=model, pred=None, x=x, y=y)
        pred = model.predict(x)
        if observer is not None:
            observer(stage="after_predict", round_idx=i, model=model, pred=pred, x=x, y=y)
        if print_details and should_print:
            print(f"Round {i}: pred={pred.detach().cpu().numpy()}, mse={model.mse(pred, y):.6f}")
            model.print_state()
            #model.print_weights()
            #print(f"Energy:{model.energy()}")
            
            

    if print_details:
        print("Final hidden states:")
        for i, x in enumerate(model.xs):
            print(f"  x[{i}] = {x.detach().cpu().numpy()}")

    if return_model:
        return {
            "device": device,
            "model": model,
            "input": x,
            "target": y,
            "pred_before": pred_before,
        }


def train_one_epoch(loader, model, *, task_type: str = "regression"):
    loss = 0.0
    total_batches = 0
    total_examples = 0
    total_correct = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(model.device)
        y = y.to(model.device)
        pred = model.predict(x)
        model.learn(x, y)

        loss += model.mse(pred, y)
        total_batches += 1
        if task_type == "classification":
            total_correct += int((_prediction_to_classes(pred) == _target_to_classes(y)).sum().item())
            total_examples += int(y.size(0))

    metrics = {"loss": loss / max(total_batches, 1)}
    if task_type == "classification":
        metrics["accuracy"] = total_correct / max(total_examples, 1)
    return metrics

@torch.no_grad()
def evaluate(loader, model, *, task_type: str = "regression"):
    loss = 0.0
    total_batches = 0
    total_examples = 0
    total_correct = 0
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(model.device)
        y = y.to(model.device)
        pred = model.predict(x)

        loss += model.mse(pred, y)
        total_batches += 1
        if task_type == "classification":
            total_correct += int((_prediction_to_classes(pred) == _target_to_classes(y)).sum().item())
            total_examples += int(y.size(0))

    metrics = {"loss": loss / max(total_batches, 1)}
    if task_type == "classification":
        metrics["accuracy"] = total_correct / max(total_examples, 1)
    return metrics

def train_epoch(args, dataset_bundle):
    train_dataset = dataset_bundle["train_dataset"]
    test_dataset = dataset_bundle["test_dataset"]
    task_type = dataset_bundle["task_type"]
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")
    print(f"Using device: {device}")
    resolved_update_u_with = _resolve_update_u_with(args.update_u_with, task_type=task_type)
    print(f"Using update_u_with: {resolved_update_u_with}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = ThreeQPredictiveDemo(
        dims=args.dims,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        ws_lr=args.ws_lr,
        vf_coeff=args.vf_coeff,
        num_inference_iterations=args.num_inference_iterations,
        num_predict_iterations=args.num_predict_iterations,
        num_learn_iterations=args.num_learn_iterations,
        num_update_ws_iterations_in_predict_iterations=args.update_ws_in_predict,
        num_update_ws_iterations_in_learn_iterations=args.update_ws_in_learn,
        update_u_with=resolved_update_u_with,
        update_xs_scheme=args.update_xs_scheme,
        is_x_gated_by_u=(not args.no_x_gate),
        barlow_enabled=getattr(args, "barlow_enabled", None),
        barlow_lr=getattr(args, "barlow_lr", 0.0),
        barlow_lam=getattr(args, "barlow_lam", 0.005),
    )
    print(
        "Using Barlow Twins: "
        f"{'enabled' if model.barlow_enabled else 'disabled'} "
        f"(lr={model.barlow_lr}, lam={model.barlow_lam})"
    )

    best_val_loss = float("inf")
    best_val_accuracy = -float("inf")
    best_state = None

    for epoch in range(args.epochs):
        train_metrics = train_one_epoch(train_loader, model, task_type=task_type)
        val_metrics = evaluate(test_loader, model, task_type=task_type)

        if task_type == "classification":
            print(
                f"Epoch {epoch:02d} | "
                f"train loss {train_metrics['loss']:.4f} | "
                f"train acc {train_metrics['accuracy']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} | "
                f"val acc {val_metrics['accuracy']:.4f}"
            )
            is_better = (
                (val_metrics["accuracy"] > best_val_accuracy)
                or (
                    np.isclose(val_metrics["accuracy"], best_val_accuracy)
                    and val_metrics["loss"] < best_val_loss
                )
            )
        else:
            print(
                f"Epoch {epoch:02d} | "
                f"train loss {train_metrics['loss']:.4f} | "
                f"val loss {val_metrics['loss']:.4f}"
            )
            is_better = val_metrics["loss"] < best_val_loss

        if is_better:
            best_val_loss = val_metrics["loss"]
            if task_type == "classification":
                best_val_accuracy = val_metrics["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
            }
            if task_type == "classification":
                ckpt["best_val_accuracy"] = best_val_accuracy
            torch.save(ckpt, "best.ckpt")
            print("  saved best.ckpt")

    if best_state is not None:
        model.load_state_dict(best_state)

    _maybe_visualize_dataset(args, model, dataset_bundle)
    return model


def build_model_from_args(args, device: str, task_type: str = "classification"):
    """ThreeQPredictiveDemo with the original options plus the opt-in parity switches."""
    return ThreeQPredictiveDemo(
        dims=args.dims,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        ws_lr=args.ws_lr,
        vf_coeff=args.vf_coeff,
        num_inference_iterations=args.num_inference_iterations,
        num_predict_iterations=args.num_predict_iterations,
        num_learn_iterations=args.num_learn_iterations,
        num_update_ws_iterations_in_predict_iterations=args.update_ws_in_predict,
        num_update_ws_iterations_in_learn_iterations=args.update_ws_in_learn,
        update_u_with=_resolve_update_u_with(args.update_u_with, task_type=task_type),
        update_xs_scheme=args.update_xs_scheme,
        is_x_gated_by_u=(not args.no_x_gate),
        is_post_gated_by_post_x=(not args.no_post_gate),
        increment_when_update_u_with_increment=args.x_lr,
        x_lr_rule=args.x_lr_rule,
        x_lr_stop=args.x_lr_stop,
        x_lr_decay_multiplier=args.x_lr_decay_multiplier,
        is_eb_gated_by_u_in_increment=(not args.no_eb_gate),
        is_output_x_gated_by_u=args.output_relu,
        reset_before_learn=args.reset_before_learn,
        refresh_vs_before_update_ws=args.refresh_vs,
        mean_dw=args.mean_dw,
        ws_lr_ff=args.ws_lr_ff,
        ws_lr_fb=args.ws_lr_fb,
        update_input_feedback=(not args.no_input_feedback_update),
        is_output_post_gated_by_post_x=args.gate_output_post,
        weight_init=args.weight_init,
        barlow_enabled=getattr(args, "barlow_enabled", None),
        barlow_lr=getattr(args, "barlow_lr", 0.0),
        barlow_lam=getattr(args, "barlow_lam", 0.005),
    )


def train_mnist(args, dataset_bundle):
    """MNIST training at the official PDM scale: per-epoch weight-lr decay, train (online,
    measured by predict() right before learn() as in train_one_epoch), val and test
    accuracy per epoch, CSV + JSON output. Batch order uses a generator seeded with
    --seed, like threeq_clean/train.py, so runs see the same batches as threeq_clean."""
    import csv
    import json
    import time

    device = "cpu" if args.device == "auto" else args.device
    task_type = dataset_bundle["task_type"]
    model = build_model_from_args(args, device, task_type=task_type)
    print(f"Using device: {device} | dims={model.dims} | update_u_with={model.update_u_with}")

    train_dataset = dataset_bundle["train_dataset"]
    if getattr(args, "shuffle_train_labels", False):
        # Sanity check only: break the image-label pairing of the training set.
        x_tr, y_tr = train_dataset.tensors
        perm = torch.randperm(y_tr.size(0), generator=torch.Generator().manual_seed(args.seed + 12345))
        train_dataset = TensorDataset(x_tr, y_tr[perm])
        print("Training labels shuffled (sanity check)")
    loader_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(dataset_bundle["val_dataset"], batch_size=args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(dataset_bundle["test_dataset"], batch_size=args.eval_batch_size, shuffle=False)

    history = []
    t0 = time.perf_counter()

    def record(epoch, train_metrics):
        val_m = evaluate(val_loader, model, task_type=task_type)
        test_m = evaluate(test_loader, model, task_type=task_type)
        row = {
            "epoch": epoch,
            "lr_scale": model.ws_lr_scale,
            "train_loss_online": train_metrics.get("loss", float("nan")),
            "train_acc_online": train_metrics.get("accuracy", float("nan")),
            "val_loss": val_m["loss"],
            "val_acc": val_m["accuracy"],
            "test_loss": test_m["loss"],
            "test_acc": test_m["accuracy"],
            "elapsed_sec": time.perf_counter() - t0,
            "max_abs_weight": max(
                float(layer.weight.abs().max().item())
                for layer in list(model.forward_layers) + list(model.backward_layers)
            ),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d} | train acc (online) {row['train_acc_online']:.4f} | "
            f"val acc {row['val_acc']:.4f} | test acc {row['test_acc']:.4f} | {row['elapsed_sec']:.0f}s",
            flush=True,
        )

    record(0, {})
    for epoch in range(1, args.epochs + 1):
        model.ws_lr_scale = args.ws_lr_decay ** (epoch - 1)
        train_metrics = train_one_epoch(train_loader, model, task_type=task_type)
        record(epoch, train_metrics)

    best = max(history[1:], key=lambda r: r["val_acc"]) if len(history) > 1 else history[0]
    summary = {
        "dataset": "mnist",
        "dims": list(model.dims),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "final_test_acc": history[-1]["test_acc"],
        "final_val_acc": history[-1]["val_acc"],
        "best_val_epoch": best["epoch"],
        "test_acc_at_best_val": best["test_acc"],
        "peak_test_acc": max(r["test_acc"] for r in history),
        "diverged": not np.isfinite(history[-1]["max_abs_weight"]),
        "total_sec": time.perf_counter() - t0,
        "config": {k: v for k, v in vars(args).items() if k not in ("out_dir", "save_model")},
    }
    if getattr(args, "save_model", None):
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save_model)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"Saved {out_dir / 'history.csv'} and {out_dir / 'summary.json'}")
    return model, history, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predictive-dendrite style ThreeQ demo.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--train_data_size", type=int, default=1000)
    parser.add_argument("--test_data_size", type=int, default=200)
    parser.add_argument("--dims", type=int, nargs="+", default=[8, 16, 1])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ws_lr", type=float, default=0.05)
    parser.add_argument("--vf_coeff", type=float, default=0.5)
    parser.add_argument("--num_inference_iterations", type=int, default=100)
    parser.add_argument("--num_predict_iterations", type=int, default=1)
    parser.add_argument("--num_learn_iterations", type=int, default=1)
    parser.add_argument("--update_ws_in_predict", type=int, default=0)
    parser.add_argument("--update_ws_in_learn", type=int, default=1)
    parser.add_argument("--update_u_with", type=str, choices=["auto", "mean", "increment"], default="auto")
    parser.add_argument("--update_xs_scheme", type=str, choices=["all_at_once", "one_by_one"], default="all_at_once")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--no_x_gate", action="store_true")
    parser.add_argument("--housing_data_home", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None, help="demo | housing | xor | two_moon")
    parser.add_argument("--two_moons_noise", type=float, default=0.12)
    parser.add_argument("--save_vis_path", type=str, default=None)
    parser.add_argument("--visualization_grid_steps", type=int, default=220)
    parser.add_argument("--no_visualization", action="store_true")
    parser.add_argument(
        "--barlow",
        dest="barlow_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable/disable Barlow Twins. Default: auto-enable when --barlow_lr > 0.",
    )
    parser.add_argument("--barlow_lr", type=float, default=0.0,
                        help="Barlow Twins decorrelation learning rate (0 = disabled)")
    parser.add_argument("--barlow_lam", type=float, default=0.005,
                        help="Barlow Twins off-diagonal penalty weight lambda")
    parser.add_argument("--parttern", default="demo")
    # ---- MNIST runs (--dataset mnist) ----
    parser.add_argument("--mnist_data_dir", type=str, default=None,
                        help="Folder holding MNIST/raw (default: <repo>/data)")
    parser.add_argument("--eval_batch_size", type=int, default=1000)
    parser.add_argument("--ws_lr_decay", type=float, default=1.0,
                        help="Per-epoch weight-lr decay factor (official PDM: 0.95); MNIST path only")
    parser.add_argument("--out_dir", type=str, default=None, help="MNIST path: where to write history.csv / summary.json")
    parser.add_argument("--save_model", type=str, default=None, help="MNIST path: save the final state_dict here")
    parser.add_argument("--shuffle_train_labels", action="store_true", help="MNIST path: sanity check with permuted training labels")
    # ---- Opt-in parity switches: each one switches one difference to the PDM / threeq_clean behaviour ----
    parser.add_argument("--x_lr", type=float, default=0.1,
                        help="Increment step size (increment_when_update_u_with_increment); MNIST path only")
    parser.add_argument("--x_lr_rule", type=str, default="constant",
                        choices=["constant", "divide_by_loop_index", "divide_by_slow_loop_index"])
    parser.add_argument("--x_lr_stop", type=float, default=0.02)
    parser.add_argument("--x_lr_decay_multiplier", type=float, default=0.01)
    parser.add_argument("--no_eb_gate", action="store_true",
                        help="Do not multiply the backward error by gate(u) in increment mode")
    parser.add_argument("--no_post_gate", action="store_true",
                        help="Do not gate hidden post-synaptic errors by gate(x) in the weight update")
    parser.add_argument("--gate_output_post", action="store_true",
                        help="With post gating on, also gate the output layer (PDM use_gating=True)")
    parser.add_argument("--output_relu", action="store_true", help="Apply ReLU to the output layer in free inference")
    parser.add_argument("--reset_before_learn", action="store_true", help="Zero hidden states before each learn()")
    parser.add_argument("--refresh_vs", action="store_true",
                        help="Recompute v_f / v_b from the final relaxed state before the weight update")
    parser.add_argument("--mean_dw", action="store_true", help="Batch-mean instead of batch-sum weight gradients")
    parser.add_argument("--ws_lr_ff", type=float, default=None, help="Separate forward weight lr (default: --ws_lr)")
    parser.add_argument("--ws_lr_fb", type=float, default=None, help="Separate backward weight lr (default: --ws_lr)")
    parser.add_argument("--no_input_feedback_update", action="store_true", help="Never update W_b(0), as PDM")
    parser.add_argument("--weight_init", type=str, default="default", choices=["default", "xavier_uniform"])
    args = parser.parse_args()
    dataset_name = _resolve_dataset_name(args)
    if dataset_name == "demo":
        run_demo(args)
    elif dataset_name == "mnist":
        _maybe_apply_dataset_defaults(args, dataset_name)
        train_ds, val_ds, test_ds, input_dim, output_dim, meta = build_mnist_datasets(args.mnist_data_dir)
        dataset_bundle = {
            "name": "mnist",
            "task_type": "classification",
            "train_dataset": train_ds,
            "val_dataset": val_ds,
            "test_dataset": test_ds,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "meta": meta,
        }
        _maybe_adjust_dims(args, input_dim, output_dim, dataset_name=dataset_name)
        train_mnist(args, dataset_bundle)
    else:
        _maybe_apply_dataset_defaults(args, dataset_name)
        dataset_bundle = _prepare_dataset_bundle(args, dataset_name)
        _maybe_adjust_dims(
            args,
            dataset_bundle["input_dim"],
            dataset_bundle["output_dim"],
            dataset_name=dataset_name,
        )
        train_epoch(args, dataset_bundle)
