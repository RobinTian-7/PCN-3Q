"""JEPA-style single-phase anti-collapse for 3Q / PDM (v2).

VICReg as published has three terms: Variance, Invariance (two views must agree) and Covariance.
`anti_collapse.VICRegHook` implements only V and C. This module adds the part JEPA builds on the
invariance term, while keeping 3Q's locality (no free phase, no contrastive phase subtraction,
no backprop across layers):

1. Two views in one relaxation. Each training batch x is presented as [x_a; x_b] with x_a = x and
   x_b = aug(x) (Gaussian noise or random masking), both with the label clamped. Rows do not interact
   during 3Q relaxation, so this equals two relaxations run side by side; batch statistics (VICReg,
   SIGReg) see both views, and the weight update averages over 2B rows.

2. Latent prediction through a predictor. For each hidden layer l a linear predictor P^(l)
   (initialised to I) maps one view's relaxed state to the target of the other view:

       L_pred = (1 / 2) || P^(l) x^(l)_row - t^(l)_other(row) ||^2        (per row)
       s_pred = -dL_pred/dx^(l) = -(P^(l) x^(l) - t) P^(l)                   (row-batch form)
       dP     = eta_P (t - P x)^T x / (2B (mean ||x||^2 + eps))            (normalised delta rule)

3. EMA target encoder with stop-gradient. Targets are a feed-forward sweep of the other view through an
   exponential moving average of the forward weights (no relaxation, no label):

       t^(0) = x_other,  t^(l) = f(W_bar_f^(l-1) t^(l-1)),   W_bar_f <- tau W_bar_f + (1 - tau) W_f

   `target_mode="online"` uses the stop-gradient relaxed state of the other view instead (SimSiam-style).

4. A batch-statistics term `stat_reg` (any reg_fn-style hook, e.g. VICRegHook for V+C, or SIGRegHook
   below, LeJEPA's sketched isotropic Gaussian regulariser) added to the same signal.

The total post-synaptic signal s^(l) = w_pred s_pred + s_stat enters the forward-weight update through
the existing reg_fn interface:  dW_f^(l-1) += reg_lr * mean_rows(s^(l) x^(l-1)^T). Every term depends only
on layer l's own state, layer l's predictor and layer l's target. predict() is the unchanged parent
method, i.e. free inference on a single clean view.

SIGReg (LeJEPA, Balestriero & LeCun 2025), used by SIGRegHook:

    z = u^(l) / sigma (optionally centred),  p_m = z a_m with a_m uniform on the unit sphere, m = 1..M
    EP(p) = B * int |phi_emp(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt       (Epps-Pulley statistic)
    L_sig = (1/M) sum_m EP(p_m),   s_sig = -dL_sig/du^(l)  (autograd on layer l's state only)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from .model import ThreeQNetwork


# ---------------------------------------------------------------------------
# SIGReg: sketched isotropic Gaussian regularisation (LeJEPA)
# ---------------------------------------------------------------------------


def _ep_weights(t_max: float, n_points: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quadrature knots t on [0, t_max], N(0,1) characteristic function phi(t), and weights.

    The integrand is even in t, so int_{-T}^{T} = 2 int_0^T; trapezoid rule with Gaussian window exp(-t^2/2).
    """
    t = torch.linspace(0.0, t_max, n_points, device=device, dtype=dtype)
    dt = t_max / (n_points - 1)
    trap = torch.full((n_points,), 2.0 * dt, device=device, dtype=dtype)
    trap[0] = dt
    trap[-1] = dt
    phi = torch.exp(-0.5 * t * t)
    return t, phi, trap * phi


def epps_pulley(proj: torch.Tensor, *, t_max: float = 3.0, n_points: int = 17) -> torch.Tensor:
    """Epps-Pulley statistic of each column of `proj` [N, M] against N(0, 1). Returns [M]."""
    if proj.dim() != 2:
        raise ValueError(f"proj must be [N, M], got {tuple(proj.shape)}.")
    n = proj.shape[0]
    t, phi, w = _ep_weights(t_max, n_points, proj.device, proj.dtype)
    xt = proj.unsqueeze(-1) * t  # [N, M, T]
    cos_m = torch.cos(xt).mean(dim=0)  # [M, T]
    sin_m = torch.sin(xt).mean(dim=0)
    err = (cos_m - phi) ** 2 + sin_m**2
    return float(n) * (err @ w)


def random_directions(dim: int, num: int, *, generator: torch.Generator | None, device, dtype) -> torch.Tensor:
    """[dim, num] matrix whose columns are uniform on the unit sphere."""
    a = torch.randn(dim, num, generator=generator, device=device, dtype=dtype)
    return a / a.norm(dim=0, keepdim=True).clamp_min(1e-12)


def sigreg_loss(
    z: torch.Tensor,
    directions: torch.Tensor,
    *,
    t_max: float = 3.0,
    n_points: int = 17,
) -> torch.Tensor:
    """Mean Epps-Pulley statistic of z [B, D] projected on `directions` [D, M]."""
    return epps_pulley(z @ directions, t_max=t_max, n_points=n_points).mean()


def sigreg_signal(
    state: torch.Tensor,
    directions: torch.Tensor,
    *,
    target_std: float,
    center: bool = False,
    t_max: float = 3.0,
    n_points: int = 17,
) -> tuple[torch.Tensor, float]:
    """Return (-dL_sig/d state, L_sig) for one layer, using autograd on that layer's state only."""
    s = state.detach().clone().requires_grad_(True)
    z = s / target_std
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    loss = sigreg_loss(z, directions, t_max=t_max, n_points=n_points)
    (grad,) = torch.autograd.grad(loss, s)
    return -grad.detach(), float(loss.detach().item())


@dataclass
class SIGRegHook:
    """`reg_fn(xs, us)` hook applying SIGReg to every hidden layer (drop-in alternative to VICRegHook).

    The raw gradient of L_sig w.r.t. one entry is O(1 / sqrt(D M)); it is multiplied by D so the
    per-entry signal is O(1) like a dendritic error, then clamped to +-max_signal_norm.
    """

    target_std: float = 0.5
    num_slices: int = 64
    state_source: str = "u"
    center: bool = False
    t_max: float = 3.0
    n_points: int = 17
    scale_by_d: bool = True
    max_signal_norm: float | None = 5.0
    seed: int = 0
    last_losses: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state_source not in ("x", "u"):
            raise ValueError(f"state_source must be 'x' or 'u', got {self.state_source!r}.")
        self._gen: torch.Generator | None = None

    def _generator(self, device: torch.device) -> torch.Generator:
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device).manual_seed(self.seed)
        return self._gen

    def layer_signal(self, layer: int, state: torch.Tensor) -> torch.Tensor:
        if state.shape[0] < 2:
            return torch.zeros_like(state)
        dirs = random_directions(
            state.shape[1], self.num_slices,
            generator=self._generator(state.device), device=state.device, dtype=state.dtype,
        )
        sig, loss = sigreg_signal(
            state, dirs, target_std=self.target_std, center=self.center,
            t_max=self.t_max, n_points=self.n_points,
        )
        self.last_losses[layer] = loss
        if self.scale_by_d:
            sig = sig * float(state.shape[1])
        if self.max_signal_norm is not None:
            sig = sig.clamp(-self.max_signal_norm, self.max_signal_norm)
        return sig

    def __call__(self, xs: list[torch.Tensor], us: list[torch.Tensor]) -> dict[int, torch.Tensor]:
        states = us if self.state_source == "u" else xs
        return {l: self.layer_signal(l, states[l]) for l in range(1, len(states) - 1)}


# ---------------------------------------------------------------------------
# Two-view JEPA 3Q network
# ---------------------------------------------------------------------------


@dataclass
class JEPAConfig:
    """Switches and hyperparameters of the two-view latent-prediction rule. Defaults = full method."""

    two_views: bool = True
    augment: str = "noise"            # "noise" (x + std * eps) or "mask" (drop entries with prob p)
    aug_strength: float = 0.2
    w_pred: float = 1.0               # weight of s_pred; 0 disables the prediction term
    predictor: str = "linear"         # "linear" (learned P, init identity) or "identity" (P = I fixed)
    predictor_lr: float = 0.05        # eta_P of the normalised delta rule
    target_mode: str = "ema"          # "ema" (feed-forward EMA target encoder) or "online" (sg relaxed state)
    ema_decay: float = 0.99
    max_signal_norm: float | None = 5.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.augment not in ("noise", "mask"):
            raise ValueError(f"augment must be 'noise' or 'mask', got {self.augment!r}.")
        if self.predictor not in ("linear", "identity"):
            raise ValueError(f"predictor must be 'linear' or 'identity', got {self.predictor!r}.")
        if self.target_mode not in ("ema", "online"):
            raise ValueError(f"target_mode must be 'ema' or 'online', got {self.target_mode!r}.")
        if not 0.0 <= self.ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {self.ema_decay}.")
        if (self.w_pred > 0.0) and not self.two_views:
            raise ValueError("the prediction term needs two_views=True.")


class JEPAThreeQNetwork(ThreeQNetwork):
    """ThreeQNetwork whose learn() runs the two-view JEPA rule; predict() is the unchanged parent method."""

    def __init__(
        self,
        dims: Sequence[int],
        *,
        jepa: JEPAConfig | None = None,
        stat_reg=None,
        **kwargs,
    ) -> None:
        """`stat_reg` is any reg_fn-style hook (e.g. VICRegHook or SIGRegHook) whose per-layer signal is
        added to the prediction signal; it sees the states of both views."""
        if kwargs.get("reg_fn") is not None:
            raise ValueError("JEPAThreeQNetwork supplies its own reg_fn; pass statistics hooks as stat_reg.")
        super().__init__(dims, **kwargs)
        self.jepa = jepa if jepa is not None else JEPAConfig()
        self.stat_reg = stat_reg
        cfg = self.jepa
        self._aug_gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        hidden = range(1, self.num_layers - 1)
        dtype = self.forward_layers[0].weight.dtype
        self.predictors: dict[int, torch.Tensor] = {
            l: torch.eye(self.dims[l], device=self.device, dtype=dtype) for l in hidden
        }
        self.target_weights: list[torch.Tensor] = [
            layer.weight.detach().clone() for layer in self.forward_layers
        ]
        self._targets: dict[int, torch.Tensor] = {}
        self.last_jepa_stats: dict[str, float] = {}

    # -- views and targets ---------------------------------------------------

    @torch.no_grad()
    def make_view(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.jepa
        if cfg.augment == "noise":
            eps = torch.randn(x.shape, generator=self._aug_gen, device=x.device, dtype=x.dtype)
            return x + cfg.aug_strength * eps
        keep = torch.rand(x.shape, generator=self._aug_gen, device=x.device, dtype=x.dtype)
        return x * (keep >= cfg.aug_strength).to(x.dtype)

    @torch.no_grad()
    def target_encode(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        """Feed-forward sweep through the EMA forward weights: t^(l) = f(W_bar^(l-1) t^(l-1))."""
        out: dict[int, torch.Tensor] = {}
        h = x
        for l in range(1, self.num_layers - 1):
            h = self.hidden_act.fn(h @ self.target_weights[l - 1].T)
            out[l] = h
        return out

    @torch.no_grad()
    def reset_targets(self) -> None:
        """Copy the current forward weights into the EMA target encoder and reset predictors to I
        (call after loading weights into an existing network)."""
        for wbar, layer in zip(self.target_weights, self.forward_layers):
            wbar.copy_(layer.weight.detach())
        for P in self.predictors.values():
            P.copy_(torch.eye(P.shape[0], device=P.device, dtype=P.dtype))

    @torch.no_grad()
    def _ema_update(self) -> None:
        tau = self.jepa.ema_decay
        for wbar, layer in zip(self.target_weights, self.forward_layers):
            wbar.mul_(tau).add_(layer.weight.detach(), alpha=1.0 - tau)

    # -- the hook --------------------------------------------------------------

    def _jepa_hook(self, xs: list[torch.Tensor], us: list[torch.Tensor]) -> dict[int, torch.Tensor]:
        cfg = self.jepa
        signals: dict[int, torch.Tensor] = {}
        pred_losses: list[float] = []
        stat_signals = self.stat_reg(xs, us) if self.stat_reg is not None else None
        for l in range(1, self.num_layers - 1):
            x_l = xs[l].detach()
            total = torch.zeros_like(x_l)

            if cfg.w_pred > 0.0:
                n = x_l.shape[0]
                half = n // 2
                if cfg.target_mode == "ema":
                    t = self._targets[l]
                else:  # stop-gradient relaxed state of the other view
                    t = torch.cat([x_l[half:], x_l[:half]], dim=0)
                with torch.no_grad():
                    P = self.predictors[l]
                    err = x_l @ P.T - t                        # [n, D]
                    s_pred = -(err @ P)                        # -dL/dx, L = 0.5 * ||P x - t||^2 per row
                    pred_losses.append(float(0.5 * (err**2).sum(dim=1).mean().item()))
                    if cfg.predictor == "linear":
                        norm = (x_l**2).sum(dim=1).mean() + 1e-6
                        P.add_((-err).T @ x_l, alpha=cfg.predictor_lr / (float(n) * float(norm)))
                total = total + cfg.w_pred * s_pred

            if stat_signals is not None and l in stat_signals:
                total = total + stat_signals[l].detach()

            if cfg.max_signal_norm is not None:
                total = total.clamp(-cfg.max_signal_norm, cfg.max_signal_norm)
            signals[l] = total

        self.last_jepa_stats = {
            "pred_loss": sum(pred_losses) / len(pred_losses) if pred_losses else 0.0,
        }
        return signals

    # -- learning ------------------------------------------------------------------

    def learn(  # type: ignore[override]
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        *,
        num_steps: int | None = None,
        reset_state: bool | None = None,
        reg_fn=None,
        lr_ff: Sequence[float] | None = None,
        lr_fb: Sequence[float] | None = None,
        reg_lr: float | None = None,
    ) -> float:
        if reg_fn is not None:
            raise ValueError("JEPAThreeQNetwork supplies its own reg_fn; do not pass one.")
        cfg = self.jepa
        x = self._prepare_tensor(inputs, self.dims[0], "inputs")
        y = self._prepare_tensor(targets, self.dims[-1], "targets")
        if cfg.two_views:
            xb = self.make_view(x)
            x_in = torch.cat([x, xb], dim=0)
            y_in = torch.cat([y, y], dim=0)
            if cfg.w_pred > 0.0 and cfg.target_mode == "ema":
                # row i of view a is paired with the target of view b and vice versa
                x_other = torch.cat([xb, x], dim=0)
                self._targets = self.target_encode(x_other)
        else:
            x_in, y_in = x, y
        hook = self._jepa_hook if (cfg.w_pred > 0.0 or self.stat_reg is not None) else None
        energy = super().learn(
            x_in, y_in, num_steps=num_steps, reset_state=reset_state,
            reg_fn=hook, lr_ff=lr_ff, lr_fb=lr_fb, reg_lr=reg_lr,
        )
        if cfg.w_pred > 0.0 and cfg.target_mode == "ema":
            self._ema_update()
        self._targets = {}
        return energy
