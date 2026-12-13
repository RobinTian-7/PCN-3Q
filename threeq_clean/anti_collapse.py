"""Single-phase local anti-collapse mechanisms for 3Q / Predictive Dendrite Models.

Strictly single-phase (no free phase, no two-phase contrastive subtraction, no global backprop):
  - Scheme A (`VICRegHook`): Local hidden-layer variance floor + covariance decorrelation
    injected via `ThreeQNetwork.update_weights(reg_fn=...)`.
  - Scheme B (`SinglePhaseLateralEntropyDrive`): Local online EMA mean/covariance lateral
    dynamics drive inspired by `ContrastivePredictiveErrorPropagationFullClamp.py` (lines 236-249),
    stripped of the free phase and contrastive phase difference to preserve temporal locality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


# ---------------------------------------------------------------------------
# Scheme A: VICReg / JEPA local weight regularization via reg_fn(xs, us)
# ---------------------------------------------------------------------------


def vicreg_variance_loss(
    z: torch.Tensor,
    *,
    target_std: float = 0.1,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg variance hinge loss:
        L_var(Z) = (1 / D) * sum_{j=1..D} max(0, target_std - sqrt(Var(Z_{:, j}) + eps)).
    """
    if z.dim() != 2:
        raise ValueError(f"Expected 2D tensor [B, D], got shape {tuple(z.shape)}.")
    if z.shape[0] < 2:
        return z.new_zeros(())
    var = z.var(dim=0, unbiased=False)
    std = torch.sqrt(var + eps)
    return torch.relu(target_std - std).mean()


def vicreg_covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """VICReg covariance decorrelation loss:
        L_cov(Z) = (1 / D) * sum_{i != j} Cov(Z)_{ij}^2.
    """
    if z.dim() != 2:
        raise ValueError(f"Expected 2D tensor [B, D], got shape {tuple(z.shape)}.")
    batch_size, dim = z.shape
    if batch_size < 2 or dim < 2:
        return z.new_zeros(())
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(batch_size - 1)
    # Zero diagonal without in-place mutation of autograd graph
    eye = torch.eye(dim, device=z.device, dtype=z.dtype)
    off_diag = cov * (1.0 - eye)
    return off_diag.pow(2).sum() / float(dim)


def vicreg_analytical_descent_signal(
    z: torch.Tensor,
    *,
    lam_var: float = 1.0,
    lam_cov: float = 1.0,
    target_std: float = 0.1,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Exact closed-form negative gradient -d/dZ (lam_var * L_var + lam_cov * L_cov).

    Returns a tensor of shape [B, D] pointing in the strict descent direction of
    the VICReg objective (i.e., ascent direction for post-synaptic activity in 3Q).
    """
    batch_size, dim = z.shape
    signal = torch.zeros_like(z)
    if batch_size < 2:
        return signal

    z_centered = z - z.mean(dim=0, keepdim=True)

    if lam_var > 0.0:
        var = (z_centered * z_centered).mean(dim=0)
        std = torch.sqrt(var + eps)
        active = (std < target_std).to(z.dtype)
        # dL_var/dZ_{b,j} = -(1 / (B * D)) * 1[std_j < gamma] * z_centered_{b,j} / std_j
        # So -dL_var/dZ_{b,j} = +(1 / (B * D)) * active_j * z_centered_{b,j} / std_j
        var_descent = (active / (float(batch_size * dim) * std)) * z_centered
        signal = signal + lam_var * var_descent

    if lam_cov > 0.0 and dim >= 2:
        denom = float(batch_size - 1)
        cov = (z_centered.T @ z_centered) / denom
        eye = torch.eye(dim, device=z.device, dtype=z.dtype)
        cov_off = cov * (1.0 - eye)
        # dL_cov/dZ = (4 / (D * (B - 1))) * z_centered @ cov_off
        # So -dL_cov/dZ = -(4 / (D * (B - 1))) * z_centered @ cov_off
        cov_descent = -(4.0 / (float(dim) * denom)) * (z_centered @ cov_off)
        signal = signal + lam_cov * cov_descent

    return signal


@dataclass
class VICRegHook:
    """Local VICReg / JEPA anti-collapse plugin compatible with `ThreeQNetwork(reg_fn=...)`.

    Signal sign convention (verified by unit tests):
        Returns `{layer_idx: -d/dZ (lam_var * L_var + lam_cov * L_cov) * scale}`
        so that `ThreeQNetwork.update_weights()` moves forward weights along the
        descent direction of L_var and L_cov (increasing variance above `target_std`
        and suppressing off-diagonal feature covariance).

    Args:
        lam_var: Weight on the variance-floor loss L_var.
        lam_cov: Weight on the covariance decorrelation loss L_cov.
        target_std: Desired per-neuron cross-sample std floor gamma.
        eps: Numerical stabilizer inside sqrt(var + eps).
        mode: Ablation switch in {"var+cov", "var_only", "cov_only", "none"}.
        layers: Specific hidden layer indices to regularize (default: all hidden layers 1..L-1).
        state_source: "x" (post-activation) or "u" (pre-activation).
        scale_by_bd: If True, rescales exact negative gradient by B * D so the per-sample
            signal magnitude matches O(1) dendritic errors independent of batch size B and width D.
        use_autograd: If True, computes -grad via local torch.autograd.grad (no cross-layer backprop);
            if False, uses the algebraically identical closed-form analytical formula.
        max_signal_norm: Optional per-element clamp magnitude for numerical safety.
    """

    lam_var: float = 1.0
    lam_cov: float = 1.0
    target_std: float = 0.1
    eps: float = 1e-4
    mode: str = "var+cov"
    layers: Sequence[int] | None = None
    state_source: str = "x"
    scale_by_bd: bool = True
    use_autograd: bool = False
    max_signal_norm: float | None = 5.0

    def __post_init__(self) -> None:
        if self.mode not in ("var+cov", "var_only", "cov_only", "none"):
            raise ValueError(
                f"mode must be one of 'var+cov', 'var_only', 'cov_only', 'none', got {self.mode!r}."
            )
        if self.state_source not in ("x", "u"):
            raise ValueError(f"state_source must be 'x' or 'u', got {self.state_source!r}.")
        self.last_losses: dict[int, dict[str, float]] = {}

    def effective_weights(self) -> tuple[float, float]:
        if self.mode == "none":
            return 0.0, 0.0
        if self.mode == "var_only":
            return float(self.lam_var), 0.0
        if self.mode == "cov_only":
            return 0.0, float(self.lam_cov)
        return float(self.lam_var), float(self.lam_cov)

    def __call__(
        self,
        xs: list[torch.Tensor],
        us: list[torch.Tensor],
    ) -> dict[int, torch.Tensor]:
        eff_var, eff_cov = self.effective_weights()
        if eff_var <= 0.0 and eff_cov <= 0.0:
            self.last_losses = {}
            return {}

        states = xs if self.state_source == "x" else us
        num_layers = len(states)
        target_layers = (
            list(range(1, num_layers - 1))
            if self.layers is None
            else [int(l) for l in self.layers]
        )

        signals: dict[int, torch.Tensor] = {}
        losses_log: dict[int, dict[str, float]] = {}

        for l in target_layers:
            if not (1 <= l < num_layers - 1):
                raise ValueError(f"VICRegHook expects hidden layer index in 1..{num_layers - 2}, got {l}.")
            z_raw = states[l]
            batch_size, dim = z_raw.shape
            if batch_size < 2:
                signals[l] = torch.zeros_like(z_raw)
                continue

            if self.use_autograd:
                z = z_raw.detach().clone().requires_grad_(True)
                l_var = vicreg_variance_loss(z, target_std=self.target_std, eps=self.eps)
                l_cov = vicreg_covariance_loss(z)
                total = eff_var * l_var + eff_cov * l_cov
                if total.requires_grad:
                    (grad_z,) = torch.autograd.grad(total, z)
                    sig = -grad_z.detach()
                else:
                    sig = torch.zeros_like(z_raw)
                l_var_val = float(l_var.detach().item())
                l_cov_val = float(l_cov.detach().item())
            else:
                with torch.no_grad():
                    l_var_val = float(
                        vicreg_variance_loss(z_raw, target_std=self.target_std, eps=self.eps).item()
                    )
                    l_cov_val = float(vicreg_covariance_loss(z_raw).item())
                    sig = vicreg_analytical_descent_signal(
                        z_raw,
                        lam_var=eff_var,
                        lam_cov=eff_cov,
                        target_std=self.target_std,
                        eps=self.eps,
                    )

            if self.scale_by_bd:
                sig = sig * float(batch_size * dim)
            if self.max_signal_norm is not None:
                sig = torch.clamp(sig, -self.max_signal_norm, self.max_signal_norm)

            signals[l] = sig
            losses_log[l] = {
                "var_loss": l_var_val,
                "cov_loss": l_cov_val,
                "total_loss": eff_var * l_var_val + eff_cov * l_cov_val,
            }

        self.last_losses = losses_log
        return signals


# ---------------------------------------------------------------------------
# Scheme B: Single-Phase Lateral Entropy Drive (neural dynamics level)
# ---------------------------------------------------------------------------


class SinglePhaseLateralEntropyDrive:
    """Single-phase local lateral variance-expansion & covariance-inhibition dynamics.

    Adapted from `third_party/PDM/contrastive_pdm/src/ContrastivePredictiveErrorPropagationFullClamp.py`
    (lines 236-249 & 439-454), strictly removing the free phase and contrastive subtraction:
      - Online EMA running mean mu^(l) and covariance C^(l) are updated solely from the
        single clamped phase after relaxation.
      - During hidden-layer relaxation, each layer receives local lateral drive:
            y_bar = x - mu
            D_reg = diag(C) + epsilon
            O     = C - diag(diag(C))
            drive = strength * (var_weight * (y_bar / D_reg)
                                - cov_weight * ((y_bar / D_reg) @ O.T) / D_reg)
    """

    def __init__(
        self,
        dims: Sequence[int],
        *,
        strength: float = 0.02,
        ema_decay: float = 0.99,
        epsilon: float = 0.1,
        var_weight: float = 1.0,
        cov_weight: float = 1.0,
        centered_cov: bool = True,
        apply_in_predict: bool = True,
        clip_drive: float | None = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.dims = [int(d) for d in dims]
        self.strength = float(strength)
        self.ema_decay = float(ema_decay)
        self.epsilon = float(epsilon)
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.centered_cov = bool(centered_cov)
        self.apply_in_predict = bool(apply_in_predict)
        self.clip_drive = clip_drive
        self.device = torch.device(device)

        # Running local statistics per hidden layer index l in 1..L-1
        self.mu: dict[int, torch.Tensor] = {}
        self.cov: dict[int, torch.Tensor] = {}
        self.initialized: dict[int, bool] = {}
        self.reset_stats()

    @torch.no_grad()
    def reset_stats(self) -> None:
        self.mu.clear()
        self.cov.clear()
        self.initialized.clear()
        for l in range(1, len(self.dims) - 1):
            d = self.dims[l]
            self.mu[l] = torch.zeros(d, device=self.device)
            self.cov[l] = torch.zeros(d, d, device=self.device)
            self.initialized[l] = False

    def _ensure_device(self, layer_idx: int, ref: torch.Tensor) -> None:
        if self.mu[layer_idx].device != ref.device or self.mu[layer_idx].dtype != ref.dtype:
            self.mu[layer_idx] = self.mu[layer_idx].to(device=ref.device, dtype=ref.dtype)
            self.cov[layer_idx] = self.cov[layer_idx].to(device=ref.device, dtype=ref.dtype)

    @torch.no_grad()
    def __call__(
        self,
        layer_idx: int,
        x_layer: torch.Tensor,
        *,
        clamp_output: bool,
    ) -> torch.Tensor:
        """Compute lateral entropy drive for hidden layer `layer_idx` during neural relaxation."""
        if layer_idx not in self.mu or self.strength == 0.0:
            return torch.zeros_like(x_layer)
        if (not clamp_output) and (not self.apply_in_predict):
            return torch.zeros_like(x_layer)

        self._ensure_device(layer_idx, x_layer)
        mu_l = self.mu[layer_idx]
        c_l = self.cov[layer_idx]

        # Centered activity y_bar [B, D]
        y_bar = x_layer - mu_l.unsqueeze(0)
        diag_c = torch.diagonal(c_l)
        d_reg = torch.clamp(diag_c, min=0.0) + self.epsilon  # [D]

        scaled = y_bar / d_reg.unsqueeze(0)
        drive = torch.zeros_like(x_layer)

        if self.var_weight != 0.0:
            drive = drive + self.var_weight * scaled

        if self.cov_weight != 0.0:
            off_c = c_l - torch.diag(diag_c)
            # Row-batch equivalent of (O_y @ (y_bar / D_reg)) / D_reg
            inhib = (scaled @ off_c.T) / d_reg.unsqueeze(0)
            drive = drive - self.cov_weight * inhib

        drive = self.strength * drive
        if self.clip_drive is not None:
            drive = torch.clamp(drive, -self.clip_drive, self.clip_drive)
        return drive

    @torch.no_grad()
    def update_stats(self, xs: Sequence[torch.Tensor]) -> None:
        """Update online EMA mean mu^(l) and covariance C^(l) from the single clamped phase."""
        lam = self.ema_decay
        for l in self.mu:
            x_l = xs[l].detach()
            self._ensure_device(l, x_l)
            batch_size = x_l.shape[0]
            if batch_size == 0:
                continue

            batch_mu = x_l.mean(dim=0)
            if self.centered_cov:
                ref_mu = batch_mu if not self.initialized[l] else self.mu[l]
                x_centered = x_l - ref_mu.unsqueeze(0)
                batch_cov = (x_centered.T @ x_centered) / float(max(batch_size, 1))
            else:
                batch_cov = (x_l.T @ x_l) / float(max(batch_size, 1))

            if not self.initialized[l]:
                self.mu[l].copy_(batch_mu)
                self.cov[l].copy_(batch_cov)
                self.initialized[l] = True
            else:
                self.mu[l].mul_(lam).add_(batch_mu, alpha=1.0 - lam)
                self.cov[l].mul_(lam).add_(batch_cov, alpha=1.0 - lam)
