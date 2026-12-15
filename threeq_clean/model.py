"""Modular PyTorch implementation of the 3Q / Predictive Dendrite Model (PDM).

Reference blueprints:
  1. third_party/PDM/xor/firing_rate_xor.py (ThreeQXORModel, mean relaxation)
  2. third_party/PDM/contrastive_pdm/src/PredictiveErrorPropagationFullClampNoFreePhase.py
     (incremental relaxation, decoupled ff/fb learning rates, Xavier init, no free phase)

Key fixes over legacy threeq/ThreeQ_predictive_demo.py:
  - Weight updates strictly average over the batch: (post.T @ pre) / B (never batch sum).
  - Energy sums strictly over valid prediction layers:
      E = sum_{l=1..L} MSE(x^(l), v_f^(l)) + sum_{l=0..L-1} MSE(x^(l), v_b^(l)).
  - Explicit state reset control before learn() and predict(), plus post-relaxation
    refresh of v_f / v_b before weight updates or energy evaluation.
  - Increment relaxation follows the official local gradient without spuriously gating
    the backward dendritic error term by gate(u).
  - Clean anti-collapse plugin hook `reg_fn(xs, us)` in `update_weights()` for JEPA,
    VICReg, or Barlow Twins integration without editing 3Q internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Union

import torch
import torch.nn as nn

from .activations import ActivationSpec, get_activation_spec
from .diagnostics import CollapseDiagnostics, compute_collapse_diagnostics

# Return types accepted from an anti-collapse regularizer hook `reg_fn(xs, us)`:
#   - None: no regularization term applied
#   - dict[int, Tensor]: maps layer index l (1 <= l <= L-1) -> extra post-synaptic signal [B, d_l]
#     (ascent direction on post-synaptic activation, i.e., -dL_reg / dx^(l))
#   - Sequence[Tensor | None]: length L-1 (hidden layers 1..L-1) or length L+1 (all layers 0..L)
#   - dict[str, dict[int, Tensor]]: explicit {"ff": {l: sig}, "fb": {l: sig}}
HookReturn = Union[
    None,
    Mapping[int, torch.Tensor],
    Mapping[str, Mapping[int, torch.Tensor]],
    Sequence[torch.Tensor | None],
]
AntiCollapseHook = Callable[[list[torch.Tensor], list[torch.Tensor]], HookReturn]
LateralDynamicsHook = Callable[..., torch.Tensor]


@dataclass
class ThreeQConfig:
    """Configuration container for ThreeQNetwork."""

    dims: Sequence[int]
    lr_ff: float | Sequence[float] = 0.005
    lr_fb: float | Sequence[float] = 0.001
    gamma_f: float = 0.5
    gamma_b: float = 0.5
    update_u_with: str = "increment"           # "mean" or "increment"
    update_scheme: str = "sequential"          # "sequential" (official PDM) or "synchronous"
    x_lr: float = 0.6                          # neural_lr_start for increment mode
    x_lr_stop: float = 0.02                    # minimum neural_lr when decaying
    x_lr_rule: str = "constant"                # "constant", "divide_by_loop_index", "divide_by_slow_loop_index"
    x_lr_decay_multiplier: float = 0.01
    num_inference_steps: int = 20
    activation: str = "relu"                   # hidden layer activation
    output_activation: str = "identity"        # output layer activation during free inference
    use_gating: bool = False                   # gate post-synaptic error by f'(x)
    gate_output: bool = True                   # when use_gating=True, also gate output layer by output_act'(x_L)
    weight_init: str = "xavier_uniform"        # "xavier_uniform", "xavier_normal", "kaiming_uniform", "normal"
    init_scale: float = 1.0
    state_init: str = "zeros"                  # "zeros", "forward", "random"
    state_init_std: float = 0.01
    reset_before_learn: bool = True
    reset_before_predict: bool = True
    update_input_feedback: bool = True         # whether to also update W_b^(0): x^(1) -> v_b^(0)
    scale_error_by_gamma: bool = False         # if True, multiply e_f by 2*gamma_f and e_b by 2*gamma_b
    weight_decay: float = 0.0
    reg_lr: float | None = None                # step size for reg_fn signals; defaults to lr_ff[l-1]
    reg_apply_to_fb: bool = False              # whether plain {l: sig} reg_fn also updates W_b^(l)
    gate_reg_signal: bool = False              # keep False so anti-collapse signals can revive dead units
    bias: bool = False


def _expand_per_layer_lr(lr: float | Sequence[float], num_connections: int, name: str) -> list[float]:
    if isinstance(lr, (int, float)):
        val = float(lr)
        if val < 0.0:
            raise ValueError(f"{name} must be non-negative, got {val}.")
        return [val] * num_connections
    vals = [float(v) for v in lr]
    if len(vals) != num_connections:
        raise ValueError(f"{name} must have length {num_connections}, got {len(vals)}.")
    if any(v < 0.0 for v in vals):
        raise ValueError(f"{name} entries must be non-negative, got {vals}.")
    return vals


class ThreeQNetwork(nn.Module):
    """Fully-connected 3Q / Predictive Dendrite Model supporting arbitrary depth and width.

    Conventions (row-batch, standard PyTorch):
      - Layer activations `xs[l]` and pre-activations `us[l]` have shape `[B, dims[l]]`.
      - Forward layer `forward_layers[l]` maps layer `l -> l+1` with weight `[dims[l+1], dims[l]]`,
        producing `vfs[l+1] = forward_layers[l](xs[l])`.
      - Backward layer `backward_layers[l]` maps layer `l+1 -> l` with weight `[dims[l], dims[l+1]]`,
        producing `vbs[l] = backward_layers[l](xs[l+1])`.
    """

    def __init__(
        self,
        dims: Sequence[int],
        *,
        lr_ff: float | Sequence[float] = 0.005,
        lr_fb: float | Sequence[float] = 0.001,
        gamma_f: float = 0.5,
        gamma_b: float | None = None,
        update_u_with: str = "increment",
        update_scheme: str = "sequential",
        x_lr: float = 0.6,
        x_lr_stop: float = 0.02,
        x_lr_rule: str = "constant",
        x_lr_decay_multiplier: float = 0.01,
        num_inference_steps: int = 20,
        activation: str | ActivationSpec = "relu",
        output_activation: str | ActivationSpec = "identity",
        use_gating: bool = False,
        gate_output: bool = True,
        weight_init: str = "xavier_uniform",
        init_scale: float = 1.0,
        state_init: str = "zeros",
        state_init_std: float = 0.01,
        reset_before_learn: bool = True,
        reset_before_predict: bool = True,
        update_input_feedback: bool = True,
        scale_error_by_gamma: bool = False,
        weight_decay: float = 0.0,
        reg_fn: AntiCollapseHook | None = None,
        dynamics_fn: LateralDynamicsHook | None = None,
        reg_lr: float | None = None,
        reg_apply_to_fb: bool = False,
        gate_reg_signal: bool = False,
        bias: bool = False,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"dims must contain at least [input_dim, output_dim], got {dims}.")
        self.dims = [int(d) for d in dims]
        if any(d <= 0 for d in self.dims):
            raise ValueError(f"All layer dimensions must be positive, got {self.dims}.")

        self.num_layers = len(self.dims)
        self.num_connections = self.num_layers - 1

        self.gamma_f = float(gamma_f)
        self.gamma_b = float(1.0 - self.gamma_f if gamma_b is None else gamma_b)
        if self.gamma_f < 0.0 or self.gamma_b < 0.0 or (self.gamma_f + self.gamma_b) <= 0.0:
            raise ValueError(
                f"gamma_f ({self.gamma_f}) and gamma_b ({self.gamma_b}) must be >= 0 with positive sum."
            )

        if update_u_with not in ("mean", "increment"):
            raise ValueError(f"update_u_with must be 'mean' or 'increment', got {update_u_with!r}.")
        if update_scheme not in ("sequential", "synchronous"):
            raise ValueError(
                f"update_scheme must be 'sequential' or 'synchronous', got {update_scheme!r}."
            )
        if x_lr_rule not in ("constant", "divide_by_loop_index", "divide_by_slow_loop_index"):
            raise ValueError(f"Unsupported x_lr_rule: {x_lr_rule!r}.")
        if state_init not in ("zeros", "forward", "random"):
            raise ValueError(f"state_init must be 'zeros', 'forward', or 'random', got {state_init!r}.")
        if num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}.")

        self.lr_ff = _expand_per_layer_lr(lr_ff, self.num_connections, "lr_ff")
        self.lr_fb = _expand_per_layer_lr(lr_fb, self.num_connections, "lr_fb")
        self.update_u_with = update_u_with
        self.update_scheme = update_scheme
        self.x_lr = float(x_lr)
        self.x_lr_stop = float(x_lr_stop)
        self.x_lr_rule = x_lr_rule
        self.x_lr_decay_multiplier = float(x_lr_decay_multiplier)
        self.num_inference_steps = int(num_inference_steps)

        self.hidden_act = get_activation_spec(activation)
        self.output_act = get_activation_spec(output_activation)
        self.use_gating = bool(use_gating)
        self.gate_output = bool(gate_output)
        self.weight_init = weight_init
        self.init_scale = float(init_scale)
        self.state_init = state_init
        self.state_init_std = float(state_init_std)
        self.reset_before_learn = bool(reset_before_learn)
        self.reset_before_predict = bool(reset_before_predict)
        self.update_input_feedback = bool(update_input_feedback)
        self.scale_error_by_gamma = bool(scale_error_by_gamma)
        self.weight_decay = float(weight_decay)

        self.reg_fn = reg_fn
        self.dynamics_fn = dynamics_fn
        self.reg_lr = None if reg_lr is None else float(reg_lr)
        self.reg_apply_to_fb = bool(reg_apply_to_fb)
        self.gate_reg_signal = bool(gate_reg_signal)
        self.bias = bool(bias)
        self.device = torch.device(device)

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        self.forward_layers = nn.ModuleList(
            [
                nn.Linear(self.dims[l], self.dims[l + 1], bias=self.bias)
                for l in range(self.num_connections)
            ]
        )
        self.backward_layers = nn.ModuleList(
            [
                nn.Linear(self.dims[l + 1], self.dims[l], bias=self.bias)
                for l in range(self.num_connections)
            ]
        )
        # Local Hebbian updates run without autograd tracking on synaptic parameters.
        for p in self.parameters():
            p.requires_grad_(False)

        self._initialize_weights(weight_init, init_scale)
        self.to(self.device)

        # Dynamic neural state buffers (resized automatically per batch).
        self.batch_size = 0
        self.xs: list[torch.Tensor] = []
        self.us: list[torch.Tensor] = []
        self.vfs: list[torch.Tensor] = []
        self.vbs: list[torch.Tensor] = []
        self.efs: list[torch.Tensor] = []
        self.ebs: list[torch.Tensor] = []
        self.last_clamped_energy: float = 0.0
        self.last_clamped_hidden_energy: float = 0.0
        self.reset_state(batch_size=1, init_mode="zeros")

    @classmethod
    def from_config(
        cls,
        config: ThreeQConfig,
        *,
        reg_fn: AntiCollapseHook | None = None,
        dynamics_fn: LateralDynamicsHook | None = None,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> "ThreeQNetwork":
        return cls(
            dims=config.dims,
            lr_ff=config.lr_ff,
            lr_fb=config.lr_fb,
            gamma_f=config.gamma_f,
            gamma_b=config.gamma_b,
            update_u_with=config.update_u_with,
            update_scheme=config.update_scheme,
            x_lr=config.x_lr,
            x_lr_stop=config.x_lr_stop,
            x_lr_rule=config.x_lr_rule,
            x_lr_decay_multiplier=config.x_lr_decay_multiplier,
            num_inference_steps=config.num_inference_steps,
            activation=config.activation,
            output_activation=config.output_activation,
            use_gating=config.use_gating,
            gate_output=config.gate_output,
            weight_init=config.weight_init,
            init_scale=config.init_scale,
            state_init=config.state_init,
            state_init_std=config.state_init_std,
            reset_before_learn=config.reset_before_learn,
            reset_before_predict=config.reset_before_predict,
            update_input_feedback=config.update_input_feedback,
            scale_error_by_gamma=config.scale_error_by_gamma,
            weight_decay=config.weight_decay,
            reg_fn=reg_fn,
            dynamics_fn=dynamics_fn,
            reg_lr=config.reg_lr,
            reg_apply_to_fb=config.reg_apply_to_fb,
            gate_reg_signal=config.gate_reg_signal,
            bias=config.bias,
            device=device,
            seed=seed,
        )

    @torch.no_grad()
    def _initialize_weights(self, method: str, scale: float) -> None:
        for layer in list(self.forward_layers) + list(self.backward_layers):
            if method == "xavier_uniform":
                nn.init.xavier_uniform_(layer.weight, gain=scale)
            elif method == "xavier_normal":
                nn.init.xavier_normal_(layer.weight, gain=scale)
            elif method == "kaiming_uniform":
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                layer.weight.mul_(scale)
            elif method == "normal":
                nn.init.normal_(layer.weight, mean=0.0, std=scale)
            else:
                raise ValueError(f"Unknown weight_init method: {method!r}.")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def set_learning_rates(
        self,
        lr_ff: float | Sequence[float] | None = None,
        lr_fb: float | Sequence[float] | None = None,
    ) -> None:
        if lr_ff is not None:
            self.lr_ff = _expand_per_layer_lr(lr_ff, self.num_connections, "lr_ff")
        if lr_fb is not None:
            self.lr_fb = _expand_per_layer_lr(lr_fb, self.num_connections, "lr_fb")

    def _prepare_tensor(self, tensor: torch.Tensor, expected_dim: int, name: str) -> torch.Tensor:
        out = tensor.to(device=self.device, dtype=self.forward_layers[0].weight.dtype)
        if out.dim() == 1:
            out = out.unsqueeze(0)
        if out.dim() != 2 or out.shape[1] != expected_dim:
            raise ValueError(
                f"{name} must have shape [B, {expected_dim}] or [{expected_dim}], got {tuple(out.shape)}."
            )
        return out

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int | None = None,
        init_mode: str | None = None,
        inputs: torch.Tensor | None = None,
    ) -> None:
        """Allocate or reset neural states (xs, us, vfs, vbs, efs, ebs)."""
        bs = self.batch_size if batch_size is None else int(batch_size)
        mode = self.state_init if init_mode is None else init_mode
        dtype = self.forward_layers[0].weight.dtype

        if bs != self.batch_size or not self.xs:
            self.batch_size = bs
            self.xs = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
            self.us = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
            self.vfs = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
            self.vbs = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
            self.efs = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
            self.ebs = [torch.zeros(bs, d, device=self.device, dtype=dtype) for d in self.dims]
        else:
            for buf in (self.xs, self.us, self.vfs, self.vbs, self.efs, self.ebs):
                for t in buf:
                    t.zero_()

        if inputs is not None:
            self.xs[0].copy_(inputs)
            self.us[0].copy_(inputs)

        if mode == "zeros":
            return
        if mode == "random":
            for l in range(1, self.num_layers):
                u = torch.randn(bs, self.dims[l], device=self.device, dtype=dtype) * self.state_init_std
                act = self.output_act if l == self.num_layers - 1 else self.hidden_act
                self.us[l].copy_(u)
                self.xs[l].copy_(act.fn(u))
            return
        if mode == "forward":
            if inputs is None:
                return
            for l in range(self.num_connections):
                u = self.forward_layers[l](self.xs[l])
                act = self.output_act if l + 1 == self.num_layers - 1 else self.hidden_act
                self.us[l + 1].copy_(u)
                self.xs[l + 1].copy_(act.fn(u))
            return
        raise ValueError(f"Unknown state_init mode: {mode!r}.")

    def _neural_lr_for_step(self, step_idx: int) -> float:
        if self.x_lr_rule == "constant":
            return self.x_lr
        if self.x_lr_rule == "divide_by_loop_index":
            return max(self.x_lr / (step_idx + 1.0), self.x_lr_stop)
        if self.x_lr_rule == "divide_by_slow_loop_index":
            return max(self.x_lr / (step_idx * self.x_lr_decay_multiplier + 1.0), self.x_lr_stop)
        raise ValueError(f"Unknown x_lr_rule: {self.x_lr_rule!r}.")

    @torch.no_grad()
    def update_predictions(self) -> None:
        """Recompute all forward dendritic predictions v_f^(1..L) and backward predictions v_b^(0..L-1)."""
        for l in range(self.num_connections):
            self.vfs[l + 1] = self.forward_layers[l](self.xs[l])
            self.vbs[l] = self.backward_layers[l](self.xs[l + 1])

    @torch.no_grad()
    def _update_single_layer(
        self,
        layer_idx: int,
        step_lr: float,
        *,
        vf: torch.Tensor,
        vb: torch.Tensor | None,
        clamp_output: bool = False,
    ) -> None:
        is_output = layer_idx == self.num_layers - 1
        act = self.output_act if is_output else self.hidden_act

        lateral_drive = None
        if (not is_output) and self.dynamics_fn is not None:
            lateral_drive = self.dynamics_fn(
                layer_idx, self.xs[layer_idx], clamp_output=clamp_output
            )

        if self.update_u_with == "mean":
            if is_output or vb is None:
                new_u = vf
            else:
                new_u = (self.gamma_f * vf + self.gamma_b * vb) / (self.gamma_f + self.gamma_b)
                if lateral_drive is not None:
                    new_u = new_u + lateral_drive
        else:
            # Official PDM incremental local dynamics:
            #   hidden: grad = -(gamma_f*(x - vf) + gamma_b*(x - vb)) + lateral_drive
            #   output: grad = -gamma_f*(x - vf)
            x_cur = self.xs[layer_idx]
            if is_output or vb is None:
                grad = -self.gamma_f * (x_cur - vf)
            else:
                grad = -(self.gamma_f * (x_cur - vf) + self.gamma_b * (x_cur - vb))
                if lateral_drive is not None:
                    grad = grad + lateral_drive
            new_u = x_cur + step_lr * grad

        self.us[layer_idx] = new_u
        self.xs[layer_idx] = act.fn(new_u)

    @torch.no_grad()
    def relax(
        self,
        *,
        clamp_output: bool,
        num_steps: int | None = None,
    ) -> None:
        """Run iterative neural state relaxation with input (and optionally output) clamped."""
        steps = self.num_inference_steps if num_steps is None else int(num_steps)
        free_layers = (
            list(range(1, self.num_layers - 1))
            if clamp_output
            else list(range(1, self.num_layers))
        )

        if not free_layers:
            self.update_predictions()
            return

        # Boundary projections from clamped endpoints are invariant across relaxation steps.
        vf1_cached = self.forward_layers[0](self.xs[0])
        vb_last_cached = (
            self.backward_layers[-1](self.xs[-1]) if clamp_output else None
        )

        for step_idx in range(steps):
            step_lr = self._neural_lr_for_step(step_idx)

            if self.update_scheme == "synchronous":
                self.vfs[1] = vf1_cached
                for l in range(1, self.num_connections):
                    self.vfs[l + 1] = self.forward_layers[l](self.xs[l])
                for l in range(self.num_connections - 1):
                    self.vbs[l] = self.backward_layers[l](self.xs[l + 1])
                self.vbs[-2] = (
                    vb_last_cached
                    if vb_last_cached is not None
                    else self.backward_layers[-1](self.xs[-1])
                )
                for l in free_layers:
                    vb = None if l == self.num_layers - 1 else self.vbs[l]
                    self._update_single_layer(
                        l, step_lr, vf=self.vfs[l], vb=vb, clamp_output=clamp_output
                    )
            else:
                # Sequential (Gauss-Seidel) layer update matching official PDM.
                for l in free_layers:
                    vf = vf1_cached if l == 1 else self.forward_layers[l - 1](self.xs[l - 1])
                    self.vfs[l] = vf
                    if l == self.num_layers - 1:
                        vb = None
                    elif l == self.num_layers - 2 and vb_last_cached is not None:
                        vb = vb_last_cached
                        self.vbs[l] = vb
                    else:
                        vb = self.backward_layers[l](self.xs[l + 1])
                        self.vbs[l] = vb
                    self._update_single_layer(
                        l, step_lr, vf=vf, vb=vb, clamp_output=clamp_output
                    )

        # Ensure vfs/vbs reflect the final relaxed xs before energy evaluation or weight updates.
        self.update_predictions()

    def _parse_reg_signals(
        self,
        raw: HookReturn,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        """Normalize hook output into per-layer dictionaries for forward and backward updates."""
        if raw is None:
            return {}, {}

        if isinstance(raw, Mapping) and ("ff" in raw or "fb" in raw):
            ff_map = {int(k): v for k, v in raw.get("ff", {}).items() if v is not None}
            fb_map = {int(k): v for k, v in raw.get("fb", {}).items() if v is not None}
            return ff_map, fb_map

        layer_map: dict[int, torch.Tensor] = {}
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                if v is not None:
                    layer_map[int(k)] = v
        elif isinstance(raw, Sequence):
            if len(raw) == self.num_layers - 2:
                for offset, v in enumerate(raw):
                    if v is not None:
                        layer_map[offset + 1] = v
            elif len(raw) == self.num_layers:
                for idx, v in enumerate(raw):
                    if v is not None:
                        layer_map[idx] = v
            else:
                raise ValueError(
                    f"reg_fn sequence output must have length {self.num_layers - 2} (hidden layers) "
                    f"or {self.num_layers} (all layers), got {len(raw)}."
                )
        else:
            raise TypeError(f"Unsupported reg_fn return type: {type(raw)!r}.")

        fb_map = dict(layer_map) if self.reg_apply_to_fb else {}
        return layer_map, fb_map

    def _evaluate_hook(
        self,
        hook: AntiCollapseHook | None,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        if hook is None:
            return {}, {}
        # Enable grad around the hook call so plugins (e.g. JEPA/VICReg) can compute
        # autograd.grad(-loss, h) cleanly if desired, while protecting internal states via clones.
        xs_view = [x.detach().clone() for x in self.xs]
        us_view = [u.detach().clone() for u in self.us]
        with torch.enable_grad():
            raw = hook(xs_view, us_view)
        ff_raw, fb_raw = self._parse_reg_signals(raw)

        ff_clean: dict[int, torch.Tensor] = {}
        fb_clean: dict[int, torch.Tensor] = {}
        for target_dict, src_dict in ((ff_clean, ff_raw), (fb_clean, fb_raw)):
            for layer_idx, sig in src_dict.items():
                if not (0 <= layer_idx < self.num_layers):
                    raise ValueError(f"reg_fn returned invalid layer index {layer_idx}.")
                expected = tuple(self.xs[layer_idx].shape)
                sig_t = sig.detach().to(device=self.device, dtype=self.xs[layer_idx].dtype)
                if tuple(sig_t.shape) != expected:
                    raise ValueError(
                        f"reg_fn signal for layer {layer_idx} must have shape {expected}, "
                        f"got {tuple(sig_t.shape)}."
                    )
                target_dict[layer_idx] = sig_t
        return ff_clean, fb_clean

    @staticmethod
    def _mean_hebbian_dw(pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Compute batch-mean outer product (1/B) sum_b (post_b x pre_b^T) with shape [d_post, d_pre]."""
        batch_size = pre.shape[0]
        return (post.T @ pre) / float(batch_size)

    def update_weights(
        self,
        *,
        reg_fn: AntiCollapseHook | None = None,
        lr_ff: Sequence[float] | None = None,
        lr_fb: Sequence[float] | None = None,
        reg_lr: float | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        """Apply local Hebbian weight updates using current relaxed states and optional reg_fn hook.

        Args:
            reg_fn: Optional anti-collapse regularizer hook `reg_fn(xs, us)` overriding `self.reg_fn`.
                Its returned signal `s^(l)` is treated as an ascent direction on post-synaptic
                activity (e.g. `-dL_reg / dx^(l)`), producing local update `reg_lr * mean(s^(l) x pre^T)`.
            lr_ff: Optional per-layer override for feedforward learning rates.
            lr_fb: Optional per-layer override for feedback learning rates.
            reg_lr: Optional step size override for regularization signals.

        Returns:
            Dictionary containing `"dW_ff"` and `"dW_fb"` lists of applied weight deltas.
        """
        active_hook = self.reg_fn if reg_fn is None else reg_fn
        reg_ff, reg_fb = self._evaluate_hook(active_hook)

        eff_lr_ff = self.lr_ff if lr_ff is None else _expand_per_layer_lr(lr_ff, self.num_connections, "lr_ff")
        eff_lr_fb = self.lr_fb if lr_fb is None else _expand_per_layer_lr(lr_fb, self.num_connections, "lr_fb")
        eff_reg_lr = self.reg_lr if reg_lr is None else float(reg_lr)

        ff_scale = (2.0 * self.gamma_f) if self.scale_error_by_gamma else 1.0
        fb_scale = (2.0 * self.gamma_b) if self.scale_error_by_gamma else 1.0

        dw_ff_list: list[torch.Tensor] = []
        dw_fb_list: list[torch.Tensor] = []

        with torch.no_grad():
            # Refresh predictions to guarantee exact alignment with current xs.
            self.update_predictions()

            # 1. Feedforward synapses W_f^(l): layer l -> l+1
            for l in range(self.num_connections):
                pre = self.xs[l]
                post_x = self.xs[l + 1]
                ef = (post_x - self.vfs[l + 1]) * ff_scale
                self.efs[l + 1] = ef

                is_output = l + 1 == self.num_layers - 1
                post_signal = ef
                if self.use_gating and ((not is_output) or self.gate_output):
                    act = self.output_act if is_output else self.hidden_act
                    post_signal = post_signal * act.gate_fn(post_x)

                dw_base = self._mean_hebbian_dw(pre, post_signal)
                delta_w = eff_lr_ff[l] * dw_base

                if (l + 1) in reg_ff:
                    r_sig = reg_ff[l + 1]
                    if self.use_gating and self.gate_reg_signal and ((not is_output) or self.gate_output):
                        act = self.output_act if is_output else self.hidden_act
                        r_sig = r_sig * act.gate_fn(post_x)
                    r_step = eff_lr_ff[l] if eff_reg_lr is None else eff_reg_lr
                    delta_w = delta_w + r_step * self._mean_hebbian_dw(pre, r_sig)

                w = self.forward_layers[l].weight.data
                if self.weight_decay > 0.0:
                    delta_w = delta_w - eff_lr_ff[l] * self.weight_decay * w
                w.add_(delta_w)
                if self.forward_layers[l].bias is not None:
                    db = eff_lr_ff[l] * post_signal.mean(dim=0)
                    if (l + 1) in reg_ff:
                        r_step = eff_lr_ff[l] if eff_reg_lr is None else eff_reg_lr
                        db = db + r_step * reg_ff[l + 1].mean(dim=0)
                    self.forward_layers[l].bias.data.add_(db)
                dw_ff_list.append(delta_w)

            # 2. Feedback synapses W_b^(l): layer l+1 -> l
            for l in range(self.num_connections):
                pre = self.xs[l + 1]
                post_x = self.xs[l]
                eb = (post_x - self.vbs[l]) * fb_scale
                self.ebs[l] = eb

                if l == 0 and not self.update_input_feedback:
                    dw_fb_list.append(torch.zeros_like(self.backward_layers[l].weight.data))
                    continue

                post_signal = eb
                if self.use_gating and l > 0:
                    post_signal = post_signal * self.hidden_act.gate_fn(post_x)

                dw_base = self._mean_hebbian_dw(pre, post_signal)
                delta_w = eff_lr_fb[l] * dw_base

                if l in reg_fb:
                    r_sig = reg_fb[l]
                    if self.use_gating and self.gate_reg_signal and l > 0:
                        r_sig = r_sig * self.hidden_act.gate_fn(post_x)
                    r_step = eff_lr_fb[l] if eff_reg_lr is None else eff_reg_lr
                    delta_w = delta_w + r_step * self._mean_hebbian_dw(pre, r_sig)

                w = self.backward_layers[l].weight.data
                if self.weight_decay > 0.0:
                    delta_w = delta_w - eff_lr_fb[l] * self.weight_decay * w
                w.add_(delta_w)
                if self.backward_layers[l].bias is not None:
                    db = eff_lr_fb[l] * post_signal.mean(dim=0)
                    if l in reg_fb:
                        r_step = eff_lr_fb[l] if eff_reg_lr is None else eff_reg_lr
                        db = db + r_step * reg_fb[l].mean(dim=0)
                    self.backward_layers[l].bias.data.add_(db)
                dw_fb_list.append(delta_w)

        return {"dW_ff": dw_ff_list, "dW_fb": dw_fb_list}

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        *,
        num_steps: int | None = None,
        reset_state: bool | None = None,
    ) -> torch.Tensor:
        """Free inference: clamp input layer, relax hidden & output layers, return output activity."""
        x_in = self._prepare_tensor(inputs, self.dims[0], "inputs")
        do_reset = self.reset_before_predict if reset_state is None else bool(reset_state)

        if do_reset or self.batch_size != x_in.shape[0]:
            self.reset_state(batch_size=x_in.shape[0], inputs=x_in)
        else:
            self.xs[0].copy_(x_in)
            self.us[0].copy_(x_in)

        self.relax(clamp_output=False, num_steps=num_steps)
        return self.xs[-1].clone()

    def learn(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        *,
        num_steps: int | None = None,
        reset_state: bool | None = None,
        reg_fn: AntiCollapseHook | None = None,
        lr_ff: Sequence[float] | None = None,
        lr_fb: Sequence[float] | None = None,
        reg_lr: float | None = None,
    ) -> float:
        """Full-clamp, no-free-phase learning step: clamp input & target, relax hidden layers, update weights.

        Returns:
            Pre-update prediction-error energy E evaluated right after hidden-layer relaxation.
        """
        x_in = self._prepare_tensor(inputs, self.dims[0], "inputs")
        y_tgt = self._prepare_tensor(targets, self.dims[-1], "targets")
        if x_in.shape[0] != y_tgt.shape[0]:
            raise ValueError(
                f"Batch size mismatch between inputs ({x_in.shape[0]}) and targets ({y_tgt.shape[0]})."
            )

        do_reset = self.reset_before_learn if reset_state is None else bool(reset_state)
        with torch.no_grad():
            if do_reset or self.batch_size != x_in.shape[0]:
                self.reset_state(batch_size=x_in.shape[0], inputs=x_in)
            else:
                self.xs[0].copy_(x_in)
                self.us[0].copy_(x_in)
            self.xs[-1].copy_(y_tgt)
            self.us[-1].copy_(y_tgt)

            self.relax(clamp_output=True, num_steps=num_steps)
            e_info = self.layer_energies(refresh_predictions=False)
            relaxed_energy = float(e_info["total"])
            self.last_clamped_energy = relaxed_energy
            self.last_clamped_hidden_energy = float(e_info["hidden"])

        self.update_weights(reg_fn=reg_fn, lr_ff=lr_ff, lr_fb=lr_fb, reg_lr=reg_lr)

        if self.dynamics_fn is not None and hasattr(self.dynamics_fn, "update_stats"):
            self.dynamics_fn.update_stats(self.xs)

        return relaxed_energy

    @torch.no_grad()
    def layer_energies(self, *, refresh_predictions: bool = True) -> dict[str, object]:
        """Compute exact per-layer forward (l=1..L) and backward (l=0..L-1) MSE energies."""
        if refresh_predictions:
            self.update_predictions()
        forward_e = [
            float(torch.mean((self.xs[l] - self.vfs[l]) ** 2).item())
            for l in range(1, self.num_layers)
        ]
        backward_e = [
            float(torch.mean((self.xs[l] - self.vbs[l]) ** 2).item())
            for l in range(0, self.num_layers - 1)
        ]
        hidden_e = float(sum(forward_e[:-1]) + sum(backward_e[1:])) if self.num_layers > 2 else 0.0
        boundary_e = float(forward_e[-1] + backward_e[0])
        return {
            "forward": forward_e,
            "backward": backward_e,
            "hidden": hidden_e,
            "boundary": boundary_e,
            "total": float(sum(forward_e) + sum(backward_e)),
        }

    @torch.no_grad()
    def energy(self, *, refresh_predictions: bool = True) -> float:
        """Global prediction-error energy:
            E = sum_{l=1..L} MSE(x^(l), v_f^(l)) + sum_{l=0..L-1} MSE(x^(l), v_b^(l)).
        """
        return float(self.layer_energies(refresh_predictions=refresh_predictions)["total"])

    @torch.no_grad()
    def diagnostics(self, zero_eps: float = 1e-8) -> CollapseDiagnostics:
        """Return hidden-layer collapse and forward/backward weight alignment diagnostics."""
        return compute_collapse_diagnostics(
            xs=self.xs,
            forward_weights=[layer.weight for layer in self.forward_layers],
            backward_weights=[layer.weight for layer in self.backward_layers],
            zero_eps=zero_eps,
        )
