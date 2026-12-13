"""Representation collapse and forward/backward weight-alignment diagnostics for 3Q / PDM."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class LayerActivityMetrics:
    """Per-hidden-layer activity statistics used to monitor trivial-zero collapse."""

    layer_index: int
    width: int
    batch_size: int
    zero_activation_ratio: float  # Fraction of (sample, unit) activations with |x| <= eps
    dead_neuron_ratio: float      # Fraction of units with |x| <= eps across the entire batch
    activation_variance: float    # Mean across units of cross-sample variance Var_b(x_{b, j})
    activation_std: float         # Mean across units of cross-sample std Std_b(x_{b, j})
    mean_abs_activation: float    # Mean(|x|)
    mean_activation: float        # Mean(x)
    max_abs_activation: float     # Max(|x|)


@dataclass(frozen=True)
class WeightAlignmentMetrics:
    """Forward/backward synaptic alignment metrics between layer l and layer l+1."""

    layer_index: int
    wf_shape: tuple[int, int]
    wb_shape: tuple[int, int]
    wf_wb_identity_err: float     # ||W_f W_b - I||_2 (spectral norm)
    wb_wf_identity_err: float     # ||W_b W_f - I||_2 (spectral norm)
    wf_wb_angle_deg: float        # Angle (degrees) between W_f and W_b^T
    wf_fro_norm: float            # ||W_f||_F
    wb_fro_norm: float            # ||W_b||_F


@dataclass(frozen=True)
class CollapseDiagnostics:
    """Aggregated collapse diagnostics across all hidden layers and weight pairs."""

    hidden_layers: list[LayerActivityMetrics]
    weight_pairs: list[WeightAlignmentMetrics]
    mean_zero_activation_ratio: float
    mean_dead_neuron_ratio: float
    mean_activation_variance: float
    mean_abs_activation: float
    mean_wf_wb_identity_err: float
    mean_wf_wb_angle_deg: float

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def matrix_angle_degrees(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute angle in degrees between two same-shape matrices using Frobenius inner product.

    Matches official PredictiveErrorPropagationFullClampNoFreePhase.angle_between_two_matrices.
    """
    a_f = a.detach().float()
    b_f = b.detach().float()
    norm_a = torch.linalg.norm(a_f)
    norm_b = torch.linalg.norm(b_f)
    denom = norm_a * norm_b + eps
    if float(norm_a.item()) <= eps or float(norm_b.item()) <= eps:
        return 90.0
    cosine = torch.clamp(torch.sum(a_f * b_f) / denom, -1.0, 1.0)
    return float((180.0 / math.pi) * torch.acos(cosine).item())


@torch.no_grad()
def compute_layer_activity_metrics(
    x: torch.Tensor,
    layer_index: int,
    zero_eps: float = 1e-8,
) -> LayerActivityMetrics:
    """Compute activity and collapse statistics for a single layer tensor [B, D]."""
    x_f = x.detach().float()
    if x_f.dim() == 1:
        x_f = x_f.unsqueeze(0)
    batch_size, width = int(x_f.shape[0]), int(x_f.shape[1])

    is_zero = x_f.abs() <= zero_eps
    zero_ratio = float(is_zero.float().mean().item())
    dead_ratio = float(is_zero.all(dim=0).float().mean().item())

    if batch_size >= 2:
        var_per_unit = x_f.var(dim=0, unbiased=False)
        std_per_unit = torch.sqrt(torch.clamp(var_per_unit, min=0.0))
        act_var = float(var_per_unit.mean().item())
        act_std = float(std_per_unit.mean().item())
    else:
        act_var = 0.0
        act_std = 0.0

    return LayerActivityMetrics(
        layer_index=layer_index,
        width=width,
        batch_size=batch_size,
        zero_activation_ratio=zero_ratio,
        dead_neuron_ratio=dead_ratio,
        activation_variance=act_var,
        activation_std=act_std,
        mean_abs_activation=float(x_f.abs().mean().item()),
        mean_activation=float(x_f.mean().item()),
        max_abs_activation=float(x_f.abs().max().item()) if x_f.numel() > 0 else 0.0,
    )


@torch.no_grad()
def compute_weight_alignment(
    forward_weights: Sequence[torch.Tensor],
    backward_weights: Sequence[torch.Tensor],
) -> list[WeightAlignmentMetrics]:
    """Compute ||W_f W_b - I||_2, ||W_b W_f - I||_2, and angle(W_f, W_b^T) for each layer pair."""
    if len(forward_weights) != len(backward_weights):
        raise ValueError("forward_weights and backward_weights must have identical lengths.")

    metrics: list[WeightAlignmentMetrics] = []
    for idx, (wf_raw, wb_raw) in enumerate(zip(forward_weights, backward_weights)):
        wf = wf_raw.detach().float()
        wb = wb_raw.detach().float()

        prod_fb = wf @ wb  # [d_{l+1}, d_{l+1}]
        eye_fb = torch.eye(prod_fb.shape[0], device=prod_fb.device, dtype=prod_fb.dtype)
        wf_wb_err = float(torch.linalg.matrix_norm(prod_fb - eye_fb, ord=2).item())

        prod_bf = wb @ wf  # [d_l, d_l]
        eye_bf = torch.eye(prod_bf.shape[0], device=prod_bf.device, dtype=prod_bf.dtype)
        wb_wf_err = float(torch.linalg.matrix_norm(prod_bf - eye_bf, ord=2).item())

        angle_deg = matrix_angle_degrees(wf, wb.T)
        metrics.append(
            WeightAlignmentMetrics(
                layer_index=idx,
                wf_shape=(int(wf.shape[0]), int(wf.shape[1])),
                wb_shape=(int(wb.shape[0]), int(wb.shape[1])),
                wf_wb_identity_err=wf_wb_err,
                wb_wf_identity_err=wb_wf_err,
                wf_wb_angle_deg=angle_deg,
                wf_fro_norm=float(torch.linalg.norm(wf).item()),
                wb_fro_norm=float(torch.linalg.norm(wb).item()),
            )
        )
    return metrics


@torch.no_grad()
def compute_collapse_diagnostics(
    xs: Sequence[torch.Tensor],
    forward_weights: Sequence[torch.Tensor],
    backward_weights: Sequence[torch.Tensor],
    zero_eps: float = 1e-8,
) -> CollapseDiagnostics:
    """Compute full hidden-layer collapse and weight-alignment diagnostics."""
    hidden_metrics = [
        compute_layer_activity_metrics(xs[l], layer_index=l, zero_eps=zero_eps)
        for l in range(1, len(xs) - 1)
    ]
    weight_metrics = compute_weight_alignment(forward_weights, backward_weights)

    if hidden_metrics:
        mean_zero = sum(m.zero_activation_ratio for m in hidden_metrics) / len(hidden_metrics)
        mean_dead = sum(m.dead_neuron_ratio for m in hidden_metrics) / len(hidden_metrics)
        mean_var = sum(m.activation_variance for m in hidden_metrics) / len(hidden_metrics)
        mean_abs = sum(m.mean_abs_activation for m in hidden_metrics) / len(hidden_metrics)
    else:
        mean_zero = 0.0
        mean_dead = 0.0
        mean_var = 0.0
        mean_abs = 0.0

    if weight_metrics:
        mean_id_err = sum(m.wf_wb_identity_err for m in weight_metrics) / len(weight_metrics)
        mean_angle = sum(m.wf_wb_angle_deg for m in weight_metrics) / len(weight_metrics)
    else:
        mean_id_err = 0.0
        mean_angle = 0.0

    return CollapseDiagnostics(
        hidden_layers=hidden_metrics,
        weight_pairs=weight_metrics,
        mean_zero_activation_ratio=mean_zero,
        mean_dead_neuron_ratio=mean_dead,
        mean_activation_variance=mean_var,
        mean_abs_activation=mean_abs,
        mean_wf_wb_identity_err=mean_id_err,
        mean_wf_wb_angle_deg=mean_angle,
    )
