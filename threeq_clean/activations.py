"""Activation functions and their post-activation gating derivatives for 3Q / PDM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ActivationSpec:
    """Pair of pointwise activation f(u) and gating derivative f'(x) evaluated at x = f(u)."""

    name: str
    fn: Callable[[torch.Tensor], torch.Tensor]
    gate_fn: Callable[[torch.Tensor], torch.Tensor]


def relu(u: torch.Tensor) -> torch.Tensor:
    return F.relu(u)


def relu_gate(x: torch.Tensor) -> torch.Tensor:
    """Indicator gate (x > 0), matching official PDM ReLU gating."""
    return (x > 0).to(x.dtype)


def identity(u: torch.Tensor) -> torch.Tensor:
    return u


def identity_gate(x: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(x)


def hard_sigmoid(u: torch.Tensor) -> torch.Tensor:
    """Hard sigmoid in [0, 1], matching official contrastive_pdm/src/activations.py."""
    return 0.5 * (1.0 + F.hardtanh(2.0 * u - 1.0))


def hard_sigmoid_gate(x: torch.Tensor) -> torch.Tensor:
    return ((x > 0.0) & (x < 1.0)).to(x.dtype)


def tanh(u: torch.Tensor) -> torch.Tensor:
    return torch.tanh(u)


def tanh_gate(x: torch.Tensor) -> torch.Tensor:
    """Derivative 1 - tanh(u)^2 written directly in terms of post-activation x = tanh(u)."""
    return 1.0 - x * x


def leaky_relu(u: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu(u, negative_slope=0.01)


def leaky_relu_gate(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0.0, torch.ones_like(x), torch.full_like(x, 0.01))


_REGISTRY: dict[str, ActivationSpec] = {
    "relu": ActivationSpec("relu", relu, relu_gate),
    "identity": ActivationSpec("identity", identity, identity_gate),
    "linear": ActivationSpec("identity", identity, identity_gate),
    "none": ActivationSpec("identity", identity, identity_gate),
    "hard_sigmoid": ActivationSpec("hard_sigmoid", hard_sigmoid, hard_sigmoid_gate),
    "tanh": ActivationSpec("tanh", tanh, tanh_gate),
    "leaky_relu": ActivationSpec("leaky_relu", leaky_relu, leaky_relu_gate),
}


def get_activation_spec(name: str | ActivationSpec) -> ActivationSpec:
    """Resolve an activation name or ActivationSpec instance."""
    if isinstance(name, ActivationSpec):
        return name
    key = str(name).strip().lower()
    if key not in _REGISTRY:
        valid = sorted({"relu", "identity", "hard_sigmoid", "tanh", "leaky_relu"})
        raise ValueError(f"Unknown activation {name!r}. Supported: {valid}")
    return _REGISTRY[key]
