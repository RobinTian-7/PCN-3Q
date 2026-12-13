"""Clean, modular PyTorch implementation of the 3Q / Predictive Dendrite Model (PDM)."""

from .activations import ActivationSpec, get_activation_spec
from .anti_collapse import (
    SinglePhaseLateralEntropyDrive,
    VICRegHook,
    vicreg_analytical_descent_signal,
    vicreg_covariance_loss,
    vicreg_variance_loss,
)
from .diagnostics import (
    CollapseDiagnostics,
    LayerActivityMetrics,
    WeightAlignmentMetrics,
    compute_collapse_diagnostics,
    compute_weight_alignment,
)
from .model import AntiCollapseHook, LateralDynamicsHook, ThreeQConfig, ThreeQNetwork

__all__ = [
    "ActivationSpec",
    "AntiCollapseHook",
    "CollapseDiagnostics",
    "LateralDynamicsHook",
    "LayerActivityMetrics",
    "SinglePhaseLateralEntropyDrive",
    "ThreeQConfig",
    "ThreeQNetwork",
    "VICRegHook",
    "WeightAlignmentMetrics",
    "compute_collapse_diagnostics",
    "compute_weight_alignment",
    "get_activation_spec",
    "vicreg_analytical_descent_signal",
    "vicreg_covariance_loss",
    "vicreg_variance_loss",
]
