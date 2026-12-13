"""Same-scale baselines for 3Q: linear / nonlinear predictive coding (PCN) and backprop (BP)."""

from .bp import BPAdamCE, BPNetwork
from .pcn import PCNetwork
from .registry import (
    METHODS,
    TASKS,
    MethodSpec,
    TaskSpec,
    ThreeQLearner,
    register_method,
    threeq_kwargs,
)

__all__ = [
    "BPAdamCE",
    "BPNetwork",
    "METHODS",
    "MethodSpec",
    "PCNetwork",
    "TASKS",
    "TaskSpec",
    "ThreeQLearner",
    "register_method",
    "threeq_kwargs",
]
