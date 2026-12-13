"""Tasks, methods and a method registry for the same-scale baseline comparison.

Every method builds a *learner* with three calls:

    learner.learn(x, y, lr_scale) -> float       one mini-batch update; lr_scale is the epoch decay
    learner.forward_eval(x) -> (output, hidden)   output [B, d_out], hidden firing rates per hidden layer

To add a method later (e.g. the JEPA-style 3Q variant), call `register_method` from your
own module and pass that module to the runner with `--plugin your.module`:

    from threeq_clean.baselines import MethodSpec, register_method, ThreeQLearner, threeq_kwargs

    def _build(task, lr, seed):
        kw = threeq_kwargs(task, lr_multiplier=lr, seed=seed)
        model = MyJepaThreeQ(**kw)
        return ThreeQLearner(model, reg_fn=my_hook)

    register_method(MethodSpec("3q_jepa", "3Q + JEPA", "3q", [0.1, 0.3, 1.0, 3.0], _build))
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

from ..model import ThreeQNetwork
from .bp import BPAdamCE, BPNetwork
from .pcn import PCNetwork


# ----------------------------------------------------------------------------- tasks
@dataclass
class TaskSpec:
    name: str
    dims: list[int]
    epochs: int
    batch_size: int
    seeds: list[int]
    lr_decay: float = 1.0
    shuffle: bool = True
    dataset: str = "moons"            # xor | moons | mnist
    # committed nonlinear-3Q config for this task (everything except dims / seed / device)
    threeq: dict[str, Any] = field(default_factory=dict)
    pcn_x_lr: float = 0.1
    pcn_steps: int = 20
    tune_epochs: int | None = None    # None = full epochs
    tune_from: str | None = None      # reuse the learning rates chosen on another task
    tune_seeds: list[int] | None = None   # None = [seeds[0]]; selection averages over these
    bias: bool = False                # learned bias in every method (3Q: ThreeQNetwork(bias=True))


_TOY_3Q = dict(
    lr_ff=0.05,
    lr_fb=0.002,
    update_u_with="increment",
    update_scheme="sequential",
    x_lr=0.6,
    num_inference_steps=20,
    activation="relu",
    output_activation="identity",
    use_gating=True,
    weight_init="xavier_uniform",
    reset_before_learn=True,
    reset_before_predict=True,
)

_MNIST_3Q = dict(
    gamma_f=0.5,
    gamma_b=0.5,
    update_u_with="increment",
    update_scheme="sequential",
    x_lr=0.6,
    x_lr_stop=0.02,
    x_lr_rule="divide_by_slow_loop_index",
    x_lr_decay_multiplier=0.01,
    num_inference_steps=20,
    activation="relu",
    output_activation="relu",
    use_gating=False,
    weight_init="xavier_uniform",
    reset_before_learn=True,
    reset_before_predict=True,
    update_input_feedback=True,
)

TASKS: dict[str, TaskSpec] = {
    # experiments/run_xor.py: 2-16-1, 300 epochs, full batch of 4, no shuffle, seed 42
    "xor": TaskSpec(
        name="xor", dims=[2, 16, 1], epochs=300, batch_size=4, seeds=[42, 0, 1], shuffle=False,
        dataset="xor", tune_seeds=[42, 0, 1],
        threeq=dict(
            lr_ff=0.15, lr_fb=0.15, update_u_with="mean", update_scheme="sequential", x_lr=0.6,
            num_inference_steps=30, activation="relu", output_activation="identity", use_gating=True,
            weight_init="xavier_uniform", reset_before_learn=True, reset_before_predict=True,
        ),
    ),
    # experiments/run_two_moons.py: 2-32-2, 60 epochs, batch 16, seed 1 (seed also draws the data)
    "moons": TaskSpec(
        name="moons", dims=[2, 32, 2], epochs=60, batch_size=16, seeds=[1, 0, 2], dataset="moons",
        threeq=dict(_TOY_3Q), tune_seeds=[1, 0, 2],
    ),
    # run_collapse.py / run_jepa_experiments.py Exp 1 use 2-16-8-2, 60 epochs, batch 16, seed 42.
    # The committed 3Q config there was built to collapse; the tuned 3Q row here starts from the
    # healthy shallow-moons config instead, and the collapse config is kept as its own row.
    "deep_moons": TaskSpec(
        name="deep_moons", dims=[2, 16, 8, 2], epochs=60, batch_size=16, seeds=[42, 0, 1],
        dataset="moons", threeq=dict(_TOY_3Q), tune_seeds=[42, 0, 1],
    ),
    # experiments/run_mnist.py: 784-500-10, 15 epochs, batch 20, decay 0.95/epoch, seed 0
    "mnist": TaskSpec(
        name="mnist", dims=[784, 500, 10], epochs=15, batch_size=20, seeds=[0, 1, 2], lr_decay=0.95,
        dataset="mnist", threeq=dict(_MNIST_3Q, lr_ff=0.005, lr_fb=0.001), tune_epochs=3,
    ),
    # run_jepa_experiments.py Exp 3: 784-500-256-10, 12 epochs, batch 20, decay 0.95, seed 0
    "mnist_deep": TaskSpec(
        name="mnist_deep", dims=[784, 500, 256, 10], epochs=12, batch_size=20, seeds=[0, 1, 2],
        lr_decay=0.95, dataset="mnist", threeq=dict(_MNIST_3Q, lr_ff=0.005, lr_fb=0.001),
        tune_from="mnist",
    ),
}

# Bias-free networks with ReLU are positively homogeneous (f(a x) = a f(x), a > 0), so their
# class regions are cones from the origin; that caps Two-Moons near the linear level. The
# committed 3Q configs are bias-free, so the plain tasks keep that; the *_bias tasks give every
# method (3Q included) a learned bias.
for _name in ("xor", "moons", "deep_moons"):
    TASKS[f"{_name}_bias"] = replace(TASKS[_name], name=f"{_name}_bias", bias=True)

COLLAPSE_3Q = dict(
    lr_ff=0.05, lr_fb=0.05, update_u_with="mean", update_scheme="sequential", num_inference_steps=25,
    activation="relu", output_activation="identity", use_gating=False, weight_init="xavier_uniform",
    init_scale=0.35,
)


# ----------------------------------------------------------------------------- 3Q adapter
def threeq_kwargs(
    task: TaskSpec,
    *,
    lr_multiplier: float = 1.0,
    seed: int | None = None,
    linear: bool = False,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kw = dict(task.threeq if base is None else base)
    n_conn = len(task.dims) - 1

    def _scaled(v: Any) -> list[float]:
        vals = list(v) if isinstance(v, (list, tuple)) else [float(v)] * n_conn
        if len(vals) != n_conn:
            vals = [float(vals[0])] * n_conn
        return [float(x) * lr_multiplier for x in vals]

    kw["lr_ff"] = _scaled(kw.get("lr_ff", 0.005))
    kw["lr_fb"] = _scaled(kw.get("lr_fb", 0.001))
    if linear:
        kw["activation"] = "identity"
        kw["output_activation"] = "identity"
    kw["dims"] = list(task.dims)
    kw["bias"] = task.bias
    kw["seed"] = seed
    kw["device"] = "cpu"
    return kw


class ThreeQLearner:
    def __init__(self, model: ThreeQNetwork, reg_fn: Any = None) -> None:
        self.model = model
        self.reg_fn = reg_fn
        self.base_lr_ff = list(model.lr_ff)
        self.base_lr_fb = list(model.lr_fb)

    def learn(self, x: torch.Tensor, y: torch.Tensor, lr_scale: float = 1.0) -> float:
        return self.model.learn(
            x,
            y,
            reg_fn=self.reg_fn,
            lr_ff=[v * lr_scale for v in self.base_lr_ff],
            lr_fb=[v * lr_scale for v in self.base_lr_fb],
        )

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        out = self.model.predict(x).detach().cpu()
        hidden = [self.model.xs[l].detach().cpu().clone() for l in range(1, self.model.num_layers - 1)]
        return out, hidden


# ----------------------------------------------------------------------------- methods
@dataclass
class MethodSpec:
    name: str
    label: str
    family: str                       # bp | pcn | 3q
    lr_grid: list[float]
    build: Callable[[TaskSpec, float, int], Any]
    linear: bool = False
    tasks: tuple[str, ...] | None = None   # None = every task
    tune: bool = True                 # False = run at lr_grid[0] without tuning
    note: str = ""


METHODS: dict[str, MethodSpec] = {}


def register_method(spec: MethodSpec) -> MethodSpec:
    METHODS[spec.name] = spec
    return spec


SGD_GRID = [0.01, 0.03, 0.1, 0.3]
THREEQ_GRID = [0.1, 0.3, 1.0, 3.0]          # multipliers on the committed lr_ff / lr_fb
ADAM_GRID = [3e-4, 1e-3, 3e-3, 1e-2]
GRID_STEP = 3.0          # if the best value is at a grid edge, try one step beyond it ...
MAX_EXTENSIONS = 2       # ... at most this many times; same rule for every method


def _pcn(activation: str) -> Callable[[TaskSpec, float, int], Any]:
    def build(task: TaskSpec, lr: float, seed: int) -> Any:
        return PCNetwork(
            task.dims, activation=activation, lr=lr, x_lr=task.pcn_x_lr,
            num_inference_steps=task.pcn_steps, bias=task.bias, seed=seed,
        )
    return build


def _bp_sgd(task: TaskSpec, lr: float, seed: int) -> Any:
    return BPNetwork(task.dims, activation="relu", lr=lr, bias=task.bias, seed=seed)


def _bp_adam(task: TaskSpec, lr: float, seed: int) -> Any:
    return BPAdamCE(task.dims, activation="relu", lr=lr, seed=seed)


def _threeq(linear: bool) -> Callable[[TaskSpec, float, int], Any]:
    def build(task: TaskSpec, lr: float, seed: int) -> Any:
        return ThreeQLearner(ThreeQNetwork(**threeq_kwargs(task, lr_multiplier=lr, seed=seed, linear=linear)))
    return build


def _threeq_collapse(task: TaskSpec, lr: float, seed: int) -> Any:
    kw = threeq_kwargs(task, lr_multiplier=lr, seed=seed, base=COLLAPSE_3Q)
    return ThreeQLearner(ThreeQNetwork(**kw))


register_method(MethodSpec("bp_sgd", "BP (SGD, MSE)", "bp", SGD_GRID, _bp_sgd,
                           note="ReLU MLP, no bias, plain SGD, loss 1/2*sum (y_hat-y)^2"))
register_method(MethodSpec("pcn_linear", "PCN linear", "pcn", SGD_GRID, _pcn("identity"), linear=True))
register_method(MethodSpec("pcn_relu", "PCN ReLU", "pcn", SGD_GRID, _pcn("relu")))
register_method(MethodSpec("pcn_tanh", "PCN tanh", "pcn", SGD_GRID, _pcn("tanh"),
                           tasks=("xor", "moons", "deep_moons", "xor_bias", "moons_bias", "deep_moons_bias"),
                           note="team's legacy activation (pcn/legacy/PCN_nonlinear.py); toy tasks only"))
register_method(MethodSpec("3q_linear", "3Q linear", "3q", THREEQ_GRID, _threeq(True), linear=True,
                           note="identity hidden and output; lr grid = multiplier on committed lr_ff/lr_fb"))
register_method(MethodSpec("3q_relu", "3Q ReLU", "3q", THREEQ_GRID, _threeq(False),
                           note="committed config; lr grid = multiplier on committed lr_ff/lr_fb"))
register_method(MethodSpec("3q_relu_collapse_cfg", "3Q ReLU, committed collapse config", "3q", [1.0],
                           _threeq_collapse, tasks=("deep_moons",), tune=False,
                           note="run_collapse.py / JEPA Exp 1 config, untuned, for reference"))
register_method(MethodSpec("3q_relu_committed", "3Q ReLU, committed lr (untuned)", "3q", [1.0], _threeq(False),
                           tasks=("mnist", "mnist_deep"), tune=False,
                           note="committed lr_ff/lr_fb (official PDM best config), for reference: the "
                                "3-epoch selection horizon favours larger learning rates"))
register_method(MethodSpec("bp_adam_ce", "BP (Adam, CE, bias) [reference]", "bp", ADAM_GRID, _bp_adam,
                           note="reference row: different loss, optimizer and biases"))
