"""Discriminative predictive coding network (PCN), Whittington & Bogacz (2017) form.

Layers x_0 (input), x_1 .. x_{L-1} (hidden value nodes), x_L (output). Predictions
flow input -> output:

    mu_{l+1} = W_l phi_l(x_l),      e_{l+1} = x_{l+1} - mu_{l+1},     l = 0 .. L-1
    F = 1/2 * sum_{l=1..L} ||e_l||^2            (summed over units, averaged over the batch)

phi_0 is the identity by default (raw input, as 3Q and the MLP see it), phi_l = f for
hidden layers, and the output layer is linear, so the feedforward sweep
x_{l+1} = W_l phi_l(x_l) is exactly an MLP with hidden activation f and a linear readout.

Training (input and target clamped): hidden nodes start at the feedforward sweep and
relax by gradient descent on F,

    x_l <- x_l + x_lr * ( -e_l + phi_l'(x_l) * (e_{l+1} W_l) ),     l = 1 .. L-1  (synchronous)

then every weight takes a local Hebbian step, the negative energy gradient:

    dW_l = lr * mean_batch( e_{l+1} phi_l(x_l)^T ) = -lr * dF/dW_l

Prediction: the feedforward sweep. With the output free, it sets every error to zero, so
it is the exact minimum of F that a free relaxation converges to.

`activate_input=True`, `hidden_init="zeros"` and `predict_mode="relax"` reproduce the
team's earlier pcn/legacy/PCN_nonlinear.py; the defaults reproduce pcn/PCN.py when
activation="identity".
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from ..activations import get_activation_spec


class PCNetwork:
    def __init__(
        self,
        dims: Sequence[int],
        *,
        activation: str = "relu",
        lr: float = 0.01,
        x_lr: float = 0.1,
        num_inference_steps: int = 20,
        weight_init: str = "xavier_uniform",
        init_scale: float = 1.0,
        activate_input: bool = False,
        hidden_init: str = "feedforward",
        predict_mode: str = "feedforward",
        bias: bool = False,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if len(dims) < 2:
            raise ValueError(f"dims must contain at least [input_dim, output_dim], got {dims}.")
        if hidden_init not in {"feedforward", "zeros"}:
            raise ValueError(f"hidden_init must be 'feedforward' or 'zeros', got {hidden_init!r}.")
        if predict_mode not in {"feedforward", "relax"}:
            raise ValueError(f"predict_mode must be 'feedforward' or 'relax', got {predict_mode!r}.")
        self.dims = [int(d) for d in dims]
        self.L = len(self.dims) - 1
        self.act = get_activation_spec(activation)
        self.activation = self.act.name
        self.lr = float(lr)
        self.x_lr = float(x_lr)
        self.num_inference_steps = int(num_inference_steps)
        self.activate_input = bool(activate_input)
        self.hidden_init = hidden_init
        self.predict_mode = predict_mode
        self.device = torch.device(device)
        self.dtype = dtype

        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.weights: list[torch.Tensor] = []
        for l in range(self.L):
            w = torch.empty(self.dims[l + 1], self.dims[l], dtype=dtype)
            _init_weight(w, weight_init, init_scale, gen)
            self.weights.append(w.to(self.device))
        # optional learned bias b_l (zero-initialised): mu_{l+1} = W_l phi(x_l) + b_l, db_l = lr * mean_b e_{l+1}
        self.biases: list[torch.Tensor] | None = (
            [torch.zeros(d, device=self.device, dtype=dtype) for d in self.dims[1:]] if bias else None
        )
        self.last_energy = float("nan")

    # ------------------------------------------------------------------ helpers
    def phi(self, l: int, x: torch.Tensor) -> torch.Tensor:
        if l == 0 and not self.activate_input:
            return x
        return self.act.fn(x)

    def dphi(self, l: int, x: torch.Tensor) -> torch.Tensor:
        if l == 0 and not self.activate_input:
            return torch.ones_like(x)
        return self.act.gate_fn(self.act.fn(x))

    def _prep(self, t: torch.Tensor) -> torch.Tensor:
        t = t.to(device=self.device, dtype=self.dtype)
        return t.unsqueeze(0) if t.dim() == 1 else t

    def mu(self, l: int, x_l: torch.Tensor) -> torch.Tensor:
        """Prediction of layer l+1 from layer l."""
        out = self.phi(l, x_l) @ self.weights[l].T
        return out if self.biases is None else out + self.biases[l]

    def feedforward(self, x0: torch.Tensor) -> list[torch.Tensor]:
        xs = [self._prep(x0)]
        for l in range(self.L):
            xs.append(self.mu(l, xs[l]))
        return xs

    def errors(self, xs: Sequence[torch.Tensor]) -> list[torch.Tensor | None]:
        """es[l] = x_l - W_{l-1} phi(x_{l-1}) for l = 1..L; es[0] is None."""
        es: list[torch.Tensor | None] = [None]
        for l in range(1, self.L + 1):
            es.append(xs[l] - self.mu(l - 1, xs[l - 1]))
        return es

    def energy(self, xs: Sequence[torch.Tensor]) -> float:
        es = self.errors(xs)
        return float(sum(0.5 * (e * e).sum(dim=1).mean() for e in es[1:]).item())

    def initial_states(self, x: torch.Tensor, y: torch.Tensor | None) -> list[torch.Tensor]:
        x0 = self._prep(x)
        if self.hidden_init == "feedforward":
            xs = self.feedforward(x0)
        else:
            xs = [x0] + [torch.zeros(x0.shape[0], d, device=self.device, dtype=self.dtype) for d in self.dims[1:]]
        if y is not None:
            xs[-1] = self._prep(y).clone()
        return xs

    @torch.no_grad()
    def relax(self, xs: list[torch.Tensor], *, clamp_output: bool, steps: int | None = None) -> list[torch.Tensor]:
        steps = self.num_inference_steps if steps is None else int(steps)
        last = self.L if not clamp_output else self.L - 1
        for _ in range(steps):
            es = self.errors(xs)
            new_xs = list(xs)
            for l in range(1, last + 1):
                dx = -es[l]
                if l < self.L:
                    dx = dx + self.dphi(l, xs[l]) * (es[l + 1] @ self.weights[l])
                new_xs[l] = xs[l] + self.x_lr * dx
            xs = new_xs
        return xs

    @torch.no_grad()
    def weight_updates(self, xs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Local Hebbian updates dW_l = mean_b e_{l+1} phi(x_l)^T (= -dF/dW_l), before lr."""
        es = self.errors(xs)
        batch = xs[0].shape[0]
        return [es[l + 1].T @ self.phi(l, xs[l]) / batch for l in range(self.L)]

    @torch.no_grad()
    def bias_updates(self, xs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """db_l = mean_b e_{l+1} (= -dF/db_l), before lr."""
        es = self.errors(xs)
        return [es[l + 1].mean(dim=0) for l in range(self.L)]

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def learn(self, x: torch.Tensor, y: torch.Tensor, lr_scale: float = 1.0) -> float:
        xs = self.initial_states(x, y)
        xs = self.relax(xs, clamp_output=True)
        dws = self.weight_updates(xs)
        dbs = self.bias_updates(xs) if self.biases is not None else None
        self.last_energy = self.energy(xs)
        step = self.lr * float(lr_scale)
        for w, dw in zip(self.weights, dws):
            w.add_(step * dw)
        if dbs is not None:
            for b, db in zip(self.biases, dbs):
                b.add_(step * db)
        return self.last_energy

    @torch.no_grad()
    def states_for_eval(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.predict_mode == "feedforward":
            return self.feedforward(x)
        return self.relax(self.initial_states(x, None), clamp_output=False)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.states_for_eval(x)[-1].clone()

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Output and hidden firing rates phi(x_l), l = 1..L-1."""
        xs = self.states_for_eval(x)
        return xs[-1].clone(), [self.phi(l, xs[l]).clone() for l in range(1, self.L)]


def _init_weight(w: torch.Tensor, method: str, scale: float, gen: torch.Generator | None) -> None:
    fan_out, fan_in = w.shape
    if method == "xavier_uniform":
        bound = scale * math.sqrt(6.0 / (fan_in + fan_out))
        w.uniform_(-bound, bound, generator=gen)
    elif method == "normal":
        w.normal_(0.0, scale, generator=gen)
    else:
        raise ValueError(f"Unknown weight_init {method!r}")
