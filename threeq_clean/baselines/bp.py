"""Backpropagation baselines with the same layer sizes as 3Q / PCN.

BPNetwork: MLP with hidden activation f and a linear readout, no bias by default (same
parameter count as 3Q's forward weights and the PCN; `bias=True` adds learned biases),
trained by plain SGD on the same loss scale the local rules use:

    loss = 1/2 * mean_batch sum_units (y_hat - y)^2

The backward pass is written out explicitly (delta rule) so the tests can check it
against autograd:

    delta_L = y_hat - y,   delta_l = (delta_{l+1} W_l) * f'(z_l),   dloss/dW_l = mean_b delta_{l+1} a_l^T

BPAdamCE: reference row only. Same dims and hidden activation, with biases, softmax
cross-entropy (sigmoid BCE for a single output unit) and Adam, i.e. the form of the
official PDM BP baseline (contrastive_pdm/Simulations/MNIST/BP_Adam.py).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..activations import get_activation_spec
from .pcn import _init_weight


class BPNetwork:
    def __init__(
        self,
        dims: Sequence[int],
        *,
        activation: str = "relu",
        lr: float = 0.1,
        weight_init: str = "xavier_uniform",
        init_scale: float = 1.0,
        bias: bool = False,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dims = [int(d) for d in dims]
        self.L = len(self.dims) - 1
        self.act = get_activation_spec(activation)
        self.lr = float(lr)
        self.device = torch.device(device)
        self.dtype = dtype
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.weights: list[torch.Tensor] = []
        for l in range(self.L):
            w = torch.empty(self.dims[l + 1], self.dims[l], dtype=dtype)
            _init_weight(w, weight_init, init_scale, gen)
            self.weights.append(w.to(self.device))
        self.biases: list[torch.Tensor] | None = (
            [torch.zeros(d, device=self.device, dtype=dtype) for d in self.dims[1:]] if bias else None
        )
        self.last_loss = float("nan")

    def _prep(self, t: torch.Tensor) -> torch.Tensor:
        t = t.to(device=self.device, dtype=self.dtype)
        return t.unsqueeze(0) if t.dim() == 1 else t

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Returns pre-activations zs[1..L] (zs[0] = None) and activities as[0..L]."""
        a = self._prep(x)
        zs: list[torch.Tensor | None] = [None]
        acts = [a]
        for l in range(self.L):
            z = acts[l] @ self.weights[l].T
            if self.biases is not None:
                z = z + self.biases[l]
            zs.append(z)
            acts.append(z if l == self.L - 1 else self.act.fn(z))
        return zs, acts

    @torch.no_grad()
    def gradients(self, x: torch.Tensor, y: torch.Tensor) -> tuple[list[torch.Tensor], float]:
        grads, _, loss = self.all_gradients(x, y)
        return grads, loss

    @torch.no_grad()
    def all_gradients(self, x: torch.Tensor, y: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
        """Weight gradients, bias gradients (mean_b delta_{l+1}) and the loss."""
        zs, acts = self.forward(x)
        y = self._prep(y)
        batch = y.shape[0]
        delta = acts[-1] - y
        loss = float((0.5 * (delta * delta).sum(dim=1).mean()).item())
        grads: list[torch.Tensor] = [torch.empty(0)] * self.L
        bgrads: list[torch.Tensor] = [torch.empty(0)] * self.L
        for l in range(self.L - 1, -1, -1):
            grads[l] = delta.T @ acts[l] / batch
            bgrads[l] = delta.mean(dim=0)
            if l > 0:
                delta = (delta @ self.weights[l]) * self.act.gate_fn(self.act.fn(zs[l]))
        return grads, bgrads, loss

    @torch.no_grad()
    def learn(self, x: torch.Tensor, y: torch.Tensor, lr_scale: float = 1.0) -> float:
        grads, bgrads, loss = self.all_gradients(x, y)
        step = self.lr * float(lr_scale)
        for w, g in zip(self.weights, grads):
            w.sub_(step * g)
        if self.biases is not None:
            for b, g in zip(self.biases, bgrads):
                b.sub_(step * g)
        self.last_loss = loss
        return loss

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        _, acts = self.forward(x)
        return acts[-1].clone(), [a.clone() for a in acts[1:-1]]

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[1][-1].clone()


class BPAdamCE:
    """Reference: MLP with biases, softmax-CE (or sigmoid-BCE for 1 output) and Adam."""

    def __init__(
        self,
        dims: Sequence[int],
        *,
        activation: str = "relu",
        lr: float = 1e-3,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.dims = [int(d) for d in dims]
        self.act = get_activation_spec(activation)
        self.device = torch.device(device)
        if seed is not None:
            torch.manual_seed(seed)
        self.layers = nn.ModuleList(
            [nn.Linear(self.dims[l], self.dims[l + 1]) for l in range(len(self.dims) - 1)]
        ).to(self.device)
        self.base_lr = float(lr)
        self.opt = torch.optim.Adam(self.layers.parameters(), lr=self.base_lr)
        self.last_loss = float("nan")

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        a = x.to(self.device, torch.float32)
        hidden: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            a = layer(a)
            if i < len(self.layers) - 1:
                a = self.act.fn(a)
                hidden.append(a)
        return a, hidden

    def learn(self, x: torch.Tensor, y: torch.Tensor, lr_scale: float = 1.0) -> float:
        for g in self.opt.param_groups:
            g["lr"] = self.base_lr * float(lr_scale)
        logits, _ = self._logits(x)
        y = y.to(self.device, torch.float32)
        if logits.shape[-1] == 1:
            loss = F.binary_cross_entropy_with_logits(logits, y)
        else:
            loss = F.cross_entropy(logits, y.argmax(dim=-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.item())
        return self.last_loss

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, hidden = self._logits(x)
        out = torch.sigmoid(logits) if logits.shape[-1] == 1 else torch.softmax(logits, dim=-1)
        return out, [h.clone() for h in hidden]

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_eval(x)[0]


__all__ = ["BPNetwork", "BPAdamCE"]
