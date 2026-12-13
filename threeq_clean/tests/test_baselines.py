"""Tests for the same-scale baselines: PCN (linear / nonlinear), BP, and the 3Q adapter."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from threeq_clean.baselines import (
    METHODS,
    TASKS,
    BPAdamCE,
    BPNetwork,
    MethodSpec,
    PCNetwork,
    ThreeQLearner,
    register_method,
    threeq_kwargs,
)
from threeq_clean.model import ThreeQNetwork

REPO_ROOT = Path(__file__).resolve().parents[2]
D64 = torch.float64


def _batch(dims, n=7, seed=0, dtype=D64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dims[0], generator=g, dtype=dtype)
    y = torch.randn(n, dims[-1], generator=g, dtype=dtype)
    return x, y


# ----------------------------------------------------------------------------- shapes
@pytest.mark.parametrize("dims", [[3, 1], [2, 16, 1], [5, 7, 6, 3]])
def test_shapes(dims):
    x, y = _batch(dims, dtype=torch.float32)
    for learner in (
        PCNetwork(dims, activation="relu", seed=0),
        PCNetwork(dims, activation="identity", seed=0),
        BPNetwork(dims, seed=0),
        BPAdamCE(dims, seed=0),
    ):
        loss = learner.learn(x, y)
        out, hidden = learner.forward_eval(x)
        assert out.shape == (x.shape[0], dims[-1])
        assert [h.shape for h in hidden] == [(x.shape[0], d) for d in dims[1:-1]]
        assert loss == loss  # finite, not NaN


def test_threeq_adapter_shapes_and_linear_switch():
    task = TASKS["deep_moons"]
    kw = threeq_kwargs(task, lr_multiplier=2.0, seed=0, linear=True)
    assert kw["activation"] == "identity" and kw["output_activation"] == "identity"
    assert kw["lr_ff"] == pytest.approx([0.1, 0.1, 0.1]) and kw["lr_fb"] == pytest.approx([0.004] * 3)
    learner = ThreeQLearner(ThreeQNetwork(**threeq_kwargs(task, seed=0)))
    x, y = _batch(task.dims, dtype=torch.float32)
    learner.learn(x, y, lr_scale=0.5)
    out, hidden = learner.forward_eval(x)
    assert out.shape == (7, 2) and [h.shape for h in hidden] == [(7, 16), (7, 8)]


# ----------------------------------------------------------------------------- linear PCN equilibria
def test_linear_pcn_free_relaxation_converges_to_feedforward():
    dims = [4, 5, 6, 3]
    net = PCNetwork(dims, activation="identity", x_lr=0.1, num_inference_steps=3000,
                    hidden_init="zeros", seed=1, dtype=D64)
    x, _ = _batch(dims)
    relaxed = net.relax(net.initial_states(x, None), clamp_output=False)
    ff = net.feedforward(x)
    for a, b in zip(relaxed, ff):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=0)
    assert net.energy(relaxed) < 1e-18


def test_linear_pcn_clamped_equilibrium_matches_closed_form():
    dims = [4, 5, 6, 3]
    net = PCNetwork(dims, activation="identity", x_lr=0.1, num_inference_steps=4000, seed=2, dtype=D64)
    x, y = _batch(dims, seed=3)
    xs = net.relax(net.initial_states(x, y), clamp_output=True)
    W0, W1, W2 = net.weights
    n1, n2 = dims[1], dims[2]
    # dF/dx1 = (x1 - W0 x0) - W1^T (x2 - W1 x1) = 0 ;  dF/dx2 = (x2 - W1 x1) - W2^T (y - W2 x2) = 0
    A = torch.zeros(n1 + n2, n1 + n2, dtype=D64)
    A[:n1, :n1] = torch.eye(n1, dtype=D64) + W1.T @ W1
    A[:n1, n1:] = -W1.T
    A[n1:, :n1] = -W1
    A[n1:, n1:] = torch.eye(n2, dtype=D64) + W2.T @ W2
    b = torch.cat([x @ W0.T, y @ W2], dim=1)
    h = torch.linalg.solve(A, b.T).T
    torch.testing.assert_close(xs[1], h[:, :n1], atol=1e-9, rtol=0)
    torch.testing.assert_close(xs[2], h[:, n1:], atol=1e-9, rtol=0)


# ----------------------------------------------------------------------------- PCN weight updates
@pytest.mark.parametrize("activation", ["identity", "relu", "tanh"])
def test_pcn_update_is_negative_energy_gradient_and_local(activation):
    dims = [4, 6, 5, 3]
    net = PCNetwork(dims, activation=activation, num_inference_steps=10, seed=4, dtype=D64)
    x, y = _batch(dims, seed=5)
    xs = net.relax(net.initial_states(x, y), clamp_output=True)
    dws = net.weight_updates(xs)

    ws = [w.clone().requires_grad_(True) for w in net.weights]
    energy = 0.0
    for l in range(len(ws)):
        mu = net.phi(l, xs[l]) @ ws[l].T
        energy = energy + 0.5 * ((xs[l + 1] - mu) ** 2).sum(dim=1).mean()
    grads = torch.autograd.grad(energy, ws)
    for dw, g in zip(dws, grads):
        torch.testing.assert_close(dw, -g, atol=1e-12, rtol=0)

    # Locality: with the states held fixed, dW_l depends only on W_l (through e_{l+1}),
    # never on the weights of other layers.
    for l in range(len(dws)):
        saved = [w.clone() for w in net.weights]
        for k in range(len(net.weights)):
            if k != l:
                net.weights[k].mul_(-3.0).add_(0.7)
        torch.testing.assert_close(net.weight_updates(xs)[l], dws[l], atol=0, rtol=0)
        net.weights = saved


@pytest.mark.parametrize("activation", ["tanh", "identity"])
def test_pcn_clamped_equilibrium_errors_follow_backprop_recursion(activation):
    """Whittington & Bogacz (2017): at a clamped equilibrium dx_l = 0, so the prediction errors
    obey the backprop delta recursion e_l = phi'(x_l) * (e_{l+1} W_l), evaluated at the relaxed
    states. (They are not -beta * the BP gradient of the unclamped loss: the output error itself
    shrinks as x_{L-1} moves toward the target.) Smooth activations only: with ReLU the energy has
    a kink at 0 and units sitting there chatter across it, so there is no exact fixed point."""
    dims = [4, 6, 5, 3]
    pcn = PCNetwork(dims, activation=activation, x_lr=0.1, num_inference_steps=6000, seed=6, dtype=D64)
    x, y = _batch(dims, seed=7)
    xs = pcn.relax(pcn.initial_states(x, y), clamp_output=True)
    es = pcn.errors(xs)
    for l in range(1, pcn.L):
        backprop_delta = pcn.dphi(l, xs[l]) * (es[l + 1] @ pcn.weights[l])
        torch.testing.assert_close(es[l], backprop_delta, atol=1e-10, rtol=0)
    assert float(es[-1].abs().max()) > 1e-3  # the check is not vacuous


# ----------------------------------------------------------------------------- BP gradients
@pytest.mark.parametrize("activation", ["relu", "tanh", "identity"])
def test_bp_manual_gradients_match_autograd(activation):
    dims = [5, 8, 7, 3]
    net = BPNetwork(dims, activation=activation, seed=8, dtype=D64)
    x, y = _batch(dims, n=9, seed=9)
    grads, loss = net.gradients(x, y)
    ws = [w.clone().requires_grad_(True) for w in net.weights]
    a = x
    for l, w in enumerate(ws):
        a = a @ w.T
        if l < len(ws) - 1:
            a = net.act.fn(a)
    ref_loss = 0.5 * ((a - y) ** 2).sum(dim=1).mean()
    ref = torch.autograd.grad(ref_loss, ws)
    assert loss == pytest.approx(float(ref_loss.detach()))
    for g, r in zip(grads, ref):
        torch.testing.assert_close(g, r, atol=1e-12, rtol=0)


def test_bp_and_pcn_feedforward_are_the_same_function():
    dims = [5, 8, 7, 3]
    pcn = PCNetwork(dims, activation="relu", seed=10, dtype=D64)
    bp = BPNetwork(dims, activation="relu", seed=10, dtype=D64)
    x, _ = _batch(dims, seed=11)
    torch.testing.assert_close(pcn.predict(x), bp.predict(x), atol=0, rtol=0)


# ----------------------------------------------------------------------------- team reference code
def _load_team_module(monkeypatch, rel_path: str):
    for name in ("seaborn", "imageio", "tqdm"):
        if importlib.util.find_spec(name) is None:
            stub = types.ModuleType(name)
            if name == "tqdm":
                stub.tqdm = lambda it, *a, **k: it
            monkeypatch.setitem(sys.modules, name, stub)
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(f"_team_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_weights_into_team(team, net):
    with torch.no_grad():
        for layer, w in zip(team.forward_layers, net.weights):
            layer.weight.copy_(w.to(layer.weight.dtype))


def test_linear_pcn_matches_team_pcn_py(monkeypatch):
    team_mod = _load_team_module(monkeypatch, "pcn/PCN.py")
    dims = [6, 9, 7, 4]
    x, y = _batch(dims, n=5, seed=12, dtype=torch.float32)
    ours = PCNetwork(dims, activation="identity", lr=0.05, x_lr=0.1, num_inference_steps=20, seed=13)
    team = team_mod.PCN(dims, batch_size=5, x_lr=0.1, w_lr=0.05, num_inference_iterations=20, seed=0)
    _copy_weights_into_team(team, ours)
    for _ in range(3):
        ours.learn(x, y)
        team.learn(x, y)
    for layer, w in zip(team.forward_layers, ours.weights):
        torch.testing.assert_close(layer.weight.detach(), w, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(team.predict(x), ours.predict(x), atol=1e-5, rtol=1e-5)


def _team_learn_with_fresh_predictions(team, x, y):
    """pcn/legacy/PCN_nonlinear.PCN.learn, but with update_vs() before update_ws().

    The legacy learn() skips that refresh, so its weight step uses predictions from before the
    last state update (one relaxation step stale); pcn/PCN.py does refresh. Everything else is
    the legacy code path unchanged."""
    team._ensure_capacity(x.shape[0])
    team.reset_xs()
    team.xs[0].copy_(x)
    team.xs[-1].copy_(y)
    for _ in range(team.num_inference_iterations):
        team.update_vs()
        team.update_xs(is_include_input_layer=False, is_include_last_layer=False)
    team.update_vs()
    team.update_ws()


def test_tanh_pcn_matches_team_legacy_nonlinear(monkeypatch):
    team_mod = _load_team_module(monkeypatch, "pcn/legacy/PCN_nonlinear.py")
    dims = [6, 9, 7, 4]
    x, y = _batch(dims, n=5, seed=14, dtype=torch.float32)
    ours = PCNetwork(dims, activation="tanh", lr=0.05, x_lr=0.1, num_inference_steps=20, seed=15,
                     activate_input=True, hidden_init="zeros", predict_mode="relax")
    team = team_mod.PCN(dims, batch_size=5, x_lr=0.1, w_lr=0.05, num_inference_iterations=20, seed=0)
    _copy_weights_into_team(team, ours)
    for _ in range(3):
        ours.learn(x, y)
        _team_learn_with_fresh_predictions(team, x, y)
    for layer, w in zip(team.forward_layers, ours.weights):
        torch.testing.assert_close(layer.weight.detach(), w, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(team.predict(x), ours.predict(x), atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------------- registry
def test_register_method_adds_a_runnable_method():
    def build(task, lr, seed):
        return PCNetwork(task.dims, activation="relu", lr=lr, seed=seed)

    spec = register_method(MethodSpec("_test_plugin", "plugin", "pcn", [0.1], build, tasks=("xor",)))
    try:
        assert METHODS["_test_plugin"] is spec
        learner = spec.build(TASKS["xor"], 0.1, 0)
        out, hidden = learner.forward_eval(torch.zeros(4, 2))
        assert out.shape == (4, 1) and hidden[0].shape == (4, 16)
    finally:
        METHODS.pop("_test_plugin", None)


# ----------------------------------------------------------------------------- biases
def test_pcn_bias_update_is_negative_energy_gradient():
    dims = [4, 6, 3]
    net = PCNetwork(dims, activation="tanh", num_inference_steps=10, bias=True, seed=16, dtype=D64)
    for b in net.biases:
        b.normal_(0.0, 0.3)
    x, y = _batch(dims, seed=17)
    xs = net.relax(net.initial_states(x, y), clamp_output=True)
    dbs = net.bias_updates(xs)
    bs = [b.clone().requires_grad_(True) for b in net.biases]
    energy = sum(
        0.5 * ((xs[l + 1] - (net.phi(l, xs[l]) @ net.weights[l].T + bs[l])) ** 2).sum(dim=1).mean()
        for l in range(len(bs))
    )
    for db, g in zip(dbs, torch.autograd.grad(energy, bs)):
        torch.testing.assert_close(db, -g, atol=1e-12, rtol=0)


def test_bp_bias_gradients_match_autograd():
    dims = [5, 8, 3]
    net = BPNetwork(dims, activation="relu", bias=True, seed=18, dtype=D64)
    for b in net.biases:
        b.normal_(0.0, 0.3)
    x, y = _batch(dims, n=9, seed=19)
    _, bgrads, _ = net.all_gradients(x, y)
    bs = [b.clone().requires_grad_(True) for b in net.biases]
    a = x
    for l, (w, b) in enumerate(zip(net.weights, bs)):
        a = a @ w.T + b
        if l < len(bs) - 1:
            a = torch.relu(a)
    loss = 0.5 * ((a - y) ** 2).sum(dim=1).mean()
    for g, r in zip(bgrads, torch.autograd.grad(loss, bs)):
        torch.testing.assert_close(g, r, atol=1e-12, rtol=0)


def test_bias_tasks_turn_on_bias_everywhere():
    task = TASKS["moons_bias"]
    assert task.bias and threeq_kwargs(task, seed=0)["bias"] is True
    assert METHODS["pcn_relu"].build(task, 0.1, 0).biases is not None
    assert METHODS["bp_sgd"].build(task, 0.1, 0).biases is not None
    model = METHODS["3q_relu"].build(task, 1.0, 0).model
    assert model.forward_layers[0].bias is not None
