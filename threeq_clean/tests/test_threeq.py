"""Automated pytest suite verifying 3Q / PDM core math, bug fixes, hooks, and 1-1-1 dynamics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

# Allow running pytest from either PCN-3Q/ or threeq_clean/ without editable install.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.diagnostics import compute_collapse_diagnostics
from threeq_clean.model import ThreeQNetwork


@pytest.mark.parametrize(
    "dims,batch_size",
    [
        ([1, 1, 1], 1),
        ([2, 8, 1], 4),
        ([2, 8, 2], 16),
        ([2, 16, 8, 2], 7),
        ([784, 500, 10], 20),
    ],
)
def test_tensor_shapes_and_matmul_dimensions(dims: list[int], batch_size: int) -> None:
    """Verify forward/backward weight shapes, state buffer shapes, and prediction matmul outputs."""
    model = ThreeQNetwork(
        dims=dims,
        lr_ff=0.01,
        lr_fb=0.005,
        update_u_with="increment",
        x_lr=0.5,
        num_inference_steps=5,
        seed=0,
    )

    assert len(model.forward_layers) == len(dims) - 1
    assert len(model.backward_layers) == len(dims) - 1
    for l in range(len(dims) - 1):
        assert tuple(model.forward_layers[l].weight.shape) == (dims[l + 1], dims[l])
        assert tuple(model.backward_layers[l].weight.shape) == (dims[l], dims[l + 1])

    x = torch.randn(batch_size, dims[0])
    y = torch.randn(batch_size, dims[-1])

    pred = model.predict(x)
    assert tuple(pred.shape) == (batch_size, dims[-1])
    for l, d in enumerate(dims):
        assert tuple(model.xs[l].shape) == (batch_size, d)
        assert tuple(model.us[l].shape) == (batch_size, d)
        assert tuple(model.vfs[l].shape) == (batch_size, d)
        assert tuple(model.vbs[l].shape) == (batch_size, d)

    energy = model.learn(x, y)
    assert math.isfinite(energy) and energy >= 0.0

    # Verify explicit matmul equality v_f^(l+1) = x^(l) W_f^(l)^T and v_b^(l) = x^(l+1) W_b^(l)^T
    model.update_predictions()
    for l in range(len(dims) - 1):
        expected_vf = model.xs[l] @ model.forward_layers[l].weight.T
        expected_vb = model.xs[l + 1] @ model.backward_layers[l].weight.T
        assert torch.allclose(model.vfs[l + 1], expected_vf, atol=1e-5)
        assert torch.allclose(model.vbs[l], expected_vb, atol=1e-5)


@pytest.mark.parametrize("update_u_with", ["mean", "increment"])
@pytest.mark.parametrize("use_gating", [False, True])
def test_single_sample_vs_minibatch_update_consistency(
    update_u_with: str,
    use_gating: bool,
) -> None:
    """Mini-batch weight delta must equal the exact mean of per-sample deltas (fixes legacy .sum bug)."""
    dims = [3, 6, 4, 2]
    batch_size = 5
    torch.manual_seed(123)
    x_batch = torch.randn(batch_size, dims[0])
    y_batch = torch.randn(batch_size, dims[-1])

    common_kwargs = dict(
        dims=dims,
        lr_ff=[0.02, 0.015, 0.01],
        lr_fb=[0.005, 0.008, 0.012],
        update_u_with=update_u_with,
        x_lr=0.4,
        num_inference_steps=15,
        activation="relu",
        output_activation="identity",
        use_gating=use_gating,
        reset_before_learn=True,
        seed=7,
    )

    model_batch = ThreeQNetwork(**common_kwargs)
    init_wf = [layer.weight.detach().clone() for layer in model_batch.forward_layers]
    init_wb = [layer.weight.detach().clone() for layer in model_batch.backward_layers]

    # Single-step batch update
    model_batch.learn(x_batch, y_batch)
    batch_dw_ff = [
        layer.weight.detach() - w0 for layer, w0 in zip(model_batch.forward_layers, init_wf)
    ]
    batch_dw_fb = [
        layer.weight.detach() - w0 for layer, w0 in zip(model_batch.backward_layers, init_wb)
    ]

    # Accumulate independent single-sample deltas from the exact same initial weights
    sum_dw_ff = [torch.zeros_like(w) for w in init_wf]
    sum_dw_fb = [torch.zeros_like(w) for w in init_wb]
    for i in range(batch_size):
        model_single = ThreeQNetwork(**common_kwargs)
        for layer, w0 in zip(model_single.forward_layers, init_wf):
            layer.weight.data.copy_(w0)
        for layer, w0 in zip(model_single.backward_layers, init_wb):
            layer.weight.data.copy_(w0)

        model_single.learn(x_batch[i], y_batch[i])
        for l in range(len(init_wf)):
            sum_dw_ff[l] += model_single.forward_layers[l].weight.detach() - init_wf[l]
            sum_dw_fb[l] += model_single.backward_layers[l].weight.detach() - init_wb[l]

    mean_dw_ff = [d / batch_size for d in sum_dw_ff]
    mean_dw_fb = [d / batch_size for d in sum_dw_fb]

    for l in range(len(init_wf)):
        assert torch.allclose(batch_dw_ff[l], mean_dw_ff[l], atol=1e-6), (
            f"Forward dW mismatch at layer {l}"
        )
        assert torch.allclose(batch_dw_fb[l], mean_dw_fb[l], atol=1e-6), (
            f"Backward dW mismatch at layer {l}"
        )

    # Extra batch-invariance check: repeating 1 sample B times gives the exact same weight update as B=1
    m1 = ThreeQNetwork(**common_kwargs)
    m_rep = ThreeQNetwork(**common_kwargs)
    m1.learn(x_batch[0:1], y_batch[0:1])
    m_rep.learn(x_batch[0:1].repeat(8, 1), y_batch[0:1].repeat(8, 1))
    for l in range(len(init_wf)):
        assert torch.allclose(
            m1.forward_layers[l].weight, m_rep.forward_layers[l].weight, atol=1e-6
        )
        assert torch.allclose(
            m1.backward_layers[l].weight, m_rep.backward_layers[l].weight, atol=1e-6
        )


def test_gating_behavior_at_dead_hidden_state_x1_zero() -> None:
    """At x1 = 0 with nonzero dendritic predictions vf1, vb1:
      - use_gating=True  => gate(x1) == 0 blocks updates to W_f^(0) and W_b^(1).
      - use_gating=False => ungated error (0 - v) drives W_f^(0) and W_b^(1) toward 0.
    """
    x = torch.tensor([[1.0]])
    y = torch.tensor([[2.0]])

    def _make_negative_111(use_gating: bool) -> ThreeQNetwork:
        m = ThreeQNetwork(
            dims=[1, 1, 1],
            lr_ff=0.1,
            lr_fb=0.1,
            update_u_with="mean",
            num_inference_steps=10,
            activation="relu",
            output_activation="identity",
            use_gating=use_gating,
        )
        with torch.no_grad():
            m.forward_layers[0].weight.fill_(-0.5)   # vf1 = -0.5
            m.forward_layers[1].weight.fill_(0.5)
            m.backward_layers[0].weight.fill_(0.5)
            m.backward_layers[1].weight.fill_(-0.5)  # vb1 = -1.0
        return m

    # Case 1: use_gating=True -> x1 = ReLU(-0.75) = 0, gate(x1) = 0 -> ALL weights stay unchanged!
    m_gated = _make_negative_111(use_gating=True)
    m_gated.learn(x, y)
    assert m_gated.xs[1].item() == pytest.approx(0.0, abs=1e-7)
    assert m_gated.forward_layers[0].weight.item() == pytest.approx(-0.5, abs=1e-7)
    assert m_gated.backward_layers[1].weight.item() == pytest.approx(-0.5, abs=1e-7)
    assert m_gated.forward_layers[1].weight.item() == pytest.approx(0.5, abs=1e-7)
    assert m_gated.backward_layers[0].weight.item() == pytest.approx(0.5, abs=1e-7)

    # Case 2: use_gating=False -> x1 = 0, ef1 = 0 - (-0.5) = +0.5, eb1 = 0 - (-1.0) = +1.0
    #   dW_f^(0) = 0.1 * (+0.5) * 1.0 = +0.05  -> -0.5 + 0.05 = -0.45 (shrinks toward 0)
    #   dW_b^(1) = 0.1 * (+1.0) * 2.0 = +0.20  -> -0.5 + 0.20 = -0.30 (shrinks toward 0)
    #   dW_f^(1) = 0 (since pre = x1 = 0), dW_b^(0) = 0 (since pre = x1 = 0)
    m_ungated = _make_negative_111(use_gating=False)
    m_ungated.learn(x, y)
    assert m_ungated.xs[1].item() == pytest.approx(0.0, abs=1e-7)
    assert m_ungated.forward_layers[0].weight.item() == pytest.approx(-0.45, abs=1e-6)
    assert m_ungated.backward_layers[1].weight.item() == pytest.approx(-0.30, abs=1e-6)
    assert m_ungated.forward_layers[1].weight.item() == pytest.approx(0.5, abs=1e-7)
    assert m_ungated.backward_layers[0].weight.item() == pytest.approx(0.5, abs=1e-7)


def test_111_normal_convergence_energy_drops_and_wf_wb_approaches_one() -> None:
    """In 1-1-1 with positive initial weights, energy converges to ~0, y_hat -> y, and wf*wb -> 1."""
    x = torch.tensor([[1.0]])
    y = torch.tensor([[2.0]])

    model = ThreeQNetwork(
        dims=[1, 1, 1],
        lr_ff=0.15,
        lr_fb=0.15,
        update_u_with="mean",
        num_inference_steps=25,
        activation="relu",
        output_activation="identity",
        use_gating=True,
    )
    with torch.no_grad():
        # Match visualization/interactive/3Q.html canonical positive initialization
        model.forward_layers[0].weight.fill_(1.0)
        model.forward_layers[1].weight.fill_(0.5)
        model.backward_layers[0].weight.fill_(0.5)
        model.backward_layers[1].weight.fill_(0.5)

    energies: list[float] = []
    for _ in range(80):
        energies.append(model.learn(x, y))

    pred = model.predict(x).item()
    assert energies[-1] < 1e-6
    assert energies[-1] < energies[0] * 1e-4
    assert pred == pytest.approx(2.0, abs=1e-3)

    wf0 = model.forward_layers[0].weight.item()
    wb0 = model.backward_layers[0].weight.item()
    wf1 = model.forward_layers[1].weight.item()
    wb1 = model.backward_layers[1].weight.item()
    assert wf0 * wb0 == pytest.approx(1.0, abs=1e-3)
    assert wf1 * wb1 == pytest.approx(1.0, abs=1e-3)

    diag = model.diagnostics()
    assert diag.mean_wf_wb_identity_err < 1e-3


@pytest.mark.parametrize("use_gating", [True, False])
def test_111_collapse_hidden_zero_and_output_locked(use_gating: bool) -> None:
    """In 1-1-1 with negative initial weights in the ReLU dead zone, x1 stays 0 and output locks at 0."""
    x = torch.tensor([[1.0]])
    y = torch.tensor([[2.0]])

    model = ThreeQNetwork(
        dims=[1, 1, 1],
        lr_ff=0.1,
        lr_fb=0.1,
        update_u_with="mean",
        num_inference_steps=20,
        activation="relu",
        output_activation="identity",
        use_gating=use_gating,
    )
    with torch.no_grad():
        model.forward_layers[0].weight.fill_(-0.5)
        model.forward_layers[1].weight.fill_(0.6)
        model.backward_layers[0].weight.fill_(0.4)
        model.backward_layers[1].weight.fill_(-0.5)

    for _ in range(80):
        model.learn(x, y)

    pred = model.predict(x).item()
    assert model.xs[1].item() == pytest.approx(0.0, abs=1e-7)
    assert pred == pytest.approx(0.0, abs=1e-7)

    diag = model.diagnostics()
    assert diag.mean_dead_neuron_ratio == pytest.approx(1.0, abs=1e-7)
    assert diag.mean_zero_activation_ratio == pytest.approx(1.0, abs=1e-7)

    # Without gating, weights themselves decay to the trivial zero solution w_f0 -> 0, w_b1 -> 0.
    if not use_gating:
        assert abs(model.forward_layers[0].weight.item()) < 1e-3
        assert abs(model.backward_layers[1].weight.item()) < 1e-3


def test_exact_global_energy_layer_indexing() -> None:
    """Verify E = sum_{l=1..L} MSE(x^l, vf^l) + sum_{l=0..L-1} MSE(x^l, vb^l) without legacy shift bug."""
    model = ThreeQNetwork(dims=[2, 4, 3], seed=42)
    x = torch.tensor([[1.0, -2.0], [0.5, 1.5]])
    y = torch.tensor([[0.2, 0.8, -0.3], [1.0, 0.0, 0.5]])

    model.reset_state(batch_size=2, inputs=x)
    model.xs[1].copy_(torch.tensor([[0.3, 0.0, 0.7, 0.2], [0.1, 0.4, 0.0, 0.9]]))
    model.xs[2].copy_(y)
    model.update_predictions()

    expected_f1 = torch.mean((model.xs[1] - model.vfs[1]) ** 2).item()
    expected_f2 = torch.mean((model.xs[2] - model.vfs[2]) ** 2).item()
    expected_b0 = torch.mean((model.xs[0] - model.vbs[0]) ** 2).item()
    expected_b1 = torch.mean((model.xs[1] - model.vbs[1]) ** 2).item()
    expected_total = expected_f1 + expected_f2 + expected_b0 + expected_b1

    details = model.layer_energies(refresh_predictions=False)
    assert details["forward"] == pytest.approx([expected_f1, expected_f2], rel=1e-6)
    assert details["backward"] == pytest.approx([expected_b0, expected_b1], rel=1e-6)
    assert model.energy(refresh_predictions=False) == pytest.approx(expected_total, rel=1e-6)


def test_increment_equals_mean_when_xlr_is_one() -> None:
    """When x_lr=1.0 and gamma_f + gamma_b = 1.0, increment mode matches mean mode in clamped phase."""
    x = torch.randn(4, 3)
    y = torch.randn(4, 2)
    m_mean = ThreeQNetwork(
        dims=[3, 5, 2], update_u_with="mean", num_inference_steps=10, seed=11
    )
    m_inc = ThreeQNetwork(
        dims=[3, 5, 2], update_u_with="increment", x_lr=1.0, num_inference_steps=10, seed=11
    )
    e_mean = m_mean.learn(x, y)
    e_inc = m_inc.learn(x, y)
    assert e_mean == pytest.approx(e_inc, rel=1e-6, abs=1e-7)
    assert torch.allclose(m_mean.xs[1], m_inc.xs[1], atol=1e-6)


def test_anti_collapse_reg_fn_hook_autograd_and_closed_form() -> None:
    """Verify reg_fn(xs, us) supports both closed-form and autograd-based anti-collapse plugins."""
    torch.manual_seed(0)
    x = torch.randn(8, 4)
    y = torch.randn(8, 2)

    m_base = ThreeQNetwork(dims=[4, 6, 2], lr_ff=0.01, lr_fb=0.01, reg_lr=0.05, seed=9)
    m_hook = ThreeQNetwork(dims=[4, 6, 2], lr_ff=0.01, lr_fb=0.01, reg_lr=0.05, seed=9)

    def vicreg_var_hook(xs: list[torch.Tensor], us: list[torch.Tensor]) -> dict[int, torch.Tensor]:
        # Autograd-based variance-floor loss (hinge on std < 1.0)
        h = xs[1].detach().requires_grad_(True)
        std = torch.sqrt(h.var(dim=0, unbiased=False) + 1e-4)
        loss = torch.relu(1.0 - std).mean()
        (grad_h,) = torch.autograd.grad(loss, h)
        # Return ascent direction (-dL/dh)
        return {1: -grad_h}

    m_base.learn(x, y)
    m_hook.learn(x, y, reg_fn=vicreg_var_hook)

    # Layer 0 -> 1 forward weights must differ due to hook; layer 1 -> 2 forward weights must match.
    diff_w0 = (m_hook.forward_layers[0].weight - m_base.forward_layers[0].weight).abs().max().item()
    diff_w1 = (m_hook.forward_layers[1].weight - m_base.forward_layers[1].weight).abs().max().item()
    assert diff_w0 > 1e-6
    assert diff_w1 == pytest.approx(0.0, abs=1e-7)

    # Diagnostics sanity check
    diag = compute_collapse_diagnostics(
        m_hook.xs,
        [l.weight for l in m_hook.forward_layers],
        [l.weight for l in m_hook.backward_layers],
    )
    assert len(diag.hidden_layers) == 1
    assert len(diag.weight_pairs) == 2
    assert 0.0 <= diag.mean_dead_neuron_ratio <= 1.0
    assert 0.0 <= diag.mean_wf_wb_angle_deg <= 180.0


def test_hidden_only_gating_leaves_output_layer_ungated() -> None:
    """use_gating=True, gate_output=False gates hidden layers but keeps zero-target output units active."""
    x = torch.tensor([[1.0, -0.5], [0.2, 0.8]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # one-hot with zero entries on output layer

    def _make(use_gating: bool, gate_output: bool) -> ThreeQNetwork:
        m = ThreeQNetwork(
            dims=[2, 4, 2],
            activation="relu",
            output_activation="relu",
            use_gating=use_gating,
            gate_output=gate_output,
            lr_ff=0.1,
            lr_fb=0.1,
            seed=7,
        )
        m.reset_state(batch_size=2, inputs=x)
        # Unit 0 & 2 dead across batch; unit 1 & 3 active.
        m.xs[1].copy_(torch.tensor([[0.0, 0.6, 0.0, 0.4], [0.0, 0.3, 0.0, 0.9]]))
        m.xs[2].copy_(y)
        m.update_predictions()
        return m

    m_none = _make(False, True)
    m_full = _make(True, True)
    m_hidden = _make(True, False)

    d_none = m_none.update_weights()
    d_full = m_full.update_weights()
    d_hidden = m_hidden.update_weights()

    # Hidden layer forward & feedback deltas match full gating (dead rows 0 & 2 strictly zeroed).
    assert torch.allclose(d_hidden["dW_ff"][0], d_full["dW_ff"][0], atol=1e-7)
    assert torch.allclose(d_hidden["dW_fb"][1], d_full["dW_fb"][1], atol=1e-7)
    assert torch.allclose(d_hidden["dW_ff"][0][[0, 2]], torch.zeros_like(d_hidden["dW_ff"][0][[0, 2]]))
    assert torch.allclose(d_hidden["dW_fb"][1][[0, 2]], torch.zeros_like(d_hidden["dW_fb"][1][[0, 2]]))

    # Output layer delta matches ungated model and differs from full-gated model (which zeroes y==0 terms).
    assert torch.allclose(d_hidden["dW_ff"][1], d_none["dW_ff"][1], atol=1e-7)
    assert not torch.allclose(d_hidden["dW_ff"][1], d_full["dW_ff"][1], atol=1e-5)
