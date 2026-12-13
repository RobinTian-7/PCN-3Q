"""Unit tests for the JEPA-style anti-collapse module (threeq_clean/jepa.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.anti_collapse import VICRegHook
from threeq_clean.jepa import (
    JEPAConfig,
    JEPAThreeQNetwork,
    SIGRegHook,
    epps_pulley,
    random_directions,
    sigreg_loss,
    sigreg_signal,
)

DIMS = [6, 9, 7, 3]


def _states(batch: int = 12, seed: int = 0) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    us = [torch.randn(batch, d, generator=g) * 0.3 for d in DIMS]
    xs = [torch.relu(u) for u in us]
    xs[0] = us[0].clone()
    return xs, us


def _net(**jepa_kw) -> JEPAThreeQNetwork:
    return JEPAThreeQNetwork(
        DIMS, jepa=JEPAConfig(**jepa_kw), update_u_with="mean", num_inference_steps=5, seed=0,
    )


# -- SIGReg ----------------------------------------------------------------------------------------


def test_epps_pulley_small_for_gaussian_large_for_collapsed() -> None:
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(4000, 3, generator=g)
    collapsed = torch.zeros(4000, 3)
    shifted = torch.randn(4000, 3, generator=g) * 0.1 + 1.0
    ep_g = epps_pulley(gauss)
    assert ep_g.shape == (3,)
    assert float(ep_g.max()) < 5.0          # O(1) under the null
    assert float(epps_pulley(collapsed).min()) > 50.0
    assert float(epps_pulley(shifted).min()) > 50.0


def test_sigreg_signal_matches_autograd_and_lowers_loss() -> None:
    g = torch.Generator().manual_seed(1)
    state = torch.randn(32, 10, generator=g) * 0.05 - 0.2       # shrunken and shifted: far from N(0, s^2)
    dirs = random_directions(10, 16, generator=g, device=state.device, dtype=state.dtype)
    sig, loss0 = sigreg_signal(state, dirs, target_std=0.5)
    z = (state / 0.5).requires_grad_(True)
    (grad_z,) = torch.autograd.grad(sigreg_loss(z, dirs), z)
    assert torch.allclose(sig, -grad_z / 0.5, atol=1e-6)
    loss1 = float(sigreg_loss((state + 1e-3 * sig) / 0.5, dirs))
    assert loss1 < loss0


def test_sigreg_hook_shapes_locality_and_dead_unit_revival() -> None:
    xs, us = _states()
    hook = SIGRegHook(target_std=0.5, num_slices=8, seed=3)
    out = hook(xs, us)
    assert sorted(out) == [1, 2]
    for l, s in out.items():
        assert s.shape == us[l].shape
    # Locality: perturbing every other layer leaves layer 1's signal unchanged (same random directions).
    xs2 = [t.clone() for t in xs]
    us2 = [t.clone() for t in us]
    for l in (0, 2, 3):
        us2[l] = us2[l] + 1.0
        xs2[l] = xs2[l] + 1.0
    s_a = SIGRegHook(target_std=0.5, num_slices=8, seed=3).layer_signal(1, us[1])
    s_b = SIGRegHook(target_std=0.5, num_slices=8, seed=3)(xs2, us2)[1]
    assert torch.allclose(s_a, s_b)
    # A unit whose pre-activation is negative on every sample (dead ReLU) is pushed up by SIGReg on u,
    # while VICReg on x = relu(u) gives it exactly zero signal.
    us[1][:, 0] = -1.0 + 0.05 * torch.randn(us[1].shape[0])
    xs[1] = torch.relu(us[1])
    s_sig = SIGRegHook(target_std=0.5, num_slices=64, seed=0)(xs, us)[1][:, 0]
    s_vic = VICRegHook(lam_var=1.0, lam_cov=0.5, target_std=0.2)(xs, us)[1][:, 0]
    assert float(s_sig.mean()) > 0.0
    assert torch.count_nonzero(s_vic) == 0


# -- two-view latent prediction ------------------------------------------------------------------


def test_learn_uses_two_views_and_predict_uses_one() -> None:
    net = _net(augment="noise", aug_strength=0.1)
    x = torch.randn(5, DIMS[0])
    y = torch.rand(5, DIMS[-1])
    net.learn(x, y)
    assert all(t.shape[0] == 10 for t in net.xs)   # both views relaxed side by side
    out = net.predict(x)
    assert out.shape == (5, DIMS[-1])
    assert all(t.shape[0] == 5 for t in net.xs)


def test_prediction_signal_is_local_and_descends_its_loss() -> None:
    net = _net()
    xs, us = _states(batch=8)
    g = torch.Generator().manual_seed(4)
    net._targets = {l: torch.rand(8, DIMS[l], generator=g) for l in (1, 2)}
    for l in (1, 2):
        net.predictors[l] = torch.eye(DIMS[l]) + 0.1 * torch.randn(DIMS[l], DIMS[l], generator=g)
    P1 = net.predictors[1].clone()
    net.jepa.predictor = "identity"                      # freeze P so the hook is a pure function
    s = net._jepa_hook(xs, us)
    # locality: changing other layers does not change layer 1's signal
    xs2 = [t.clone() for t in xs]
    xs2[0] += 1.0
    xs2[2] += 1.0
    xs2[3] += 1.0
    s2 = net._jepa_hook(xs2, us)
    assert torch.allclose(s[1], s2[1])
    # the signal is -dL/dx of L = 0.5 * ||P x - t||^2 and lowers L
    x1 = xs[1].clone().requires_grad_(True)
    loss = 0.5 * ((x1 @ P1.T - net._targets[1]) ** 2).sum()
    (grad,) = torch.autograd.grad(loss, x1)
    assert torch.allclose(s[1], (-grad).clamp(-5, 5), atol=1e-6)
    before = float(loss.detach())
    after = float(0.5 * (((xs[1] + 1e-3 * s[1]) @ P1.T - net._targets[1]) ** 2).sum())
    assert after < before


def test_predictor_delta_rule_reduces_error() -> None:
    net = _net(predictor_lr=0.5)
    xs, us = _states(batch=16)
    g = torch.Generator().manual_seed(5)
    target = xs[1] @ (torch.eye(DIMS[1]) * 1.7 + 0.05 * torch.randn(DIMS[1], DIMS[1], generator=g)).T
    net._targets = {1: target, 2: xs[2].clone()}
    errs = []
    for _ in range(20):
        errs.append(float(((xs[1] @ net.predictors[1].T - target) ** 2).mean()))
        net._jepa_hook(xs, us)
    assert errs[-1] < 0.2 * errs[0]


def test_ema_target_update_is_exact() -> None:
    net = _net(ema_decay=0.9, augment="noise", aug_strength=0.1)
    w0 = [layer.weight.detach().clone() for layer in net.forward_layers]
    net.learn(torch.randn(4, DIMS[0]), torch.rand(4, DIMS[-1]))
    w1 = [layer.weight.detach().clone() for layer in net.forward_layers]
    assert any(not torch.allclose(a, b) for a, b in zip(w0, w1))
    for wbar, a, b in zip(net.target_weights, w0, w1):
        assert torch.allclose(wbar, 0.9 * a + 0.1 * b, atol=1e-7)


def test_targets_come_from_the_other_view_through_ema_weights() -> None:
    net = _net(augment="mask", aug_strength=0.5)
    x = torch.rand(3, DIMS[0])
    xb = torch.rand(3, DIMS[0])
    t = net.target_encode(torch.cat([xb, x]))
    h1 = torch.relu(torch.cat([xb, x]) @ net.target_weights[0].T)
    assert torch.allclose(t[1], h1)
    assert torch.allclose(t[2], torch.relu(h1 @ net.target_weights[1].T))


def test_reg_fn_argument_is_rejected() -> None:
    with pytest.raises(ValueError):
        JEPAThreeQNetwork(DIMS, reg_fn=VICRegHook())
    with pytest.raises(ValueError):
        JEPAConfig(two_views=False, w_pred=1.0)
