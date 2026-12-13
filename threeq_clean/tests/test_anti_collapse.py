"""Unit tests for single-phase VICReg / JEPA Hook (Scheme A) and Lateral Entropy Drive (Scheme B)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.anti_collapse import (
    SinglePhaseLateralEntropyDrive,
    VICRegHook,
    vicreg_analytical_descent_signal,
    vicreg_covariance_loss,
    vicreg_variance_loss,
)
from threeq_clean.model import ThreeQNetwork


@pytest.mark.parametrize("mode", ["var_only", "cov_only", "var+cov"])
def test_vicreg_analytical_matches_autograd_exactly(mode: str) -> None:
    """Verify closed-form analytical descent signal matches -autograd.grad bit-for-bit."""
    torch.manual_seed(0)
    # Create low-variance correlated hidden activations so both var and cov terms are active
    base = torch.randn(16, 4) * 0.05
    z = torch.cat([base, base + 0.01 * torch.randn(16, 4)], dim=1)  # [16, 8]
    xs = [torch.randn(16, 2), z, torch.randn(16, 2)]
    us = [t.clone() for t in xs]

    hook_auto = VICRegHook(
        lam_var=1.5, lam_cov=0.8, target_std=0.5, mode=mode,
        scale_by_bd=False, use_autograd=True, max_signal_norm=None,
    )
    hook_ana = VICRegHook(
        lam_var=1.5, lam_cov=0.8, target_std=0.5, mode=mode,
        scale_by_bd=False, use_autograd=False, max_signal_norm=None,
    )

    sig_auto = hook_auto(xs, us)[1]
    sig_ana = hook_ana(xs, us)[1]
    assert torch.allclose(sig_auto, sig_ana, atol=1e-6, rtol=1e-5)


def test_vicreg_sign_decreases_var_and_cov_losses_and_increases_variance() -> None:
    """Critical sign test: stepping along reg_fn signal MUST decrease L_var, L_cov and raise Var(Z)."""
    torch.manual_seed(42)
    # Correlated, low-std activations (std ~ 0.05 < target_std=0.5)
    base = torch.randn(32, 3) * 0.05
    z0 = torch.cat([base, base * 0.9 + 0.005 * torch.randn(32, 3)], dim=1)

    # 1. Variance-only step strictly reduces L_var and strictly increases Var(Z)
    l_var_before = vicreg_variance_loss(z0, target_std=0.5).item()
    var_before = z0.var(dim=0, unbiased=False).mean().item()
    sig_var = vicreg_analytical_descent_signal(z0, lam_var=1.0, lam_cov=0.0, target_std=0.5)
    z_after_var = z0 + 0.5 * sig_var
    l_var_after = vicreg_variance_loss(z_after_var, target_std=0.5).item()
    var_after = z_after_var.var(dim=0, unbiased=False).mean().item()

    assert l_var_after < l_var_before
    assert var_after > var_before

    # 2. Covariance-only step strictly reduces L_cov
    z_corr = torch.cat([torch.randn(32, 4), torch.zeros(32, 4)], dim=1)
    z_corr[:, 4:] = z_corr[:, :4] + 0.05 * torch.randn(32, 4)
    l_cov_before = vicreg_covariance_loss(z_corr).item()
    sig_cov = vicreg_analytical_descent_signal(z_corr, lam_var=0.0, lam_cov=1.0, target_std=0.5)
    z_after_cov = z_corr + 0.05 * sig_cov
    l_cov_after = vicreg_covariance_loss(z_after_cov).item()

    assert l_cov_after < l_cov_before

    # 3. End-to-end 3Q forward weight update (W_f += reg_lr * (sig^T @ x) / B) increases output variance
    x_in = torch.randn(32, 4)
    w = torch.randn(8, 4) * 0.02
    z_lin_before = x_in @ w.T
    var_lin_before = z_lin_before.var(dim=0, unbiased=False).mean().item()
    l_var_lin_before = vicreg_variance_loss(z_lin_before, target_std=0.5).item()

    hook = VICRegHook(lam_var=1.0, lam_cov=0.0, target_std=0.5, mode="var_only", scale_by_bd=True)
    sig = hook([x_in, z_lin_before, torch.zeros(32, 2)], [x_in, z_lin_before, torch.zeros(32, 2)])[1]
    w_updated = w + 0.02 * (sig.T @ x_in) / float(x_in.shape[0])
    z_lin_after = x_in @ w_updated.T

    assert z_lin_after.var(dim=0, unbiased=False).mean().item() > var_lin_before
    assert vicreg_variance_loss(z_lin_after, target_std=0.5).item() < l_var_lin_before


def test_vicreg_ablation_modes_and_single_sample_safety() -> None:
    """Verify mode switches ('none', 'var_only', 'cov_only', 'var+cov') and B=1 safety."""
    xs = [torch.randn(1, 3), torch.randn(1, 5), torch.randn(1, 2)]
    us = [t.clone() for t in xs]

    hook_b1 = VICRegHook(mode="var+cov")
    out_b1 = hook_b1(xs, us)
    assert torch.allclose(out_b1[1], torch.zeros(1, 5))

    hook_none = VICRegHook(mode="none")
    assert hook_none([torch.randn(8, 3), torch.randn(8, 5), torch.randn(8, 2)], us) == {}

    # Multi-hidden-layer network should receive signals for BOTH hidden layers 1 and 2
    xs_deep = [torch.randn(12, 2), torch.randn(12, 8) * 0.02, torch.randn(12, 4) * 0.02, torch.randn(12, 2)]
    hook_deep = VICRegHook(lam_var=1.0, lam_cov=0.5, target_std=0.5, mode="var+cov")
    out_deep = hook_deep(xs_deep, xs_deep)
    assert set(out_deep.keys()) == {1, 2}
    assert out_deep[1].shape == (12, 8)
    assert out_deep[2].shape == (12, 4)


def test_single_phase_lateral_entropy_drive_stats_and_integration() -> None:
    """Verify Scheme B updates online EMA stats in single phase and expands variance / inhibits correlation."""
    torch.manual_seed(7)
    dims = [4, 8, 2]
    lateral = SinglePhaseLateralEntropyDrive(
        dims=dims, strength=0.05, ema_decay=0.9, epsilon=0.1, var_weight=1.0, cov_weight=1.0
    )

    # Initially uninitialized stats -> zero mu, zero cov
    assert not lateral.initialized[1]
    assert torch.allclose(lateral.mu[1], torch.zeros(8))

    # Integrate into ThreeQNetwork and run single-phase learn()
    m_base = ThreeQNetwork(dims=dims, lr_ff=0.01, lr_fb=0.005, num_inference_steps=10, seed=3)
    m_lat = ThreeQNetwork(
        dims=dims, lr_ff=0.01, lr_fb=0.005, num_inference_steps=10, dynamics_fn=lateral, seed=3
    )

    x = torch.randn(16, 4)
    y = torch.eye(2)[torch.randint(0, 2, (16,))]
    e1 = m_lat.learn(x, y)
    m_base.learn(x, y)

    assert lateral.initialized[1]
    assert torch.isfinite(torch.tensor(e1))
    assert lateral.mu[1].abs().sum().item() > 0.0
    assert torch.diagonal(lateral.cov[1]).min().item() >= -1e-7

    # Second step uses learned lateral stats so hidden state differs from baseline
    m_lat.learn(x, y)
    m_base.learn(x, y)
    diff = (m_lat.forward_layers[0].weight - m_base.forward_layers[0].weight).abs().max().item()
    assert diff > 1e-6

    # Check variance expansion direction: for zero off-diagonal C, drive has same sign as (x - mu)
    lat_pure_var = SinglePhaseLateralEntropyDrive(
        dims=[2, 4, 2], strength=0.1, epsilon=0.1, var_weight=1.0, cov_weight=0.0, clip_drive=None
    )
    lat_pure_var.mu[1] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    lat_pure_var.cov[1] = torch.diag(torch.tensor([0.1, 0.1, 0.1, 0.1]))
    x_probe = torch.tensor([[0.8, 0.2, 0.5, 1.0]])
    drive = lat_pure_var(1, x_probe, clamp_output=True)
    # (x - mu) = [+0.3, -0.3, 0.0, +0.5]; drive should match exact signs!
    assert drive[0, 0].item() > 0.0
    assert drive[0, 1].item() < 0.0
    assert drive[0, 2].item() == pytest.approx(0.0, abs=1e-7)
    assert drive[0, 3].item() > 0.0
