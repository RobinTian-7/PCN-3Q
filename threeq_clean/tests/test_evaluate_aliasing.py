"""Regression test: evaluate_dataset diagnostics must not depend on the eval batch size.

On CPU, ``tensor.cpu()`` returns the same storage, and the next same-sized batch's
``reset_state()`` zeroes the state buffers in place. If evaluate_dataset stores
``model.xs[l]`` without a copy, every earlier chunk is overwritten with zeros and the
hidden-state diagnostics (zero ratio, variance, ...) report a collapse that is not there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.model import ThreeQNetwork
from threeq_clean.train import evaluate_dataset

N_SAMPLES = 50
LAYER_FIELDS = (
    "zero_activation_ratio",
    "dead_neuron_ratio",
    "activation_variance",
    "activation_std",
    "mean_abs_activation",
    "mean_activation",
    "max_abs_activation",
)
SUMMARY_FIELDS = (
    "zero_activation_ratio",
    "dead_neuron_ratio",
    "activation_variance",
    "mean_abs_activation",
)


def _make_model_and_data() -> tuple[ThreeQNetwork, torch.Tensor, torch.Tensor]:
    model = ThreeQNetwork(
        dims=[4, 32, 16, 2],
        activation="relu",
        x_lr=0.5,
        num_inference_steps=10,
        device="cpu",
        seed=0,
    ).double()
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(N_SAMPLES, 4, generator=gen, dtype=torch.float64)
    labels = torch.randint(0, 2, (N_SAMPLES,), generator=gen)
    y = torch.nn.functional.one_hot(labels, num_classes=2).to(torch.float64)
    return model, x, y


def test_reference_has_mixed_activity() -> None:
    """The reference run must have both zero and nonzero hidden units, or the test proves nothing."""
    model, x, y = _make_model_and_data()
    ref = evaluate_dataset(model, x, y, batch_size=N_SAMPLES)
    for layer in ref["diagnostics"].hidden_layers:
        assert 0.05 < layer.zero_activation_ratio < 0.95, layer
        assert layer.activation_variance > 1e-6, layer


@pytest.mark.parametrize("batch_size", [8, 10, 25])
def test_diagnostics_independent_of_eval_batch_size(batch_size: int) -> None:
    """Mini-batch evaluation must match a single full batch, where no aliasing can happen.

    8 leaves a short last batch (50 = 6*8 + 2); 10 and 25 divide 50 exactly.
    """
    model, x, y = _make_model_and_data()
    ref = evaluate_dataset(model, x, y, batch_size=N_SAMPLES)
    got = evaluate_dataset(model, x, y, batch_size=batch_size)

    assert torch.allclose(got["predictions"], ref["predictions"], rtol=1e-9, atol=1e-12)
    assert got["accuracy"] == ref["accuracy"]

    for field in SUMMARY_FIELDS:
        assert got[field] == pytest.approx(ref[field], rel=1e-9, abs=1e-12), field

    ref_layers = ref["diagnostics"].hidden_layers
    got_layers = got["diagnostics"].hidden_layers
    assert len(got_layers) == len(ref_layers) == 2
    for ref_layer, got_layer in zip(ref_layers, got_layers):
        assert got_layer.batch_size == N_SAMPLES
        for field in LAYER_FIELDS:
            assert getattr(got_layer, field) == pytest.approx(
                getattr(ref_layer, field), rel=1e-9, abs=1e-12
            ), (ref_layer.layer_index, field)
