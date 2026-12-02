"""Unit tests for MLP architecture, activation registry, and reproducibility."""

import pytest
import torch
import torch.nn as nn

from src.config import set_seed
from src.models import ACTIVATIONS, build_mlp_model, count_parameters


@pytest.mark.parametrize("activation", list(ACTIVATIONS.keys()))
def test_build_mlp_forward_shape_and_params(activation: str) -> None:
    # Verify each activation builds cleanly and outputs 10 scores per image.
    model = build_mlp_model(depth=3, width=64, activation=activation, dropout=0.2, use_bn=True)
    x = torch.rand(4, 28, 28)
    logits = model(x)
    assert logits.shape == (4, 10)
    assert count_parameters(model) > 0


def test_build_mlp_without_bn_and_dropout() -> None:
    # Check that disabling BatchNorm and Dropout leaves those layers out.
    model = build_mlp_model(depth=2, width=32, activation="relu", dropout=0.0, use_bn=False)
    has_bn = any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    has_dropout = any(isinstance(m, nn.Dropout) for m in model.modules())
    assert not has_bn
    assert not has_dropout


def test_build_mlp_invalid_args_raise() -> None:
    # Ensure bad activation names, depth <= 0, or dropout >= 1 raise ValueError.
    with pytest.raises(ValueError, match="Unsupported activation"):
        build_mlp_model(activation="unknown")
    with pytest.raises(ValueError, match="depth"):
        build_mlp_model(depth=0)
    with pytest.raises(ValueError, match="dropout"):
        build_mlp_model(dropout=1.0)


def test_set_seed_makes_weights_repeatable() -> None:
    # Verify set_seed(42) produces identical starting weights every time.
    set_seed(42)
    m1 = build_mlp_model(depth=2, width=32, activation="tanh")
    set_seed(42)
    m2 = build_mlp_model(depth=2, width=32, activation="tanh")

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)
