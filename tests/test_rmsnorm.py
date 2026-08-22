"""Tests for RMSNorm.

The reference implementation here is deliberately written the "slow, obvious"
way -- explicit sum, explicit division -- so that it is independently checkable
by eye rather than being a copy of the thing under test.
"""

from __future__ import annotations

import math

import pytest
import torch

from llama.rmsnorm import RMSNorm


def naive_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Reference RMSNorm, written straight from the formula in float64.

    y_i = x_i / sqrt( (1/D) * sum_j x_j^2 + eps ) * g_i
    """
    x64 = x.double()
    d = x64.shape[-1]
    out = torch.empty_like(x64)
    flat = x64.reshape(-1, d)
    out_flat = out.reshape(-1, d)
    for row in range(flat.shape[0]):
        ms = sum(float(v) ** 2 for v in flat[row]) / d
        denom = math.sqrt(ms + eps)
        for col in range(d):
            out_flat[row, col] = flat[row, col] / denom
    return (out * weight.double()).to(x.dtype)


def test_matches_naive_reference():
    torch.manual_seed(0)
    dim, eps = 16, 1e-5
    norm = RMSNorm(dim, eps=eps)
    # Non-trivial gain, otherwise a bug in the weight multiply would hide.
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim))

    x = torch.randn(3, 5, dim)
    got = norm(x)
    want = naive_rmsnorm(x, norm.weight, eps)

    assert got.shape == x.shape
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_default_gain_is_identity_scaling():
    """With weight=1, the output rows must have RMS ~= 1."""
    torch.manual_seed(0)
    dim = 64
    norm = RMSNorm(dim, eps=1e-8)
    x = torch.randn(2, 7, dim) * 12.5  # deliberately far from unit scale
    y = norm(x)
    rms = y.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=1e-4, atol=1e-4)


def test_scale_invariance():
    """RMSNorm is invariant to scaling the input: norm(c*x) == norm(x) for c > 0.

    This is the whole point of the layer -- it removes the magnitude of the
    residual stream and keeps only its direction.
    """
    torch.manual_seed(0)
    dim = 32
    norm = RMSNorm(dim, eps=0.0)  # eps breaks exact invariance, so zero it here
    x = torch.randn(4, 3, dim)
    torch.testing.assert_close(norm(x), norm(x * 7.0), rtol=1e-5, atol=1e-5)


def test_no_mean_subtraction():
    """Unlike LayerNorm, RMSNorm does not re-center: a constant shift changes it."""
    torch.manual_seed(0)
    dim = 32
    norm = RMSNorm(dim)
    x = torch.randn(2, 2, dim)
    assert not torch.allclose(norm(x), norm(x + 3.0), atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_uses_float32_statistic(dtype):
    """Squaring large half-precision activations must not overflow.

    In float16 the max finite value is 65504, so x=300 gives x^2=90000 = inf.
    A naive same-dtype implementation returns NaN/0 here; ours must not, because
    the sum of squares is taken in float32.
    """
    dim = 64
    norm = RMSNorm(dim).to(dtype)
    x = torch.full((1, 1, dim), 300.0, dtype=dtype)
    y = norm(x)
    assert torch.isfinite(y).all()
    # All channels equal -> normalised value is exactly 1 (weight is ones).
    torch.testing.assert_close(y, torch.ones_like(y), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_output_dtype_matches_input(dtype):
    dim = 8
    norm = RMSNorm(dim).to(dtype)
    x = torch.randn(2, 3, dim, dtype=dtype)
    assert norm(x).dtype == dtype


def test_gradients_flow_to_weight():
    torch.manual_seed(0)
    dim = 8
    norm = RMSNorm(dim)
    x = torch.randn(2, 3, dim, requires_grad=True)
    norm(x).square().sum().backward()
    assert norm.weight.grad is not None
    assert torch.isfinite(norm.weight.grad).all()
    assert torch.isfinite(x.grad).all()
