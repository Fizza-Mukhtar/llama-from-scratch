"""Tests for rotary position embeddings.

The headline test is `test_dot_product_depends_only_on_relative_offset`: it is
the defining property of RoPE, and if it holds, the frequency table, the pairing
convention and the rotation formula are all mutually consistent.
"""

from __future__ import annotations

import math

import pytest
import torch

from llama.rope import (
    RotaryEmbedding,
    apply_rotary,
    precompute_rope_tables,
    rotate_half,
)


def test_table_shapes_and_dtype():
    cos, sin = precompute_rope_tables(head_dim=8, max_seq_len=16, theta=10_000.0)
    assert cos.shape == (16, 8)
    assert sin.shape == (16, 8)
    assert cos.dtype == torch.float32


def test_position_zero_is_identity():
    """Position 0 means angle 0, so cos=1, sin=0 and the rotation is a no-op."""
    cos, sin = precompute_rope_tables(head_dim=8, max_seq_len=4, theta=10_000.0)
    torch.testing.assert_close(cos[0], torch.ones(8))
    torch.testing.assert_close(sin[0], torch.zeros(8))

    x = torch.randn(2, 1, 3, 8)
    torch.testing.assert_close(apply_rotary(x, cos[:1], sin[:1]), x)


def test_frequencies_match_formula():
    """inv_freq[i] = theta ** (-2i / Dh); check against a hand-computed value."""
    head_dim, theta = 8, 10_000.0
    cos, sin = precompute_rope_tables(head_dim, max_seq_len=4, theta=theta)
    for i in range(head_dim // 2):
        inv_freq = theta ** (-(2 * i) / head_dim)
        for p in range(4):
            angle = p * inv_freq
            # channel i and channel i + Dh/2 share the frequency
            assert math.isclose(cos[p, i].item(), math.cos(angle), abs_tol=1e-6)
            assert math.isclose(sin[p, i].item(), math.sin(angle), abs_tol=1e-6)
            assert math.isclose(
                cos[p, i + head_dim // 2].item(), math.cos(angle), abs_tol=1e-6
            )


def test_rotate_half():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    torch.testing.assert_close(rotate_half(x), torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rotation_preserves_norm():
    """A rotation is orthogonal, so it cannot change vector length."""
    torch.manual_seed(0)
    head_dim = 16
    cos, sin = precompute_rope_tables(head_dim, max_seq_len=32, theta=10_000.0)
    x = torch.randn(2, 32, 4, head_dim)
    y = apply_rotary(x, cos, sin)
    torch.testing.assert_close(x.norm(dim=-1), y.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_dot_product_depends_only_on_relative_offset():
    """THE RoPE property.

    Rotating q at position m and k at position n makes <q_m, k_n> a function of
    (n - m) alone. So shifting both by the same amount must leave the score
    unchanged: <q_m, k_n> == <q_{m+s}, k_{n+s}>.
    """
    torch.manual_seed(0)
    head_dim, max_seq_len = 32, 128
    cos, sin = precompute_rope_tables(head_dim, max_seq_len, theta=10_000.0)

    q = torch.randn(1, 1, 1, head_dim)  # (B, T=1, H=1, Dh)
    k = torch.randn(1, 1, 1, head_dim)

    def score(m: int, n: int) -> float:
        qm = apply_rotary(q, cos[m : m + 1], sin[m : m + 1])
        kn = apply_rotary(k, cos[n : n + 1], sin[n : n + 1])
        return (qm * kn).sum().item()

    base_m, base_n = 3, 11
    reference = score(base_m, base_n)
    for shift in (0, 1, 5, 20, 100):
        torch.testing.assert_close(
            torch.tensor(score(base_m + shift, base_n + shift)),
            torch.tensor(reference),
            rtol=1e-4,
            atol=1e-4,
        )


def test_different_offsets_give_different_scores():
    """Sanity check the previous test is not passing vacuously."""
    torch.manual_seed(0)
    head_dim = 32
    cos, sin = precompute_rope_tables(head_dim, 128, theta=10_000.0)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def score(m, n):
        qm = apply_rotary(q, cos[m : m + 1], sin[m : m + 1])
        kn = apply_rotary(k, cos[n : n + 1], sin[n : n + 1])
        return (qm * kn).sum().item()

    assert abs(score(0, 1) - score(0, 7)) > 1e-3


def test_start_pos_slice_matches_full_sequence():
    """Rotating tokens [4:7] with start_pos=4 == rotating [0:7] and slicing.

    This is the invariant that makes KV-cache decoding correct.
    """
    torch.manual_seed(0)
    head_dim, seq_len = 16, 7
    rope = RotaryEmbedding(head_dim, max_seq_len=64, theta=10_000.0)
    x = torch.randn(2, seq_len, 3, head_dim)

    cos_full, sin_full = rope(seq_len, start_pos=0)
    full = apply_rotary(x, cos_full, sin_full)  # (2, 7, 3, 16)

    start = 4
    cos_part, sin_part = rope(seq_len - start, start_pos=start)
    part = apply_rotary(x[:, start:], cos_part, sin_part)

    torch.testing.assert_close(full[:, start:], part)


def test_start_pos_one_token_at_a_time():
    """Feeding tokens one by one with increasing start_pos == one batched call."""
    torch.manual_seed(0)
    head_dim, seq_len = 16, 6
    rope = RotaryEmbedding(head_dim, max_seq_len=32)
    x = torch.randn(1, seq_len, 2, head_dim)

    cos, sin = rope(seq_len, start_pos=0)
    batched = apply_rotary(x, cos, sin)

    steps = []
    for p in range(seq_len):
        c, s = rope(1, start_pos=p)
        steps.append(apply_rotary(x[:, p : p + 1], c, s))
    incremental = torch.cat(steps, dim=1)

    torch.testing.assert_close(batched, incremental)


def test_rope_beyond_table_raises():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        rope(seq_len=4, start_pos=14)


def test_larger_theta_gives_slower_rotation():
    """Llama 3 raises theta to 500k so wavelengths stretch for long context."""
    head_dim, pos = 32, 64
    cos_10k, _ = precompute_rope_tables(head_dim, 128, theta=10_000.0)
    cos_500k, _ = precompute_rope_tables(head_dim, 128, theta=500_000.0)
    # Higher theta -> smaller angle at the same position -> cos closer to 1.
    assert (cos_500k[pos] >= cos_10k[pos] - 1e-6).float().mean() > 0.5
    assert cos_500k[pos, head_dim // 2 - 1] > cos_10k[pos, head_dim // 2 - 1] - 1e-6


def test_buffers_are_not_in_state_dict():
    """Derived tables must not pollute checkpoints or HF weight loading."""
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    assert rope.state_dict() == {}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_apply_rotary_preserves_input_dtype(dtype):
    cos, sin = precompute_rope_tables(8, 16)
    x = torch.randn(1, 4, 2, 8, dtype=dtype)
    assert apply_rotary(x, cos[:4], sin[:4]).dtype == dtype
