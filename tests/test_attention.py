"""Tests for grouped-query attention and the KV cache.

The two tests that matter most:

  * `test_kv_cache_matches_full_recompute` -- incremental decoding with the cache
    must produce bit-comparable results to recomputing the whole prefix every
    step. If this passes, `start_pos` plumbing, the in-place cache writes and the
    mask are all consistent.
  * `test_gqa_with_equal_heads_is_mha` -- with `n_kv_heads == n_heads` the module
    must reduce to textbook multi-head attention, checked against an independent
    implementation.
"""

from __future__ import annotations

import math

import pytest
import torch

from llama.attention import Attention, build_causal_mask, repeat_kv
from llama.config import LlamaConfig
from llama.rope import RotaryEmbedding


def make_config(**kw) -> LlamaConfig:
    base = dict(
        vocab_size=32,
        dim=64,
        n_layers=1,
        n_heads=8,
        n_kv_heads=2,
        max_seq_len=32,
        norm_eps=1e-5,
        multiple_of=32,
    )
    base.update(kw)
    return LlamaConfig(**base)


# ---------------------------------------------------------------------------
# repeat_kv
# ---------------------------------------------------------------------------


def test_repeat_kv_matches_repeat_interleave():
    """Our expand+reshape must equal the obvious repeat_interleave."""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 3, 8)  # (B, S, Hk, Dh)
    for n_rep in (1, 2, 4):
        got = repeat_kv(x, n_rep)
        want = torch.repeat_interleave(x, n_rep, dim=2)
        assert got.shape == (2, 5, 3 * n_rep, 8)
        torch.testing.assert_close(got, want)


def test_repeat_kv_head_ordering_is_interleaved_not_tiled():
    """KV head h must map to query heads h*n_rep ... h*n_rep+n_rep-1.

    The tiled ordering (`repeat`/`tile`) has the same shape but pairs every query
    head with the wrong KV head. Pin the correct one.
    """
    x = torch.arange(3, dtype=torch.float32).view(1, 1, 3, 1)  # heads 0,1,2
    out = repeat_kv(x, 2).flatten()
    torch.testing.assert_close(out, torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0]))
    # ...and is NOT the tiled order [0, 1, 2, 0, 1, 2]
    assert not torch.allclose(out, torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))


def test_repeat_kv_identity_when_n_rep_is_one():
    x = torch.randn(2, 4, 6, 8)
    assert repeat_kv(x, 1) is x


# ---------------------------------------------------------------------------
# causal mask
# ---------------------------------------------------------------------------


def test_causal_mask_shape_and_pattern():
    mask = build_causal_mask(seq_len=4, start_pos=0)
    assert mask.shape == (1, 1, 4, 4)
    m = mask[0, 0]
    neg = torch.finfo(torch.float32).min
    for i in range(4):
        for j in range(4):
            if j <= i:
                assert m[i, j] == 0.0
            else:
                assert m[i, j] == neg


def test_causal_mask_with_start_pos():
    """With a cache, keys span [0, start_pos+T) and queries start at start_pos."""
    mask = build_causal_mask(seq_len=2, start_pos=3)
    assert mask.shape == (1, 1, 2, 5)
    m = mask[0, 0]
    # query 0 is at absolute position 3 -> may see keys 0..3, not 4
    assert (m[0, :4] == 0).all() and m[0, 4] < 0
    # query 1 is at absolute position 4 -> may see keys 0..4
    assert (m[1, :5] == 0).all()


def test_single_token_decode_mask_is_all_zero():
    mask = build_causal_mask(seq_len=1, start_pos=7)
    assert mask.shape == (1, 1, 1, 8)
    assert (mask == 0).all()


# ---------------------------------------------------------------------------
# shapes and MHA equivalence
# ---------------------------------------------------------------------------


def test_output_shape():
    torch.manual_seed(0)
    cfg = make_config()
    attn = Attention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    x = torch.randn(2, 6, cfg.dim)
    cos, sin = rope(6)
    out = attn(x, cos, sin, mask=build_causal_mask(6))
    assert out.shape == (2, 6, cfg.dim)


def test_projection_widths_shrink_with_gqa():
    """k/v projections are narrower than q under GQA -- the parameter saving."""
    cfg = make_config(n_heads=8, n_kv_heads=2)
    attn = Attention(cfg)
    assert attn.q_proj.weight.shape == (8 * cfg.head_dim, cfg.dim)
    assert attn.k_proj.weight.shape == (2 * cfg.head_dim, cfg.dim)
    assert attn.v_proj.weight.shape == (2 * cfg.head_dim, cfg.dim)
    assert attn.o_proj.weight.shape == (cfg.dim, 8 * cfg.head_dim)
    for p in attn.parameters():
        assert p.dim() == 2, "Llama uses no biases anywhere"


def reference_mha(
    attn: Attention, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Independent textbook MHA, written per-head with explicit Python loops."""
    from llama.rope import apply_rotary

    B, T, D = x.shape
    H, Dh = attn.n_heads, attn.head_dim
    q = apply_rotary(attn.q_proj(x).view(B, T, H, Dh), cos, sin)
    k = apply_rotary(attn.k_proj(x).view(B, T, H, Dh), cos, sin)
    v = attn.v_proj(x).view(B, T, H, Dh)

    outs = []
    for h in range(H):
        qh, kh, vh = q[:, :, h], k[:, :, h], v[:, :, h]  # (B, T, Dh)
        s = qh @ kh.transpose(1, 2) / math.sqrt(Dh)      # (B, T, T)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
        s = s.masked_fill(~causal, float("-inf"))
        outs.append(torch.softmax(s, dim=-1) @ vh)       # (B, T, Dh)
    merged = torch.stack(outs, dim=2).reshape(B, T, H * Dh)
    return attn.o_proj(merged)


def test_gqa_with_equal_heads_is_mha():
    """n_kv_heads == n_heads must reduce exactly to standard multi-head attention."""
    torch.manual_seed(0)
    cfg = make_config(n_heads=4, n_kv_heads=4, dim=32)
    attn = Attention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    x = torch.randn(2, 7, cfg.dim)
    cos, sin = rope(7)

    got = attn(x, cos, sin, mask=build_causal_mask(7))
    want = reference_mha(attn, x, cos, sin)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_mqa_single_kv_head_runs_and_shares():
    """n_kv_heads == 1 is multi-query attention: all heads read one K/V."""
    torch.manual_seed(0)
    cfg = make_config(n_heads=8, n_kv_heads=1, dim=64)
    attn = Attention(cfg)
    assert attn.n_rep == 8
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    x = torch.randn(1, 5, cfg.dim)
    cos, sin = rope(5)
    assert attn(x, cos, sin, mask=build_causal_mask(5)).shape == (1, 5, cfg.dim)


# ---------------------------------------------------------------------------
# causality
# ---------------------------------------------------------------------------


def test_causality_future_tokens_do_not_affect_past_outputs():
    """Changing token t must leave outputs 0..t-1 untouched."""
    torch.manual_seed(0)
    cfg = make_config()
    attn = Attention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    T = 8
    cos, sin = rope(T)
    mask = build_causal_mask(T)

    x = torch.randn(1, T, cfg.dim)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, T - 5, cfg.dim)  # perturb the future

    with torch.no_grad():
        out, out2 = attn(x, cos, sin, mask=mask), attn(x2, cos, sin, mask=mask)
    torch.testing.assert_close(out[:, :5], out2[:, :5], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(out[:, 5:], out2[:, 5:], atol=1e-4)


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_kv_heads", [1, 2, 8])
def test_kv_cache_matches_full_recompute(n_kv_heads):
    """Token-by-token decoding with the cache == recomputing the whole prefix.

    This is the correctness property that makes fast generation legitimate.
    """
    torch.manual_seed(0)
    cfg = make_config(n_heads=8, n_kv_heads=n_kv_heads, dim=64)
    attn = Attention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    B, T = 2, 9
    x = torch.randn(B, T, cfg.dim)

    # (a) one shot, no cache
    with torch.no_grad():
        cos, sin = rope(T)
        full = attn(x, cos, sin, mask=build_causal_mask(T), use_cache=False)

    # (b) prefill 4 tokens, then decode the remaining 5 one at a time
    attn.setup_cache(max_batch_size=B)
    steps = []
    with torch.no_grad():
        prefill = 4
        cos, sin = rope(prefill, start_pos=0)
        steps.append(
            attn(
                x[:, :prefill],
                cos,
                sin,
                mask=build_causal_mask(prefill, start_pos=0),
                start_pos=0,
                use_cache=True,
            )
        )
        for p in range(prefill, T):
            cos, sin = rope(1, start_pos=p)
            steps.append(
                attn(x[:, p : p + 1], cos, sin, mask=None, start_pos=p, use_cache=True)
            )
    cached = torch.cat(steps, dim=1)

    assert cached.shape == full.shape
    torch.testing.assert_close(cached, full, rtol=1e-5, atol=1e-5)


def test_cache_shapes_and_not_in_state_dict():
    cfg = make_config()
    attn = Attention(cfg)
    assert attn.cache_k is None
    attn.setup_cache(max_batch_size=3)
    assert attn.cache_k.shape == (3, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
    assert attn.cache_v.shape == attn.cache_k.shape
    assert "cache_k" not in attn.state_dict()
    assert "cache_v" not in attn.state_dict()


def test_cache_written_at_correct_slots():
    """Prefilling T tokens fills rows [0, T) and leaves the rest zeroed."""
    torch.manual_seed(0)
    cfg = make_config()
    attn = Attention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    attn.setup_cache(max_batch_size=1)
    T = 5
    cos, sin = rope(T)
    with torch.no_grad():
        attn(torch.randn(1, T, cfg.dim), cos, sin, mask=build_causal_mask(T), use_cache=True)
    assert attn.cache_k[0, :T].abs().sum() > 0
    assert attn.cache_k[0, T:].abs().sum() == 0


def test_use_cache_without_setup_raises():
    cfg = make_config()
    attn = Attention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    cos, sin = rope(2)
    with pytest.raises(RuntimeError, match="no cache is allocated"):
        attn(torch.randn(1, 2, cfg.dim), cos, sin, use_cache=True)


def test_cache_overflow_raises():
    cfg = make_config(max_seq_len=8)
    attn = Attention(cfg)
    attn.setup_cache(max_batch_size=1)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    cos, sin = rope(1, start_pos=7)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        attn(torch.randn(1, 1, cfg.dim), cos, sin, start_pos=8, use_cache=True)


def test_reset_and_free_cache():
    cfg = make_config()
    attn = Attention(cfg)
    attn.setup_cache(max_batch_size=1)
    attn.cache_k.fill_(1.0)
    attn.reset_cache()
    assert attn.cache_k.abs().sum() == 0
    attn.free_cache()
    assert attn.cache_k is None


# ---------------------------------------------------------------------------
# optional SDPA path (benchmarking only)
# ---------------------------------------------------------------------------


def test_sdpa_path_matches_manual():
    """The optional fused path must agree with the hand-written attention."""
    torch.manual_seed(0)
    cfg = make_config(n_heads=8, n_kv_heads=2, dim=64)
    attn = Attention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    x = torch.randn(2, 9, cfg.dim)
    cos, sin = rope(9)
    mask = build_causal_mask(9)

    with torch.no_grad():
        attn.use_sdpa = False
        manual = attn(x, cos, sin, mask=mask)
        attn.use_sdpa = True
        fused = attn(x, cos, sin, mask=mask)

    torch.testing.assert_close(manual, fused, rtol=1e-5, atol=1e-5)


def test_sdpa_defaults_to_off():
    """The manual implementation is the real one; SDPA must be opt-in."""
    assert Attention(make_config()).use_sdpa is False
