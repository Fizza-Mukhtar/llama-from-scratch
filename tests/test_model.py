"""Tests for the assembled Llama model.

Covers shapes, loss, weight tying, initialisation scaling, cache-vs-no-cache
equivalence at the whole-model level, and that the thing actually learns.
"""

from __future__ import annotations

import math

import pytest
import torch

from llama.config import LlamaConfig, llama2_7b, llama3_8b, tiny
from llama.model import Llama


def small_config(**kw) -> LlamaConfig:
    base = dict(
        vocab_size=64,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        multiple_of=16,
    )
    base.update(kw)
    return LlamaConfig(**base)


# ---------------------------------------------------------------------------
# shapes
# ---------------------------------------------------------------------------


def test_forward_shape():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (3, 7))
    logits = model(tokens)
    assert logits.shape == (3, 7, cfg.vocab_size)
    assert logits.dtype == torch.float32


def test_forward_with_targets_returns_loss():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(tokens, targets=targets)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_initial_loss_is_near_uniform_entropy():
    """A freshly initialised model should predict ~uniformly over the vocab,
    so the loss should start near ln(vocab_size)."""
    torch.manual_seed(0)
    cfg = small_config(vocab_size=128)
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (8, 16))
    targets = torch.randint(0, cfg.vocab_size, (8, 16))
    _, loss = model(tokens, targets=targets)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5


def test_ignore_index_masks_loss():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (1, 6))
    targets = torch.full((1, 6), -100)
    targets[0, -1] = 3
    _, loss = model(tokens, targets=targets)
    assert torch.isfinite(loss)


def test_sequence_too_long_raises():
    cfg = small_config(max_seq_len=8)
    model = Llama(cfg)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(torch.zeros(1, 9, dtype=torch.long))


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


def test_weight_tying_shares_the_same_tensor():
    cfg = small_config(tie_embeddings=True)
    model = Llama(cfg)
    assert model.lm_head.weight is model.embed_tokens.weight

    untied = Llama(small_config(tie_embeddings=False))
    assert untied.lm_head.weight is not untied.embed_tokens.weight


def test_tying_reduces_parameter_count():
    tied = Llama(small_config(tie_embeddings=True)).num_parameters()
    untied = Llama(small_config(tie_embeddings=False)).num_parameters()
    cfg = small_config()
    assert untied - tied == cfg.vocab_size * cfg.dim


def test_no_biases_anywhere():
    model = Llama(small_config())
    for name, p in model.named_parameters():
        assert not name.endswith(".bias"), f"unexpected bias: {name}"


def test_residual_projections_are_downscaled():
    """o_proj and down_proj must be initialised smaller than the other matrices.

    Their std should be init_std / sqrt(2 * n_layers).
    """
    torch.manual_seed(0)
    cfg = small_config(dim=256, n_layers=8, n_heads=8, n_kv_heads=8, multiple_of=64)
    model = Llama(cfg)
    expected_scale = (2 * cfg.n_layers) ** -0.5

    for block in model.layers:
        for proj, plain in (
            (block.self_attn.o_proj, block.self_attn.q_proj),
            (block.mlp.down_proj, block.mlp.up_proj),
        ):
            assert proj.weight.std().item() == pytest.approx(
                cfg.init_std * expected_scale, rel=0.15
            )
            assert plain.weight.std().item() == pytest.approx(cfg.init_std, rel=0.15)


def test_state_dict_has_no_caches_or_rope_tables():
    """Derived/transient tensors must not leak into checkpoints."""
    model = Llama(small_config())
    model.setup_caches(max_batch_size=2)
    keys = model.state_dict().keys()
    assert not any("cache" in k for k in keys)
    assert not any("cos_cached" in k or "sin_cached" in k for k in keys)


def test_state_dict_roundtrip():
    torch.manual_seed(0)
    cfg = small_config()
    a, b = Llama(cfg), Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 5))
    assert not torch.allclose(a(tokens), b(tokens))
    b.load_state_dict(a.state_dict())
    torch.testing.assert_close(a(tokens), b(tokens))


# ---------------------------------------------------------------------------
# causality and the KV cache at model level
# ---------------------------------------------------------------------------


def test_model_is_causal():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 10))
    other = tokens.clone()
    other[0, 6:] = (other[0, 6:] + 1) % cfg.vocab_size

    with torch.no_grad():
        torch.testing.assert_close(model(tokens)[:, :6], model(other)[:, :6])


@pytest.mark.parametrize("prefill", [1, 5])
def test_cached_forward_matches_uncached(prefill):
    """Prefill then decode one token at a time == one full uncached forward."""
    torch.manual_seed(0)
    cfg = small_config(n_layers=3)
    model = Llama(cfg).eval()
    B, T = 2, 11
    tokens = torch.randint(0, cfg.vocab_size, (B, T))

    with torch.no_grad():
        reference = model(tokens, use_cache=False)  # (B, T, vocab)

    model.setup_caches(max_batch_size=B)
    outs = []
    with torch.no_grad():
        outs.append(model(tokens[:, :prefill], start_pos=0, use_cache=True))
        for p in range(prefill, T):
            outs.append(model(tokens[:, p : p + 1], start_pos=p, use_cache=True))
    cached = torch.cat(outs, dim=1)

    assert cached.shape == reference.shape
    torch.testing.assert_close(cached, reference, rtol=1e-5, atol=1e-5)


def test_reset_caches_allows_a_second_clean_run():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg).eval()
    model.setup_caches(max_batch_size=1)
    tokens = torch.randint(0, cfg.vocab_size, (1, 5))

    with torch.no_grad():
        first = model(tokens, start_pos=0, use_cache=True)
        model.reset_caches()
        second = model(tokens, start_pos=0, use_cache=True)
    torch.testing.assert_close(first, second)


def test_free_caches():
    model = Llama(small_config())
    model.setup_caches(max_batch_size=1)
    assert model.has_caches
    model.free_caches()
    assert not model.has_caches


# ---------------------------------------------------------------------------
# it learns
# ---------------------------------------------------------------------------


def test_loss_decreases_on_a_tiny_batch():
    """Overfit a single fixed batch: the loss must fall substantially."""
    torch.manual_seed(0)
    cfg = small_config(vocab_size=32, dim=64, n_layers=2, multiple_of=16)
    model = Llama(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    tokens = torch.randint(0, cfg.vocab_size, (4, 12))
    targets = torch.randint(0, cfg.vocab_size, (4, 12))

    _, first = model(tokens, targets=targets)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, loss = model(tokens, targets=targets)
        loss.backward()
        opt.step()

    assert loss.item() < first.item() * 0.5, (
        f"loss did not fall enough: {first.item():.3f} -> {loss.item():.3f}"
    )


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    cfg = small_config()
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 6))
    _, loss = model(tokens, targets=tokens)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
        assert p.grad.abs().sum() > 0, f"zero grad for {name}"


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------


def test_tiny_preset_builds_and_runs():
    torch.manual_seed(0)
    cfg = tiny()
    model = Llama(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    assert model(tokens).shape == (1, 16, cfg.vocab_size)


def test_real_presets_have_expected_parameter_counts():
    """Check the configs against published sizes without allocating the weights."""
    for cfg, expected_b in ((llama2_7b(), 6.74), (llama3_8b(), 8.03)):
        emb = cfg.vocab_size * cfg.dim
        attn = cfg.dim * (cfg.q_dim + 2 * cfg.kv_dim + cfg.q_dim)
        mlp = 3 * cfg.dim * cfg.hidden_dim
        norms = 2 * cfg.dim
        total = emb + cfg.n_layers * (attn + mlp + norms) + cfg.dim
        if not cfg.tie_embeddings:
            total += emb
        assert abs(total / 1e9 - expected_b) < 0.05, f"{total / 1e9:.2f}B"


def test_set_attention_impl_switches_all_layers_and_matches():
    torch.manual_seed(0)
    cfg = small_config(n_layers=3)
    model = Llama(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 9))

    with torch.no_grad():
        manual = model(tokens)
        model.set_attention_impl("sdpa")
        assert all(b.self_attn.use_sdpa for b in model.layers)
        fused = model(tokens)
        model.set_attention_impl("manual")
        assert not any(b.self_attn.use_sdpa for b in model.layers)

    torch.testing.assert_close(manual, fused, rtol=1e-5, atol=1e-5)


def test_set_attention_impl_rejects_unknown():
    model = Llama(small_config())
    with pytest.raises(ValueError, match="manual"):
        model.set_attention_impl("flash")
