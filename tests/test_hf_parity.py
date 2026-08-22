"""Parity against Hugging Face's `LlamaForCausalLM`.

These tests build a *randomly initialised* tiny HF Llama in memory, copy its
weights into our model, and compare logits. No download, no gated weights, and
it runs in a couple of seconds -- but it exercises exactly the code path a real
checkpoint would take (name mapping, GQA widths, tying, rope_theta).

To additionally check a real published checkpoint, set an environment variable:

    LLAMA_HF_PARITY_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0 pytest tests/test_hf_parity.py

That test is skipped by default so the suite stays offline and under a minute.

The permutation tests at the bottom prove -- numerically, not by assertion --
that interleaved RoPE and rotate-half RoPE are related by exactly the row
permutation in `convert_hf.permute_meta_to_hf`.
"""

from __future__ import annotations

import os

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="needs the [hf] extra")

from transformers import LlamaConfig as HFConfig  # noqa: E402
from transformers import LlamaForCausalLM  # noqa: E402

from llama.convert_hf import (  # noqa: E402
    config_from_hf,
    load_hf_weights,
    permute_hf_to_meta,
    permute_meta_to_hf,
    remap_hf_state_dict,
)
from llama.model import Llama  # noqa: E402
from llama.rope import precompute_rope_tables  # noqa: E402


def make_hf_config(**kw) -> HFConfig:
    base = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=176,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_theta=10_000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_bias=False,
        hidden_act="silu",
    )
    base.update(kw)
    return HFConfig(**base)


# ---------------------------------------------------------------------------
# config translation
# ---------------------------------------------------------------------------


def test_config_from_hf_maps_every_field():
    hf = make_hf_config(rope_theta=500_000.0, num_key_value_heads=4)
    cfg = config_from_hf(hf)
    assert cfg.vocab_size == hf.vocab_size
    assert cfg.dim == hf.hidden_size
    assert cfg.n_layers == hf.num_hidden_layers
    assert cfg.n_heads == hf.num_attention_heads
    assert cfg.n_kv_heads == hf.num_key_value_heads
    assert cfg.head_dim == hf.hidden_size // hf.num_attention_heads
    assert cfg.hidden_dim == hf.intermediate_size
    assert cfg.max_seq_len == hf.max_position_embeddings
    assert cfg.rope_theta == 500_000.0
    assert cfg.norm_eps == hf.rms_norm_eps


def test_rope_scaling_is_rejected_not_ignored():
    hf = make_hf_config()
    hf.rope_scaling = {"rope_type": "llama3", "factor": 8.0}
    with pytest.raises(NotImplementedError, match="rope_scaling"):
        config_from_hf(hf)


# ---------------------------------------------------------------------------
# name mapping
# ---------------------------------------------------------------------------


def test_remap_produces_exactly_our_keys():
    hf_model = LlamaForCausalLM(make_hf_config())
    cfg = config_from_hf(hf_model.config)
    ours = Llama(cfg)

    remapped = remap_hf_state_dict(hf_model.state_dict(), cfg)
    assert set(remapped) == set(ours.state_dict()), (
        f"missing={set(ours.state_dict()) - set(remapped)} "
        f"unexpected={set(remapped) - set(ours.state_dict())}"
    )


def test_remap_is_a_pure_prefix_rename():
    """No transposes or reshapes: every tensor must be untouched by the mapping."""
    hf_model = LlamaForCausalLM(make_hf_config())
    sd = hf_model.state_dict()
    cfg = config_from_hf(hf_model.config)
    remapped = remap_hf_state_dict(sd, cfg)
    for key, tensor in sd.items():
        new_key = key[len("model."):] if key.startswith("model.") else key
        assert remapped[new_key] is tensor or torch.equal(remapped[new_key], tensor)


# ---------------------------------------------------------------------------
# logits parity
# ---------------------------------------------------------------------------


PARITY_CASES = {
    "gqa": dict(num_attention_heads=8, num_key_value_heads=2),
    "mha": dict(num_attention_heads=8, num_key_value_heads=8),
    "mqa": dict(num_attention_heads=8, num_key_value_heads=1),
    "tied_embeddings": dict(tie_word_embeddings=True),
    "llama3_rope_theta": dict(rope_theta=500_000.0),
    "single_layer": dict(num_hidden_layers=1),
    "odd_intermediate": dict(intermediate_size=173),
}


@pytest.mark.parametrize("name", sorted(PARITY_CASES))
def test_logits_match_hf(name):
    torch.manual_seed(0)
    hf_model = LlamaForCausalLM(make_hf_config(**PARITY_CASES[name])).eval()
    cfg = config_from_hf(hf_model.config)
    ours = Llama(cfg).eval()
    load_hf_weights(ours, hf_model.state_dict())

    tokens = torch.randint(0, cfg.vocab_size, (2, 13))
    with torch.no_grad():
        want = hf_model(tokens).logits
        got = ours(tokens)

    assert got.shape == want.shape
    max_diff = (got - want).abs().max().item()
    assert max_diff < 1e-4, f"{name}: max logit diff {max_diff:.2e}"


def test_generation_matches_hf_greedy():
    """Greedy decoding through our KV cache must follow HF token for token."""
    torch.manual_seed(0)
    hf_model = LlamaForCausalLM(make_hf_config()).eval()
    cfg = config_from_hf(hf_model.config)
    ours = Llama(cfg).eval()
    load_hf_weights(ours, hf_model.state_dict())

    from llama.generate import generate

    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    got = generate(ours, prompt, max_new_tokens=12, temperature=0.0)
    with torch.no_grad():
        want = hf_model.generate(
            prompt, max_new_tokens=12, do_sample=False, use_cache=True
        )
    torch.testing.assert_close(got, want)


def test_loading_a_wrong_shape_raises_clearly():
    hf_model = LlamaForCausalLM(make_hf_config())
    cfg = config_from_hf(hf_model.config)
    cfg.dim = cfg.dim  # unchanged; build a mismatched model instead
    wrong = Llama(config_from_hf(make_hf_config(hidden_size=32, intermediate_size=88)))
    with pytest.raises((ValueError, RuntimeError)):
        load_hf_weights(wrong, hf_model.state_dict())


def test_missing_key_is_not_silently_ignored():
    hf_model = LlamaForCausalLM(make_hf_config())
    cfg = config_from_hf(hf_model.config)
    ours = Llama(cfg)
    sd = hf_model.state_dict()
    del sd["model.layers.0.self_attn.q_proj.weight"]
    with pytest.raises(RuntimeError, match="missing"):
        load_hf_weights(ours, sd)


def test_tied_checkpoint_reconstructs_lm_head():
    torch.manual_seed(0)
    hf_model = LlamaForCausalLM(make_hf_config(tie_word_embeddings=True)).eval()
    cfg = config_from_hf(hf_model.config)
    assert cfg.tie_embeddings
    ours = Llama(cfg).eval()
    load_hf_weights(ours, hf_model.state_dict())
    assert ours.lm_head.weight is ours.embed_tokens.weight


# ---------------------------------------------------------------------------
# the q/k permutation, proved numerically
# ---------------------------------------------------------------------------


def apply_rotary_interleaved(x: torch.Tensor, theta: float, start_pos: int = 0):
    """Meta-style RoPE: rotate adjacent channel pairs (0,1), (2,3), ...

    Written here (not in the library) purely to demonstrate the equivalence.
    Shapes: x is (B, T, H, Dh) -> (B, T, H, Dh).
    """
    B, T, H, Dh = x.shape
    inv_freq = 1.0 / (theta ** (torch.arange(0, Dh, 2).float() / Dh))  # (Dh/2,)
    pos = torch.arange(start_pos, start_pos + T).float()               # (T,)
    angles = torch.outer(pos, inv_freq)                                # (T, Dh/2)
    cos = angles.cos()[None, :, None, :]                               # (1,T,1,Dh/2)
    sin = angles.sin()[None, :, None, :]
    x_pairs = x.float().reshape(B, T, H, Dh // 2, 2)
    x_even, x_odd = x_pairs[..., 0], x_pairs[..., 1]                   # (B,T,H,Dh/2)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).reshape(B, T, H, Dh)


def apply_rotary_half(x: torch.Tensor, theta: float, start_pos: int = 0):
    """Our convention, for side-by-side comparison."""
    from llama.rope import apply_rotary

    T = x.shape[1]
    cos, sin = precompute_rope_tables(x.shape[-1], start_pos + T, theta)
    return apply_rotary(x, cos[start_pos:], sin[start_pos:])


def test_permutation_round_trips():
    torch.manual_seed(0)
    n_heads, head_dim, in_dim = 4, 8, 16
    w = torch.randn(n_heads * head_dim, in_dim)
    there = permute_meta_to_hf(w, n_heads, head_dim)
    back = permute_hf_to_meta(there, n_heads, head_dim)
    torch.testing.assert_close(back, w)
    assert not torch.allclose(there, w), "the permutation should actually move rows"


def test_permutation_moves_rows_as_documented():
    """Row 2i+j must land at row j*(head_dim/2)+i within each head."""
    n_heads, head_dim = 2, 6
    w = torch.arange(n_heads * head_dim, dtype=torch.float32).unsqueeze(1)  # (12, 1)
    out = permute_meta_to_hf(w, n_heads, head_dim).squeeze(1)
    # head 0 rows 0..5 = [0,1,2,3,4,5] -> even first: [0,2,4, 1,3,5]
    torch.testing.assert_close(out[:6], torch.tensor([0.0, 2.0, 4.0, 1.0, 3.0, 5.0]))
    torch.testing.assert_close(out[6:], torch.tensor([6.0, 8.0, 10.0, 7.0, 9.0, 11.0]))


def test_interleaved_and_rotate_half_are_a_permutation_apart():
    """The claim in convert_hf.py's docstring, verified end to end.

    Take a projection weight W in Meta's (interleaved) layout. Then

        interleaved_rope( W @ x )  ==  unpermute( rotate_half( permute(W) @ x ) )

    i.e. permuting the weight rows converts one convention into the other. We
    check the equivalent and simpler statement: rotating the *permuted*
    projection with rotate-half gives the same values as rotating the original
    with interleaved RoPE, once the output rows are permuted back.
    """
    torch.manual_seed(0)
    B, T, H, Dh, in_dim = 1, 7, 4, 8, 16
    theta = 10_000.0

    w_meta = torch.randn(H * Dh, in_dim)
    x = torch.randn(B, T, in_dim)

    # Path A: Meta layout + interleaved RoPE
    q_meta = (x @ w_meta.T).view(B, T, H, Dh)
    out_meta = apply_rotary_interleaved(q_meta, theta)

    # Path B: permuted (HF) layout + rotate-half RoPE
    w_hf = permute_meta_to_hf(w_meta, H, Dh)
    q_hf = (x @ w_hf.T).view(B, T, H, Dh)
    out_hf = apply_rotary_half(q_hf, theta)

    # The two outputs live in different channel orders; map B back to A's order.
    out_hf_as_meta = (
        out_hf.reshape(B, T, H, 2, Dh // 2)
        .transpose(3, 4)
        .reshape(B, T, H, Dh)
    )
    torch.testing.assert_close(out_meta, out_hf_as_meta, rtol=1e-5, atol=1e-5)


def test_attention_scores_are_identical_under_either_convention():
    """The observable quantity -- q.k -- is convention independent."""
    torch.manual_seed(0)
    B, T, H, Dh, in_dim = 1, 6, 2, 8, 12
    theta = 10_000.0
    wq = torch.randn(H * Dh, in_dim)
    wk = torch.randn(H * Dh, in_dim)
    x = torch.randn(B, T, in_dim)

    def scores(w_q, w_k, rope):
        q = rope((x @ w_q.T).view(B, T, H, Dh), theta)
        k = rope((x @ w_k.T).view(B, T, H, Dh), theta)
        return torch.einsum("bthd,bshd->bhts", q, k)

    meta = scores(wq, wk, apply_rotary_interleaved)
    hf = scores(
        permute_meta_to_hf(wq, H, Dh), permute_meta_to_hf(wk, H, Dh), apply_rotary_half
    )
    torch.testing.assert_close(meta, hf, rtol=1e-5, atol=1e-5)


def test_meta_layout_flag_applies_the_permutation():
    """remap_hf_state_dict(from_meta_layout=True) must permute q and k only."""
    hf_model = LlamaForCausalLM(make_hf_config())
    cfg = config_from_hf(hf_model.config)
    sd = hf_model.state_dict()

    plain = remap_hf_state_dict(sd, cfg, from_meta_layout=False)
    permuted = remap_hf_state_dict(sd, cfg, from_meta_layout=True)

    q = "layers.0.self_attn.q_proj.weight"
    k = "layers.0.self_attn.k_proj.weight"
    v = "layers.0.self_attn.v_proj.weight"
    o = "layers.0.self_attn.o_proj.weight"
    assert not torch.equal(plain[q], permuted[q])
    assert not torch.equal(plain[k], permuted[k])
    assert torch.equal(plain[v], permuted[v]), "v_proj must not be permuted"
    assert torch.equal(plain[o], permuted[o]), "o_proj must not be permuted"
    # k_proj uses n_kv_heads, so the permutation must round-trip with that count.
    torch.testing.assert_close(
        permute_hf_to_meta(permuted[k], cfg.n_kv_heads, cfg.head_dim), plain[k]
    )


# ---------------------------------------------------------------------------
# optional: a real published checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("LLAMA_HF_PARITY_MODEL"),
    reason="set LLAMA_HF_PARITY_MODEL to check a real checkpoint (downloads weights)",
)
def test_real_checkpoint_parity():
    from llama.convert_hf import from_hf

    model_id = os.environ["LLAMA_HF_PARITY_MODEL"]
    ours = from_hf(model_id, dtype=torch.float32, max_seq_len=256)

    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()

    tokens = torch.randint(0, ours.config.vocab_size, (1, 16))
    with torch.no_grad():
        want = hf_model(tokens).logits
        got = ours(tokens)
    max_diff = (got - want).abs().max().item()
    assert max_diff < 2e-3, f"max logit diff {max_diff:.2e}"
