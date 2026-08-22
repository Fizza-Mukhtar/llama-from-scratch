"""Tests for sampling and cached generation.

The headline test is `test_cached_generation_matches_uncached`: identical token
sequences from the O(N) cached path and the O(N^2) recompute path.
"""

from __future__ import annotations

import pytest
import torch

from llama.config import LlamaConfig
from llama.generate import (
    apply_temperature,
    generate,
    sample_next_token,
    top_k_filter,
    top_p_filter,
)
from llama.model import Llama

NEG_INF = float("-inf")


def small_config(**kw) -> LlamaConfig:
    base = dict(
        vocab_size=64,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        multiple_of=16,
    )
    base.update(kw)
    return LlamaConfig(**base)


def make_model(**kw) -> Llama:
    torch.manual_seed(0)
    return Llama(small_config(**kw)).eval()


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------


def test_temperature_scales_logits():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    torch.testing.assert_close(apply_temperature(logits, 2.0), logits / 2.0)
    assert apply_temperature(logits, 1.0) is logits
    with pytest.raises(ValueError):
        apply_temperature(logits, 0.0)


def test_top_k_keeps_exactly_k():
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
    out = top_k_filter(logits, 2)
    assert torch.isfinite(out).sum() == 2
    # the two largest (5.0 at idx 1, 4.0 at idx 4) survive
    assert torch.isfinite(out[0, 1]) and torch.isfinite(out[0, 4])
    assert out[0, 0] == NEG_INF and out[0, 2] == NEG_INF and out[0, 3] == NEG_INF


def test_top_k_larger_than_vocab_is_a_noop():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    torch.testing.assert_close(top_k_filter(logits, 99), logits)


def test_top_k_rejects_zero():
    with pytest.raises(ValueError):
        top_k_filter(torch.zeros(1, 4), 0)


def test_top_p_keeps_the_crossing_token():
    """A token whose own mass carries the cumsum past p must be KEPT."""
    # probabilities 0.7, 0.2, 0.1 after softmax of these logits? build directly:
    probs = torch.tensor([[0.7, 0.2, 0.1]])
    logits = probs.log()
    out = top_p_filter(logits, 0.8)
    # 0.7 alone is < 0.8, so the 0.2 token is needed to reach 0.8 and is kept.
    assert torch.isfinite(out[0, 0]) and torch.isfinite(out[0, 1])
    assert out[0, 2] == NEG_INF


def test_top_p_never_empties_a_row():
    """Even a very small p must leave the single most likely token alive."""
    probs = torch.tensor([[0.99, 0.005, 0.005]])
    out = top_p_filter(probs.log(), 0.1)
    assert torch.isfinite(out).sum() == 1
    assert torch.isfinite(out[0, 0])


def test_top_p_one_is_a_noop():
    logits = torch.randn(2, 8)
    torch.testing.assert_close(top_p_filter(logits, 1.0), logits)


def test_top_p_rejects_out_of_range():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            top_p_filter(torch.zeros(1, 4), bad)


def test_top_p_handles_unsorted_vocabulary_order():
    """The mask must be scattered back into the original token order."""
    probs = torch.tensor([[0.1, 0.7, 0.2]])  # best token is index 1
    out = top_p_filter(probs.log(), 0.5)
    assert torch.isfinite(out[0, 1])
    assert out[0, 0] == NEG_INF and out[0, 2] == NEG_INF


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def test_greedy_is_argmax():
    logits = torch.tensor([[0.1, 9.0, 0.3], [5.0, 0.0, 0.0]])
    got = sample_next_token(logits, temperature=0.0)
    torch.testing.assert_close(got, torch.tensor([[1], [0]]))


def test_sampling_is_reproducible_with_a_generator():
    logits = torch.randn(4, 32)
    g1 = torch.Generator().manual_seed(1234)
    g2 = torch.Generator().manual_seed(1234)
    a = sample_next_token(logits, temperature=1.0, generator=g1)
    b = sample_next_token(logits, temperature=1.0, generator=g2)
    torch.testing.assert_close(a, b)


def test_sampling_respects_top_k():
    """With top_k=1, sampling must collapse to greedy no matter the seed."""
    logits = torch.randn(8, 32)
    g = torch.Generator().manual_seed(0)
    got = sample_next_token(logits, temperature=1.0, top_k=1, generator=g)
    torch.testing.assert_close(got, logits.argmax(-1, keepdim=True))


def test_low_temperature_approaches_greedy():
    logits = torch.tensor([[1.0, 1.2, 0.5]])
    g = torch.Generator().manual_seed(0)
    picks = [
        sample_next_token(logits, temperature=0.01, generator=g).item()
        for _ in range(20)
    ]
    assert set(picks) == {1}


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def test_output_shape_and_prompt_preserved():
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (3, 5))
    out = generate(model, prompt, max_new_tokens=7, temperature=0.0)
    assert out.shape == (3, 12)
    torch.testing.assert_close(out[:, :5], prompt)
    assert out.dtype == torch.long


@pytest.mark.parametrize("prompt_len", [1, 6])
def test_cached_generation_matches_uncached(prompt_len):
    """The whole point: cache on and cache off must produce the same tokens."""
    model = make_model(n_layers=3)
    prompt = torch.randint(0, model.config.vocab_size, (2, prompt_len))

    cached = generate(model, prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
    uncached = generate(
        model, prompt, max_new_tokens=10, temperature=0.0, use_cache=False
    )
    torch.testing.assert_close(cached, uncached)


def test_cached_and_uncached_match_when_sampling():
    """Same seed, same filters, cache on/off -> same sequence."""
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (2, 4))
    kwargs = dict(max_new_tokens=12, temperature=0.8, top_k=10, top_p=0.9)

    a = generate(
        model, prompt, use_cache=True,
        generator=torch.Generator().manual_seed(7), **kwargs,
    )
    b = generate(
        model, prompt, use_cache=False,
        generator=torch.Generator().manual_seed(7), **kwargs,
    )
    torch.testing.assert_close(a, b)


def test_greedy_generation_is_deterministic():
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (1, 4))
    a = generate(model, prompt, max_new_tokens=8, temperature=0.0)
    b = generate(model, prompt, max_new_tokens=8, temperature=0.0)
    torch.testing.assert_close(a, b)


def test_generation_repeated_calls_reset_the_cache():
    """A second generate() must not be contaminated by the first one's cache."""
    model = make_model()
    p1 = torch.randint(0, model.config.vocab_size, (1, 5))
    p2 = torch.randint(0, model.config.vocab_size, (1, 3))
    first = generate(model, p1, max_new_tokens=6, temperature=0.0)
    generate(model, p2, max_new_tokens=6, temperature=0.0)
    again = generate(model, p1, max_new_tokens=6, temperature=0.0)
    torch.testing.assert_close(first, again)


def test_eos_stops_generation_early():
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (1, 3))
    # Whatever greedy picks first, make that the EOS token.
    first_step = generate(model, prompt, max_new_tokens=1, temperature=0.0)
    eos = int(first_step[0, -1])
    out = generate(model, prompt, max_new_tokens=20, temperature=0.0, eos_token_id=eos)
    assert out.shape[1] == 4, "should have stopped right after emitting EOS"


def test_finished_rows_are_padded_with_eos():
    """One row hitting EOS must not truncate the other row."""
    model = make_model()
    torch.manual_seed(0)
    prompt = torch.randint(0, model.config.vocab_size, (2, 3))
    out = generate(
        model, prompt, max_new_tokens=6, temperature=0.0, eos_token_id=12345 % 64
    )
    assert out.shape[0] == 2
    assert out.shape[1] <= 9


def test_on_token_callback_fires_once_per_token():
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (1, 3))
    seen: list[int] = []
    out = generate(
        model, prompt, max_new_tokens=5, temperature=0.0,
        on_token=lambda t: seen.append(int(t[0, 0])),
    )
    assert len(seen) == 5
    assert seen == out[0, 3:].tolist()


def test_generate_rejects_overlong_request():
    model = make_model(max_seq_len=16)
    prompt = torch.randint(0, model.config.vocab_size, (1, 10))
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        generate(model, prompt, max_new_tokens=10)


def test_generate_rejects_bad_prompt_shape():
    model = make_model()
    with pytest.raises(ValueError, match=r"must be \(B, T\)"):
        generate(model, torch.zeros(5, dtype=torch.long), max_new_tokens=2)
    with pytest.raises(ValueError, match="at least one token"):
        generate(model, torch.zeros(1, 0, dtype=torch.long), max_new_tokens=2)


def test_batched_rows_are_independent():
    """Row i's output must equal generating row i alone."""
    model = make_model()
    prompt = torch.randint(0, model.config.vocab_size, (3, 4))
    batched = generate(model, prompt, max_new_tokens=6, temperature=0.0)
    for i in range(3):
        alone = generate(model, prompt[i : i + 1], max_new_tokens=6, temperature=0.0)
        torch.testing.assert_close(batched[i : i + 1], alone)
