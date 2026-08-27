"""Autoregressive sampling: greedy, temperature, top-k and top-p (nucleus).

Why the KV cache changes the complexity
---------------------------------------
Without a cache, generating token `n` means re-running the whole prefix of
length `n` through every layer, because attention at step `n` needs the keys and
values of all previous tokens. Producing `N` tokens therefore costs
`O(N^2)` forward work -- the same keys and values are recomputed over and over.

With a cache, the keys and values of past tokens are kept, so each new token is
a **single forward pass of length 1**: `O(N)` total. The attention matmul at
step `n` is `(1, Dh) x (Dh, n)` instead of `(n, Dh) x (Dh, n)`.

Both paths are implemented here. `use_cache=False` exists purely so the test
suite can assert the two produce identical token sequences -- if they diverge,
the `start_pos` plumbing or the cache indexing is wrong. Nobody should generate
with `use_cache=False` in anger.

Sampling order
--------------
Filters are applied in this order, which is the convention every major
implementation follows:

    logits -> temperature -> top-k -> top-p -> softmax -> multinomial

Temperature first because it changes the *shape* of the distribution that the
truncation filters then measure. Applying top-p before temperature would compute
the nucleus from the untempered distribution and give a different (and usually
unintended) truncation set.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from .model import Llama

# Value used to knock a token out of the running. `-inf` is safe here because at
# least one token always survives every filter, so no row is ever fully masked.
NEG_INF = float("-inf")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide the logits by `temperature`.

    `T < 1` sharpens the distribution (more deterministic), `T > 1` flattens it
    (more random), `T == 1` leaves it alone. `T == 0` is handled by the caller as
    greedy decoding -- dividing by zero here would be a different kind of
    deterministic.

    Shapes: `(B, V) -> (B, V)`.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use temperature=0 for greedy")
    if temperature == 1.0:
        return logits
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the `k` highest-scoring tokens; set the rest to -inf.

    Fixed-size truncation: always exactly `k` candidates, regardless of how
    confident the model is. That is the weakness -- when the model is certain,
    `k` candidates include `k-1` bad ones; when it is uncertain, `k` may cut off
    genuinely plausible continuations.

    Shapes: `(B, V) -> (B, V)`.
    """
    if k <= 0:
        raise ValueError(f"top_k must be positive, got {k}")
    k = min(k, logits.size(-1))
    # kth_value: (B, 1) -- the score of the k-th best token in each row.
    kth_value = torch.topk(logits, k, dim=-1).values[:, -1:]
    return logits.masked_fill(logits < kth_value, NEG_INF)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of tokens whose probability mass
    reaches `p`, drop the rest.

    Adaptive truncation, which is the point: when the model is confident, one or
    two tokens already cover `p` and the nucleus is tiny; when it is unsure, the
    nucleus widens automatically. That is why top-p generally reads better than
    top-k at the same "diversity".

    The mask is `cumulative_before_this_token > p`, i.e. a token is dropped only
    if the mass *strictly before* it already exceeded `p`. Subtracting the
    token's own probability from the inclusive cumsum is what makes the token
    that *crosses* the threshold get kept -- otherwise a single token with
    probability 0.99 would be dropped for p=0.9 and the row would be empty.

    Shapes: `(B, V) -> (B, V)`.
    """
    if not 0.0 < p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {p}")
    if p == 1.0:
        return logits

    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)          # (B, V)
    cumulative = probs.cumsum(dim=-1)                 # (B, V), inclusive
    # mass strictly before this token
    exclusive = cumulative - probs                    # (B, V)
    sorted_remove = exclusive > p                     # (B, V) bool

    # Scatter the mask back into the original vocabulary order.
    remove = torch.zeros_like(sorted_remove).scatter(-1, sorted_idx, sorted_remove)
    return logits.masked_fill(remove, NEG_INF)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pick one token per batch row from next-token logits.

    Args:
        logits: `(B, V)` scores for the next token.
        temperature: `0.0` means greedy (argmax); otherwise divides the logits.
        top_k: keep only the k best tokens, or None.
        top_p: keep the smallest nucleus reaching mass p, or None.
        generator: optional RNG for reproducible sampling.

    Returns:
        `(B, 1)` int64 token ids.
    """
    if temperature == 0.0:
        # Greedy. Filters are irrelevant: the argmax always survives any of them.
        return logits.argmax(dim=-1, keepdim=True)

    logits = apply_temperature(logits, temperature)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)

    # Sample in float32 for a well-conditioned distribution even under bf16.
    probs = F.softmax(logits.float(), dim=-1)              # (B, V)
    return torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)


@torch.no_grad()
def generate(
    model: Llama,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    on_token: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Generate `max_new_tokens` continuations for each row of `prompt`.

    Args:
        model: a `Llama` in eval mode (this function does not switch it).
        prompt: `(B, T_prompt)` int64. All rows must be the same length -- this
            implementation has no padding mask, so pad-and-batch prompts of
            different lengths would attend to the padding.
        max_new_tokens: how many tokens to append.
        temperature: `0.0` for greedy decoding.
        top_k / top_p: optional truncation filters (may be combined).
        use_cache: `True` uses the KV cache (one length-1 forward per token).
            `False` recomputes the full prefix every step -- same output,
            quadratically slower. Kept for the equivalence test.
        eos_token_id: stop early once every row has emitted this token.
        generator: RNG for reproducible sampling.
        on_token: optional callback receiving each new `(B, 1)` token, for
            streaming output.

    Returns:
        `(B, T_prompt + n_generated)` int64, the prompt with the continuation
        appended. `n_generated` may be less than `max_new_tokens` if every row
        hit `eos_token_id`.
    """
    if prompt.dim() != 2:
        raise ValueError(f"prompt must be (B, T), got shape {tuple(prompt.shape)}")

    B, T_prompt = prompt.shape
    if T_prompt == 0:
        raise ValueError("prompt must contain at least one token")
    total_len = T_prompt + max_new_tokens
    if total_len > model.config.max_seq_len:
        raise ValueError(
            f"prompt ({T_prompt}) + max_new_tokens ({max_new_tokens}) = {total_len} "
            f"exceeds max_seq_len ({model.config.max_seq_len})"
        )

    device = prompt.device
    tokens = prompt.clone()

    if use_cache:
        # Allocate once, and zero any state left over from a previous call.
        if not model.has_caches or model.layers[0].self_attn.cache_k.shape[0] < B:
            model.setup_caches(max_batch_size=B, device=device)
        else:
            model.reset_caches()

    # Rows that have already emitted EOS; they keep emitting EOS so the tensor
    # stays rectangular.
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    # --- prefill --------------------------------------------------------------
    # Process the whole prompt in one pass. Only the *last* position's logits
    # matter for the first generated token, but running the full prompt is what
    # populates the cache for every earlier position.
    if use_cache:
        logits = model(tokens, start_pos=0, use_cache=True)  # (B, T_prompt, V)
    else:
        logits = model(tokens, use_cache=False)              # (B, T_prompt, V)
    next_logits = logits[:, -1, :]                           # (B, V)

    # --- decode ---------------------------------------------------------------
    for _ in range(max_new_tokens):
        next_token = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )  # (B, 1)

        if eos_token_id is not None:
            # Finished rows emit EOS forever rather than drifting off.
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, eos_token_id),
                next_token,
            )
            finished |= next_token.squeeze(1) == eos_token_id

        tokens = torch.cat([tokens, next_token], dim=1)  # (B, T+1)
        if on_token is not None:
            on_token(next_token)

        if eos_token_id is not None and bool(finished.all()):
            break

        if tokens.shape[1] >= total_len:
            break  # produced everything asked for; no need for another forward

        if use_cache:
            # One token, positioned at the end of what the cache already holds.
            start_pos = tokens.shape[1] - 1
            logits = model(next_token, start_pos=start_pos, use_cache=True)  # (B,1,V)
        else:
            # Recompute everything from scratch. Same numbers, O(N^2) work.
            logits = model(tokens, use_cache=False)  # (B, T, V)
        next_logits = logits[:, -1, :]  # (B, V)

    return tokens
