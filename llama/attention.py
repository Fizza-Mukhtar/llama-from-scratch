"""Grouped-Query Attention (GQA) with a preallocated KV cache.

MHA vs MQA vs GQA
-----------------
Standard multi-head attention (MHA) gives every one of the `H` query heads its
own key head and value head. During autoregressive generation you must keep the
keys and values of every past token around, so the KV cache costs

    2 (K and V) * n_layers * B * T * H * Dh * bytes_per_element

For Llama 2 7B in bf16 at 4096 tokens that is 2*32*1*4096*32*128*2 = **2.0 GB**
for a *single* sequence. Generation is memory-bandwidth bound -- every decoded
token must stream that entire cache through the ALUs -- so the cache size, not
the FLOPs, is what caps your batch size and your tokens/sec.

Multi-query attention (MQA, Shazeer 2019) goes to the other extreme: `H` query
heads share **one** key head and one value head. The cache shrinks by a factor
of `H` (2.0 GB -> 64 MB), decoding gets dramatically faster, but quality drops
measurably and training becomes less stable -- you have thrown away almost all
of the representational diversity on the key/value side.

Grouped-query attention (GQA, Ainslie et al. 2023) interpolates: use `Hk` key/
value heads with `1 < Hk < H`, and let each KV head serve a *group* of
`n_rep = H / Hk` query heads. Llama 3 8B uses `H=32, Hk=8`, so `n_rep=4` and the
cache shrinks 4x (2.0 GB -> 512 MB at the same context) while quality stays
within noise of MHA. That is the trade-off in one line: **GQA buys back most of
MQA's memory-bandwidth win while keeping almost all of MHA's quality**, and it
is tunable rather than all-or-nothing.

Note `n_kv_heads == n_heads` recovers exact MHA and `n_kv_heads == 1` recovers
exact MQA, so this one module covers all three. `tests/test_attention.py` checks
the MHA equivalence explicitly.

repeat_interleave vs expand
---------------------------
To run the attention matmul we need `H` key heads, so each KV head is broadcast
to its `n_rep` query heads. Two ways:

  * `torch.repeat_interleave(k, n_rep, dim=2)` -- clear, but *materialises* a
    full `H`-head copy, allocating `n_rep`x the memory and writing it out.
  * `k[:, :, :, None, :].expand(...).reshape(...)` -- `expand` is a zero-copy
    stride trick; the `reshape` then forces one contiguous copy. Same result,
    but it is the form HF and Meta both ship, and it composes better with
    `torch.compile` (which can often fuse the copy away entirely).

They are numerically identical. We use the expand form, and the test suite
checks it against `repeat_interleave` so the equivalence is not just a claim.

The genuinely important part is the *ordering*: KV head `h` must serve query
heads `h*n_rep .. h*n_rep + n_rep - 1` (interleaved), **not** query heads
`h, h+Hk, h+2*Hk, ...` (tiled). Both `repeat_interleave` and the expand-then-
reshape above give the interleaved order. Using `repeat`/`tile` instead would
silently pair every query head with the wrong KV head -- the shapes still line
up, the model still runs, and it quietly produces garbage. This is the single
easiest way to get GQA wrong.

The KV cache
------------
Preallocated once as `(B_max, max_seq_len, Hk, Dh)` per layer and written in
place at `start_pos`. Preallocating (rather than `torch.cat`-ing a growing
tensor every step) means no reallocation or copy per token, and a fixed memory
footprint you can reason about up front. The cache is a *non-persistent* buffer
so it never lands in a checkpoint.

Positions `[0, start_pos)` hold previously written keys/values; the current call
writes `[start_pos, start_pos + T)` and then attends over `[0, start_pos + T)`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LlamaConfig
from .rope import apply_rotary


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast each KV head to the `n_rep` query heads that share it.

    Equivalent to `torch.repeat_interleave(x, n_rep, dim=2)` but without
    materialising an intermediate; see the module docstring.

    Shapes:
        input : (B, S, Hk, Dh)
        output: (B, S, Hk * n_rep, Dh) == (B, S, H, Dh)

    Head `j` of the output reads KV head `j // n_rep`.
    """
    if n_rep == 1:
        return x
    B, S, Hk, Dh = x.shape
    # Insert a length-1 axis right *after* the head axis and expand along it, so
    # the copies of head h land contiguously at output positions h*n_rep + r.
    x = x[:, :, :, None, :].expand(B, S, Hk, n_rep, Dh)  # (B, S, Hk, n_rep, Dh)
    return x.reshape(B, S, Hk * n_rep, Dh)               # (B, S, H, Dh)


def build_causal_mask(
    seq_len: int,
    start_pos: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the additive causal mask for one forward pass.

    Query `i` of this call sits at absolute position `start_pos + i`. Keys run
    over *all* cached positions `j = 0 .. start_pos + seq_len - 1`. A query may
    attend to key `j` iff `j <= start_pos + i`.

    Returns:
        `(1, 1, T, S)` where `S = start_pos + seq_len`, containing `0.0` where
        attention is allowed and `finfo(dtype).min` where it is forbidden. The
        leading singleton dims broadcast over batch and heads.

    Why `finfo(dtype).min` and not `-inf`: adding `-inf` is fine here (no row is
    ever fully masked, since a query can always see itself), but the finite
    sentinel is what HF uses and it keeps things safe if the mask is ever
    combined with a padding mask that *could* produce an all-masked row.

    Note the single-token decode case: `seq_len == 1` gives a mask that is all
    zeros -- the new token legitimately attends to every cached position. Callers
    may skip building it entirely.
    """
    total = start_pos + seq_len
    q_pos = torch.arange(seq_len, device=device) + start_pos      # (T,)
    k_pos = torch.arange(total, device=device)                    # (S,)
    allowed = k_pos[None, :] <= q_pos[:, None]                    # (T, S) bool
    mask = torch.zeros(seq_len, total, device=device, dtype=dtype)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)           # (T, S)
    return mask[None, None, :, :]                                 # (1, 1, T, S)


class Attention(nn.Module):
    """Grouped-query self-attention with rotary embeddings and a KV cache.

    Projections (all bias-free, as in every Llama):
        q_proj: (D)  -> (H  * Dh)
        k_proj: (D)  -> (Hk * Dh)
        v_proj: (D)  -> (Hk * Dh)
        o_proj: (H * Dh) -> (D)

    Note `k_proj`/`v_proj` are *narrower* than `q_proj` whenever GQA is on --
    that is where the parameter saving comes from, on top of the cache saving.
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep
        self.max_seq_len = config.max_seq_len
        # 1/sqrt(Dh): keeps the variance of the dot product ~1 so softmax does
        # not saturate as head_dim grows.
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Benchmarking escape hatch, off by default. The manual path above is
        # the real implementation; this swaps only the softmax(QK^T/sqrt(d))V
        # core for PyTorch's fused kernel so `scripts/benchmark.py` can measure
        # what the fusion is worth. See `set_attention_impl` on the model.
        self.use_sdpa = False

        self.q_proj = nn.Linear(config.dim, config.q_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.kv_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.kv_dim, bias=False)
        self.o_proj = nn.Linear(config.q_dim, config.dim, bias=False)

        # Allocated on demand by `setup_cache`; None means "no cache available".
        # Registered as None *buffers* rather than plain attributes so that later
        # assignment routes through nn.Module's buffer machinery (and so they
        # move with .to(device) once populated). A None buffer is skipped by
        # state_dict(), and these are non-persistent besides.
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)

    # --- KV cache management -------------------------------------------------

    def setup_cache(
        self,
        max_batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Preallocate the KV cache: two `(B_max, max_seq_len, Hk, Dh)` tensors.

        Registered non-persistently so `state_dict()` stays clean -- the cache is
        transient decoding state, not model weights.
        """
        shape = (max_batch_size, self.max_seq_len, self.n_kv_heads, self.head_dim)
        self.cache_k = torch.zeros(shape, device=device, dtype=dtype)
        self.cache_v = torch.zeros(shape, device=device, dtype=dtype)

    def reset_cache(self) -> None:
        """Zero the cache without reallocating (cheap between generations)."""
        if self.cache_k is not None:
            self.cache_k.zero_()
            self.cache_v.zero_()

    def free_cache(self) -> None:
        """Drop the cache tensors entirely and reclaim the memory."""
        self.cache_k = None
        self.cache_v = None

    # --- forward -------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:         (B, T, D) residual-stream activations, already normed.
            cos, sin:  (T, Dh) RoPE tables sliced to positions
                       `[start_pos, start_pos + T)`.
            mask:      (1, 1, T, S) additive causal mask, or None for no masking
                       (correct when `T == 1`).
            start_pos: absolute position of the first token in `x`.
            use_cache: read/write the preallocated KV cache.

        Returns:
            (B, T, D)
        """
        B, T, _ = x.shape

        # --- project -------------------------------------------------------
        # (B, T, D) -> (B, T, H*Dh) -> (B, T, H, Dh)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        # (B, T, D) -> (B, T, Hk*Dh) -> (B, T, Hk, Dh)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        # --- rotary --------------------------------------------------------
        # Applied to q and k only. v carries content, not position, so rotating
        # it would corrupt the values that get mixed into the output.
        q = apply_rotary(q, cos, sin)  # (B, T, H,  Dh)
        k = apply_rotary(k, cos, sin)  # (B, T, Hk, Dh)

        # --- KV cache ------------------------------------------------------
        if use_cache:
            if self.cache_k is None:
                raise RuntimeError(
                    "use_cache=True but no cache is allocated; "
                    "call model.setup_caches(max_batch_size=...) first"
                )
            if start_pos + T > self.max_seq_len:
                raise ValueError(
                    f"sequence position {start_pos + T} exceeds max_seq_len "
                    f"{self.max_seq_len}"
                )
            # Write this call's keys/values in place at their absolute slots...
            self.cache_k[:B, start_pos : start_pos + T] = k
            self.cache_v[:B, start_pos : start_pos + T] = v
            # ...then attend over everything written so far, including this call.
            k = self.cache_k[:B, : start_pos + T]  # (B, S, Hk, Dh), S = start_pos + T
            v = self.cache_v[:B, : start_pos + T]  # (B, S, Hk, Dh)

        # --- share KV heads across query groups ----------------------------
        k = repeat_kv(k, self.n_rep)  # (B, S, H, Dh)
        v = repeat_kv(v, self.n_rep)  # (B, S, H, Dh)

        # --- to (B, H, T, Dh) so the matmul batches over (B, H) -------------
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)  # (B, H, S, Dh)
        v = v.transpose(1, 2)  # (B, H, S, Dh)

        if self.use_sdpa:
            # Benchmark-only path; never fused into the manual one below.
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=self.scale
            )  # (B, H, T, Dh)
        else:
            # --- scaled dot-product attention, written out ---------------------
            # (B, H, T, Dh) @ (B, H, Dh, S) -> (B, H, T, S)
            scores = torch.matmul(q, k.transpose(2, 3)) * self.scale
            if mask is not None:
                scores = scores + mask  # broadcast (1, 1, T, S) over B and H
            # Softmax in float32 regardless of activation dtype: the exponential
            # is the least forgiving op in the block, and bf16 has 8 mantissa bits.
            attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)  # (B,H,T,S)
            # (B, H, T, S) @ (B, H, S, Dh) -> (B, H, T, Dh)
            out = torch.matmul(attn, v)

        # --- merge heads and project back ----------------------------------
        # (B, H, T, Dh) -> (B, T, H, Dh) -> (B, T, H*Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)  # (B, T, D)
