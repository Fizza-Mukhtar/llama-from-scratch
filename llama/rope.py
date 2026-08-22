"""Rotary Position Embeddings (RoPE), Su et al. 2021.

The idea
--------
Absolute position embeddings add a position vector to the token embedding.
RoPE instead *rotates* the query and key vectors by an angle proportional to
their absolute position. The trick is what happens inside the attention dot
product.

Split a head's `Dh`-dimensional vector into `Dh/2` two-dimensional pairs. Pair
`i` gets its own angular frequency

    inv_freq[i] = 1 / (theta ** (2i / Dh)),     i = 0 .. Dh/2 - 1

A token at absolute position `p` has its pair `i` rotated by angle `p *
inv_freq[i]`. Writing pair `i` of the query at position `m` as a 2-D vector and
`R(a)` as the 2x2 rotation by angle `a`:

    q_m = R(m * w) q,     k_n = R(n * w) k

Their dot product is

    <q_m, k_n> = (R(m w) q) . (R(n w) k)
               = q^T R(m w)^T R(n w) k
               = q^T R((n - m) w) k

because rotation matrices are orthogonal, so `R(a)^T R(b) = R(b - a)`. **The
attention score depends only on the relative offset `n - m`**, never on `m` and
`n` individually. That is the whole point: relative position falls out of an
absolute-position operation, with no learned parameters and nothing added to the
residual stream. `tests/test_rope.py` asserts exactly this identity.

`theta` controls the wavelength spread. Pair 0 rotates once per ~2*pi tokens;
the last pair rotates once per ~2*pi*theta tokens. So low pairs encode fine
local offsets and high pairs encode coarse long-range position. Raising theta
from 10_000 (Llama 2) to 500_000 (Llama 3) stretches every wavelength, which is
what lets Llama 3 address an 8k+ context without the highest-frequency pairs
wrapping around and aliasing.

Two ways to pair the channels
-----------------------------
There are two conventions for *which* channels form a pair, and they are not
interchangeable:

  * **interleaved** ("GPT-NeoX original" / Meta's reference `llama` repo):
    pairs are adjacent channels `(0,1), (2,3), (4,5), ...`. Naturally written
    with complex numbers: view the head as `Dh/2` complex values and multiply by
    `exp(i * p * w)`.
  * **rotate-half** (Hugging Face, and what we implement): pairs are
    `(0, Dh/2), (1, Dh/2+1), ...` -- channel `i` is paired with channel
    `i + Dh/2`. Implemented as `x*cos + rotate_half(x)*sin` where
    `rotate_half([x1, x2]) = [-x2, x1]`.

The two are **mathematically identical up to a fixed permutation of the head_dim
channels**. Both compute the same set of 2-D rotations; they just disagree about
where each pair lives in memory. This is *exactly* why Meta's original
checkpoints have to have their `q_proj`/`k_proj` rows permuted before they can
be loaded into Hugging Face's implementation -- see `llama/convert_hf.py`.

We use rotate-half because (a) it is what HF ships, so we can load HF weights
with no permutation and check parity against them directly, and (b) it is two
slices and a concat rather than a complex-tensor round trip, which keeps the
code real-valued and easy to read. Meta's own code uses interleaved.

Shapes
------
The cos/sin tables are `(max_seq_len, Dh)` -- the `Dh/2` frequencies are
duplicated (`cat([freqs, freqs], -1)`) so they line up with the rotate-half
layout and can multiply the full head vector elementwise.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def precompute_rope_tables(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the cos/sin lookup tables for every position up to `max_seq_len`.

    Always computed in float32: these are transcendental functions of positions
    that can reach into the thousands, and doing it in bf16 would quantise the
    angles badly. Callers cast to the activation dtype at apply time.

    Args:
        head_dim: `Dh`, must be even.
        max_seq_len: number of positions to tabulate.
        theta: base of the frequency geometric series (`rope_theta`).

    Returns:
        `(cos, sin)`, each `(max_seq_len, head_dim)`, float32.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    # One frequency per channel *pair*.
    # inv_freq[i] = 1 / theta ** (2i / Dh)   for i = 0 .. Dh/2 - 1
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    exponent = exponent / head_dim                              # (Dh/2,)
    inv_freq = 1.0 / (theta**exponent)                          # (Dh/2,)

    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # (T_max,)

    # Outer product: angle of pair i at position p.
    freqs = torch.outer(positions, inv_freq)                    # (T_max, Dh/2)

    # Duplicate so channel i and channel i + Dh/2 share a frequency, matching
    # the rotate-half pairing. This is the same `cat((freqs, freqs), -1)` HF does.
    emb = torch.cat((freqs, freqs), dim=-1)                     # (T_max, Dh)

    return emb.cos(), emb.sin()                                 # 2 x (T_max, Dh)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map `[x1, x2] -> [-x2, x1]`, splitting the last dim in half.

    This is the 90-degree rotation partner used by the rotate-half formulation:
    together with cos/sin it realises `R(angle)` on each `(i, i + Dh/2)` pair.

    Shapes: `(..., Dh) -> (..., Dh)`.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]        # (..., Dh/2)
    x2 = x[..., half:]        # (..., Dh/2)
    return torch.cat((-x2, x1), dim=-1)  # (..., Dh)


def apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate `x` by the angles encoded in `cos`/`sin`.

    Computes, per 2-D pair:

        out_1 = x_1 * cos - x_2 * sin
        out_2 = x_2 * cos + x_1 * sin

    which the vectorised form `x * cos + rotate_half(x) * sin` produces in one
    shot for all `Dh/2` pairs at once.

    Args:
        x:   `(B, T, H, Dh)` queries or keys. `H` is `n_heads` for q and
             `n_kv_heads` for k -- RoPE is applied per head and does not care.
        cos: `(T, Dh)` already sliced to the positions these tokens occupy.
        sin: `(T, Dh)` likewise.

    Returns:
        `(B, T, H, Dh)`, same dtype as `x`.
    """
    # (T, Dh) -> (1, T, 1, Dh) so it broadcasts over batch and heads.
    cos = cos[None, :, None, :].to(x.dtype)  # (1, T, 1, Dh)
    sin = sin[None, :, None, :].to(x.dtype)  # (1, T, 1, Dh)
    return x * cos + rotate_half(x) * sin    # (B, T, H, Dh)


class RotaryEmbedding(nn.Module):
    """Holds the precomputed cos/sin tables and hands out position slices.

    The tables are registered as *non-persistent* buffers: they move with
    `.to(device)` and `.cuda()` like parameters, but they are excluded from
    `state_dict()` because they are pure functions of the config. That keeps
    checkpoints free of derived data and means loading HF weights does not trip
    over missing/unexpected keys.

    Note the tables are kept in float32 even if the model is cast to bf16 --
    `apply_rotary` casts at the point of use.
    """

    def __init__(
        self, head_dim: int, max_seq_len: int, theta: float = 10_000.0
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        cos, sin = precompute_rope_tables(head_dim, max_seq_len, theta)
        self.register_buffer("cos_cached", cos, persistent=False)  # (T_max, Dh)
        self.register_buffer("sin_cached", sin, persistent=False)  # (T_max, Dh)

    def forward(self, seq_len: int, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the `(cos, sin)` slice for positions `[start_pos, start_pos + seq_len)`.

        `start_pos` is what makes RoPE work with a KV cache: during generation we
        feed a single new token (`seq_len == 1`) that actually sits at absolute
        position `start_pos`, so it must be rotated by `start_pos` angles -- not
        by 0, which is what a naive `cos[:1]` would give it. Getting this wrong
        produces a model that generates fine for the prompt and then degenerates
        token by token.

        Returns:
            `(cos, sin)`, each `(seq_len, Dh)`, float32.
        """
        end = start_pos + seq_len
        if end > self.max_seq_len:
            raise ValueError(
                f"position {end} exceeds max_seq_len {self.max_seq_len}: "
                "the RoPE tables were not built this long"
            )
        return self.cos_cached[start_pos:end], self.sin_cached[start_pos:end]

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, max_seq_len={self.max_seq_len}, "
            f"theta={self.theta}"
        )
