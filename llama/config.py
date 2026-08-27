"""Configuration for the Llama architecture.

Everything the model needs to know about its own shape lives here, so no module
below this one ever contains a magic number. A `LlamaConfig` is a plain
dataclass: on construction, `__post_init__` fills in the derived fields
(`n_kv_heads`, `head_dim`, `hidden_dim`) and validates the combination, and from
then on it is treated as read-only.

Terminology used throughout the repo (the tensor-shape comments follow it
exactly):

    B  = batch size
    T  = sequence length of the current forward pass
    D  = model width, `dim`
    H  = number of query heads,     `n_heads`
    Hk = number of key/value heads, `n_kv_heads`   (Hk <= H, and H % Hk == 0)
    Dh = per-head width,            `head_dim`     (usually D // H)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LlamaConfig:
    """Shape and hyper-parameters of one Llama model.

    Attributes
    ----------
    vocab_size:
        Number of tokens in the tokenizer. Sets the embedding table size and the
        `lm_head` output width.
    dim:
        Model width `D`, i.e. the size of the residual stream.
    n_layers:
        Number of transformer blocks.
    n_heads:
        Number of *query* heads `H`.
    max_seq_len:
        Longest context the model is built for. Sizes the RoPE tables and the
        preallocated KV cache.
    n_kv_heads:
        Number of *key/value* heads `Hk` for grouped-query attention. `None`
        means "same as `n_heads`", which is plain multi-head attention (MHA).
        `n_kv_heads == 1` would be multi-query attention (MQA).
    head_dim:
        Width of a single head `Dh`. `None` means `dim // n_heads`, which is what
        every released Llama uses. Kept configurable because Llama-3-style models
        are free to decouple the two, and it makes tiny test configs easier.
    rope_theta:
        Base of the rotary frequency geometric series. 10_000 for Llama 1/2,
        500_000 for Llama 3 (a larger base stretches the wavelengths so the model
        can address longer contexts).
    norm_eps:
        Epsilon inside RMSNorm, added to the mean square before the rsqrt.
    hidden_dim:
        Inner width of the SwiGLU MLP. `None` means "derive it the Llama way"
        (see `_compute_hidden_dim`).
    ffn_dim_multiplier:
        Optional extra scale applied when deriving `hidden_dim`. Llama 2 70B and
        Llama 3 8B/70B use 1.3. `None` means 1.0.
    multiple_of:
        `hidden_dim` is rounded *up* to a multiple of this so the MLP matmuls stay
        friendly to tensor cores. 256 for Llama 2, 1024 for Llama 3.
    tie_embeddings:
        If True, `lm_head.weight` *is* the token-embedding table (weight tying).
        Llama 2 7B/13B/70B and Llama 3 8B/70B do **not** tie; small models
        (Llama 3.2 1B, and our `tiny` preset) do, because the embedding table
        would otherwise be a large fraction of their parameters.
    init_std:
        Standard deviation of the normal weight init.
    """

    # --- required, no sensible default ---------------------------------------
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    max_seq_len: int

    # --- optional / derived ---------------------------------------------------
    n_kv_heads: int | None = None
    head_dim: int | None = None
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    hidden_dim: int | None = None
    ffn_dim_multiplier: float | None = None
    multiple_of: int = 256
    tie_embeddings: bool = False
    init_std: float = 0.02

    def __post_init__(self) -> None:
        # Grouped-query attention: `None` collapses to plain multi-head.
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.head_dim is None:
            if self.dim % self.n_heads != 0:
                raise ValueError(
                    f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads}) "
                    "when head_dim is not given explicitly"
                )
            self.head_dim = self.dim // self.n_heads
        if self.hidden_dim is None:
            self.hidden_dim = _compute_hidden_dim(
                dim=self.dim,
                multiple_of=self.multiple_of,
                ffn_dim_multiplier=self.ffn_dim_multiplier,
            )
        self._validate()

    def _validate(self) -> None:
        for name in ("vocab_size", "dim", "n_layers", "n_heads", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads "
                f"({self.n_kv_heads}): every KV head serves an equal-sized group of "
                "query heads"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even: RoPE rotates the head "
                "dimension in pairs"
            )

    # --- convenience ----------------------------------------------------------

    @property
    def n_rep(self) -> int:
        """How many query heads share one KV head (the GQA group size)."""
        return self.n_heads // self.n_kv_heads

    @property
    def q_dim(self) -> int:
        """Output width of `q_proj`: H * Dh."""
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        """Output width of `k_proj` / `v_proj`: Hk * Dh."""
        return self.n_kv_heads * self.head_dim

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "LlamaConfig":
        """Build a config from a named preset, e.g. `LlamaConfig.from_preset("tiny")`.

        Overrides are applied *before* `__post_init__` runs, so overriding `dim`
        also re-derives `head_dim` and `hidden_dim`.
        """
        if name not in PRESETS:
            raise KeyError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        kwargs = dict(PRESETS[name])
        kwargs.update(overrides)
        return cls(**kwargs)


def _compute_hidden_dim(
    dim: int,
    multiple_of: int,
    ffn_dim_multiplier: float | None = None,
) -> int:
    """Derive the SwiGLU inner width the way Meta's reference code does.

    A vanilla (non-gated) transformer MLP is `4 * dim` wide and uses *two*
    matrices, costing `2 * (4 * dim) * dim` parameters. SwiGLU needs *three*
    matrices (gate, up, down). To keep the parameter count of the block roughly
    unchanged, the inner width is scaled by 2/3:

        hidden = int(2 / 3 * (4 * dim))

    then optionally scaled by `ffn_dim_multiplier`, then rounded **up** to a
    multiple of `multiple_of` for hardware efficiency.

    Worked examples:
        Llama 2 7B : dim=4096, mult=256         -> 16384 -> 10922 -> 11008
        Llama 3 8B : dim=4096, mult=1024, x1.3  -> 16384 -> 10922 -> 14198 -> 14336
    """
    hidden_dim = 4 * dim
    hidden_dim = int(2 * hidden_dim / 3)
    if ffn_dim_multiplier is not None:
        hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    # round up to the next multiple of `multiple_of`
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return hidden_dim


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
# Stored as plain dicts (not LlamaConfig instances) so `from_preset` can apply
# overrides *before* the derived fields are computed.

PRESETS: dict[str, dict] = {
    # Small enough to train and test on a laptop CPU in seconds.
    # Byte-level vocab, GQA with 2 KV heads for 4 query heads (n_rep = 2),
    # tied embeddings because the embedding table would otherwise dominate.
    "tiny": dict(
        vocab_size=256,
        dim=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=256,
        rope_theta=10_000.0,
        norm_eps=1e-5,
        multiple_of=32,
        tie_embeddings=True,
    ),
    # meta-llama/Llama-2-7b-hf
    "llama2_7b": dict(
        vocab_size=32_000,
        dim=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=32,           # no GQA in 7B -- plain MHA
        max_seq_len=4096,
        rope_theta=10_000.0,
        norm_eps=1e-5,
        multiple_of=256,         # -> hidden_dim 11008
        tie_embeddings=False,
    ),
    # meta-llama/Meta-Llama-3-8B
    "llama3_8b": dict(
        vocab_size=128_256,      # 128k BPE vocab + special tokens
        dim=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,            # GQA: 4 query heads per KV head
        max_seq_len=8192,
        rope_theta=500_000.0,    # long-context base
        norm_eps=1e-5,
        multiple_of=1024,
        ffn_dim_multiplier=1.3,  # -> hidden_dim 14336
        tie_embeddings=False,
    ),
}


def tiny(**overrides) -> LlamaConfig:
    """The test / CPU-training config."""
    return LlamaConfig.from_preset("tiny", **overrides)


def llama2_7b(**overrides) -> LlamaConfig:
    return LlamaConfig.from_preset("llama2_7b", **overrides)


def llama3_8b(**overrides) -> LlamaConfig:
    return LlamaConfig.from_preset("llama3_8b", **overrides)
