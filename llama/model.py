"""The Llama model: embedding -> N transformer blocks -> final RMSNorm -> lm_head.

    tokens (B, T) int64
      -> embed_tokens        (B, T, D)
      -> block 0 .. N-1      (B, T, D)      each: x + attn(norm(x)); x + mlp(norm(x))
      -> norm                (B, T, D)      final RMSNorm
      -> lm_head             (B, T, vocab)  logits

Things worth noticing
---------------------
**No positional embedding is added to the token embeddings.** Position enters
*only* through RoPE, inside attention, applied to q and k. The residual stream
itself never carries an absolute position vector.

**The final RMSNorm is not optional.** Under pre-norm, every block only adds to
the residual stream and nothing rescales it, so its magnitude grows with depth.
Feeding that directly into `lm_head` would produce logits whose scale depends on
`n_layers`. The final norm puts the stream back on a fixed scale before the
vocabulary projection.

**RoPE tables and the causal mask are built once here**, not per layer. All
`n_layers` blocks share the same `(cos, sin)` slice and the same mask, so we
compute them once per forward pass and thread them down.

**Weight tying** (`tie_embeddings`) makes `lm_head.weight` literally the same
tensor object as `embed_tokens.weight`. For the `tiny` preset that is a large
fraction of the parameters; for 7B/8B it is not, and Meta does not tie there.

Initialisation
--------------
All weights are normal(0, `init_std`), except the projections that write *into*
the residual stream -- `o_proj` (attention output) and `down_proj` (MLP output)
-- which are scaled by `1 / sqrt(2 * n_layers)`.

The reason: each block adds two contributions to the residual stream, so after
`n_layers` blocks the stream has accumulated `2 * n_layers` independent additions
and its variance grows linearly with depth. Scaling the residual-writing
projections by `1/sqrt(2 * n_layers)` makes each contribution's variance shrink
proportionally, so the stream's variance stays O(1) at the output no matter how
deep the model is. This is the GPT-2 initialisation scheme and it is what keeps
early training stable without a depth-dependent learning-rate schedule.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import build_causal_mask
from .block import TransformerBlock
from .config import LlamaConfig
from .rmsnorm import RMSNorm
from .rope import RotaryEmbedding


class Llama(nn.Module):
    """A decoder-only Llama transformer.

    Module names deliberately mirror Hugging Face's `LlamaForCausalLM`, whose
    tree is `model.embed_tokens`, `model.layers.<i>`, `model.norm`, `lm_head`.
    We flatten `model.` away (our modules are `embed_tokens`, `layers`, `norm`,
    `lm_head`), which is the only structural rename `convert_hf.py` has to do.
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config

        # (vocab, D) lookup table
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, i) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # RoPE tables, shared by every layer. Non-persistent buffers inside.
        self.rotary = RotaryEmbedding(
            config.head_dim, config.max_seq_len, config.rope_theta
        )

        if config.tie_embeddings:
            # Same tensor object, not a copy: one set of gradients, one update.
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

    # --- initialisation ------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:  # Llama has none, but be safe
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        # RMSNorm weights stay at their ones-init.

    def _scale_residual_projections(self) -> None:
        """Shrink the two projections that write into the residual stream.

        std -> std / sqrt(2 * n_layers), so the residual variance stays O(1)
        regardless of depth. See the module docstring.
        """
        scale = (2 * self.config.n_layers) ** -0.5
        for block in self.layers:
            with torch.no_grad():
                block.self_attn.o_proj.weight.mul_(scale)
                block.mlp.down_proj.weight.mul_(scale)

    # --- KV cache ------------------------------------------------------------

    def setup_caches(
        self,
        max_batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Preallocate every layer's KV cache. Call once before generating."""
        if device is None:
            device = self.embed_tokens.weight.device
        if dtype is None:
            dtype = self.embed_tokens.weight.dtype
        for block in self.layers:
            block.self_attn.setup_cache(max_batch_size, device=device, dtype=dtype)

    def reset_caches(self) -> None:
        """Zero every layer's cache without reallocating."""
        for block in self.layers:
            block.self_attn.reset_cache()

    def free_caches(self) -> None:
        """Release the cache memory."""
        for block in self.layers:
            block.self_attn.free_cache()

    @property
    def has_caches(self) -> bool:
        return self.layers[0].self_attn.cache_k is not None

    # --- benchmarking ---------------------------------------------------------

    def set_attention_impl(self, impl: str) -> None:
        """Switch every layer between the manual attention and PyTorch's SDPA.

        `"manual"` (the default) is the implementation this project is about --
        the softmax over an explicit `(B, H, T, S)` score matrix. `"sdpa"` swaps
        in `F.scaled_dot_product_attention`, which fuses the same math into one
        kernel and never materialises that matrix. It exists only so
        `scripts/benchmark.py` can quantify what the fusion buys; the numbers
        agree to floating-point noise.
        """
        if impl not in ("manual", "sdpa"):
            raise ValueError(f"impl must be 'manual' or 'sdpa', got {impl!r}")
        for block in self.layers:
            block.self_attn.use_sdpa = impl == "sdpa"

    # --- forward -------------------------------------------------------------

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens:    (B, T) int64 token ids.
            targets:   (B, T) int64 next-token labels, or None. When given, the
                       cross-entropy loss is returned alongside the logits.
            start_pos: absolute position of `tokens[:, 0]`. Non-zero only when
                       decoding with a cache.
            use_cache: read/write the preallocated KV caches.

        Returns:
            `logits` of shape (B, T, vocab_size), or `(logits, loss)` if
            `targets` was given.
        """
        B, T = tokens.shape
        if start_pos + T > self.config.max_seq_len:
            raise ValueError(
                f"sequence position {start_pos + T} exceeds max_seq_len "
                f"{self.config.max_seq_len}"
            )

        # (B, T) -> (B, T, D)
        x = self.embed_tokens(tokens)

        # RoPE slice for exactly the positions these tokens occupy.
        cos, sin = self.rotary(T, start_pos=start_pos)  # 2 x (T, Dh)

        # A single query token attends to every cached key, so no mask is needed
        # in the T==1 decode step -- skipping it saves building a (1,1,1,S)
        # tensor on every generated token.
        mask = None
        if T > 1:
            mask = build_causal_mask(
                T, start_pos=start_pos, device=tokens.device, dtype=x.dtype
            )  # (1, 1, T, S)

        for block in self.layers:
            x = block(x, cos, sin, mask=mask, start_pos=start_pos, use_cache=use_cache)

        x = self.norm(x)            # (B, T, D)
        logits = self.lm_head(x)    # (B, T, vocab_size)

        if targets is None:
            return logits

        # Flatten to (B*T, vocab) vs (B*T,). `ignore_index=-100` lets callers
        # mask out padding / prompt tokens.
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    # --- introspection -------------------------------------------------------

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Total parameter count.

        With `non_embedding=True` the token-embedding table is excluded, which is
        the number usually quoted when comparing model "sizes". Note that when
        embeddings are tied, `lm_head.weight` *is* the embedding table and is
        therefore counted once, not twice.
        """
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        if non_embedding:
            total -= self.embed_tokens.weight.numel()
        return total

    def extra_repr(self) -> str:
        return f"n_params={self.num_parameters():,}"
