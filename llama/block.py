"""One Llama transformer block: pre-norm attention + pre-norm SwiGLU MLP.

    h = x + attn(attn_norm(x))
    y = h + mlp(mlp_norm(h))

Pre-norm vs post-norm
---------------------
The original Transformer was *post*-norm: `x = norm(x + sublayer(x))`. Every
modern LLM including Llama is *pre*-norm: `x = x + sublayer(norm(x))`.

The difference is what happens to the residual stream. In pre-norm there is a
completely unnormalised path from the embedding to the final norm -- every
sublayer only *adds* to it, and nothing rescales it in between. Gradients flow
from the loss to layer 0 along that path without passing through a single
normalisation Jacobian, so deep stacks train stably without a learning-rate
warmup that has to be tuned per depth. Post-norm networks at 32+ layers
typically need careful warmup and often still diverge.

The cost is that the residual stream's magnitude grows roughly with the number
of layers (each block adds variance), which is exactly why a *final* RMSNorm is
required before the output projection -- see `llama/model.py`.

Note both norms are inside the residual branch: the thing added back is
`attn(attn_norm(x))`, not `attn_norm(...)` applied to the sum. Getting this
inverted is a common from-scratch bug that still trains, just worse.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import Attention
from .config import LlamaConfig
from .mlp import MLP
from .rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    """A single pre-norm transformer block.

    Submodule names match Hugging Face's `LlamaDecoderLayer` exactly
    (`self_attn`, `mlp`, `input_layernorm`, `post_attention_layernorm`) so the
    weight mapping in `llama/convert_hf.py` stays a near-identity rename.
    """

    def __init__(self, config: LlamaConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        # Normalises the input to attention.
        self.input_layernorm = RMSNorm(config.dim, eps=config.norm_eps)
        # Normalises the input to the MLP (i.e. the post-attention residual).
        self.post_attention_layernorm = RMSNorm(config.dim, eps=config.norm_eps)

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
            x:         (B, T, D) residual stream.
            cos, sin:  (T, Dh) RoPE tables for positions [start_pos, start_pos+T).
            mask:      (1, 1, T, S) additive causal mask, or None.
            start_pos: absolute position of the first token in `x`.
            use_cache: read/write the attention KV cache.

        Returns:
            (B, T, D)
        """
        # --- attention sublayer ---
        # (B, T, D) -> norm -> (B, T, D) -> attn -> (B, T, D), added back to x
        h = x + self.self_attn(
            self.input_layernorm(x),
            cos,
            sin,
            mask=mask,
            start_pos=start_pos,
            use_cache=use_cache,
        )
        # --- feed-forward sublayer ---
        # (B, T, D) -> norm -> (B, T, D) -> mlp -> (B, T, D), added back to h
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out  # (B, T, D)
