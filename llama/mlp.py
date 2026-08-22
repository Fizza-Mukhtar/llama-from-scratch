"""SwiGLU feed-forward network (Shazeer 2020, "GLU Variants Improve Transformer").

The math
--------
A vanilla transformer MLP is two matrices with a pointwise nonlinearity between:

    FFN(x) = W_down @ relu(W_up @ x)

SwiGLU replaces this with a *gated* form using three matrices:

    SwiGLU(x) = W_down @ ( silu(W_gate @ x)  *  (W_up @ x) )

where `*` is elementwise and `silu(z) = z * sigmoid(z)` (also called Swish).
In this file's naming, matching Hugging Face:

    gate_proj = W_gate : (D)   -> (F)
    up_proj   = W_up   : (D)   -> (F)
    down_proj = W_down : (F)   -> (D)

with `F = hidden_dim`. No biases, as everywhere else in Llama.

Why gated activations help
--------------------------
The key structural change is that the network computes a *data-dependent
multiplicative* interaction rather than only additive mixing followed by a fixed
nonlinearity. Two ways to see why that is useful:

1. **Learned per-channel gating.** `silu(gate(x))` produces one multiplier per
   hidden channel, and `up(x)` produces the value being gated. The layer can
   therefore learn "let channel 37 through only when this other linear feature is
   active" -- a soft, input-conditioned routing decision. A ReLU MLP can only
   apply a *fixed* threshold at zero; it cannot let one feature modulate another.
2. **Multiplicative expressivity.** The output is quadratic in `x` (before
   `down_proj`), so a single layer can represent products of features that a
   ReLU MLP would need extra depth to approximate.

`silu` rather than `relu` for the gate: it is smooth and non-monotonic near zero,
gives non-zero gradient for negative inputs (no dying-unit problem), and lets the
gate output small *negative* multipliers, which strictly increases what the layer
can express. Shazeer's own honest summary of why GLU variants win is that they
just work better empirically -- "we offer no explanation as to why" -- but they
have since been adopted by Llama, PaLM, Mistral, Qwen and Gemma alike.

The cost, and the 2/3 factor
----------------------------
Three matrices instead of two means 1.5x the parameters and FLOPs at the same
width. Llama compensates by shrinking the inner width to 2/3 of `4 * dim`, so
the block's parameter count is roughly unchanged versus a vanilla MLP and the
comparison is apples to apples. That arithmetic lives in
`llama.config._compute_hidden_dim` (7B: 16384 -> 10922 -> rounded to 11008).

Fusing note (relevant to inference engines): `gate_proj` and `up_proj` read the
same input and can be concatenated into one `(D) -> (2F)` matmul, which is what
most fast kernels do. We keep them separate because HF's checkpoints store them
separately and readability wins here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LlamaConfig


class MLP(nn.Module):
    """The SwiGLU feed-forward block.

    Shapes:
        input : (B, T, D)
        hidden: (B, T, F)   -- F = config.hidden_dim
        output: (B, T, D)
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.dim = config.dim
        self.hidden_dim = config.hidden_dim

        self.gate_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate: (B, T, D) -> (B, T, F), then silu -> the multiplier
        # up:   (B, T, D) -> (B, T, F), the value being gated
        # product is elementwise in (B, T, F), then projected back to (B, T, D)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden_dim={self.hidden_dim}"
