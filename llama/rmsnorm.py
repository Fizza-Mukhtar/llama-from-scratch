"""Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

The math
--------
For one token's activation vector `x` of width `D`:

    rms(x) = sqrt( (1 / D) * sum_i x_i^2  +  eps )
    y      = (x / rms(x)) * g

where `g` is a learned per-channel gain of shape `(D,)`, initialised to ones.
There is **no** mean subtraction and **no** learned bias.

Contrast with LayerNorm:

    LayerNorm: y = (x - mean(x)) / sqrt(var(x) + eps) * g + b
    RMSNorm:   y =  x            / sqrt(mean(x^2) + eps) * g

Why Llama uses RMSNorm instead of LayerNorm
-------------------------------------------
1. Cheaper. LayerNorm needs two passes over the feature dimension (one for the
   mean, one for the variance around that mean) plus a subtraction and a bias
   add. RMSNorm needs a single sum of squares. At Llama scale the norm layers
   are memory-bandwidth bound, not FLOP bound, and dropping a pass over the
   activations is a real end-to-end win.
2. The re-centering was doing nothing useful. The RMSNorm paper's finding is
   that the benefit of LayerNorm comes almost entirely from *re-scaling*
   (dividing by a magnitude), not from *re-centering* (subtracting the mean).
   Removing the mean subtraction costs no quality.
3. Bias terms are dropped everywhere in Llama (no bias in any `nn.Linear`
   either), which is one fewer thing to shard in tensor parallelism and one
   fewer source of numerical drift.

Why the float32 upcast
----------------------
`x.pow(2)` is the dangerous step. In bfloat16 the max finite value is ~3.4e38
but the mantissa is only 8 bits, and in float16 the max is 65504 -- squaring
activations of magnitude ~300 already overflows fp16. Even without overflow,
summing `D` squared values in low precision accumulates large relative error,
and the result feeds an `rsqrt` that then scales *every* channel. So we compute
the statistic in float32 and cast the normalised tensor back to the input dtype
before applying the gain. This matches Meta's reference implementation and HF's
`LlamaRMSNorm`; getting it wrong is a classic source of "my from-scratch model
diverges from HF in bf16" bugs.

Note the ordering: `_norm(x.float()).type_as(x) * self.weight`. The cast back
happens *before* the multiply by `weight`, so the gain is applied in the input
dtype -- exactly what HF does, which matters for bit-comparable parity.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm over the last dimension.

    Args:
        dim: width of the normalised (last) dimension, `D`.
        eps: added inside the square root for numerical stability.

    Shapes:
        input : (..., D)   -- typically (B, T, D)
        output: (..., D)   -- same shape and dtype as the input
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        # Learned gain `g`, one scalar per channel. Initialised to ones so the
        # layer starts as a pure normalisation (identity gain).
        self.weight = nn.Parameter(torch.ones(dim))  # (D,)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """x / sqrt(mean(x^2) + eps), computed in whatever dtype `x` arrives in."""
        # x.pow(2)               -> (..., D)
        # .mean(-1, keepdim=True)-> (..., 1)   one scalar per token
        # rsqrt                  -> (..., 1)   1 / rms
        # x * that               -> (..., D)   broadcast back over channels
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (..., D) -> float32 -> normalise -> back to input dtype -> scale by gain
        output = self._norm(x.float()).type_as(x)  # (..., D)
        return output * self.weight                # (..., D) * (D,) broadcast

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"
