"""A readable, from-scratch implementation of the Llama 2 / Llama 3 architecture.

Pure PyTorch: no `transformers`, no `flash-attn`, no `xformers`, and no
`scaled_dot_product_attention` in the main path -- the attention is written out.

Typical use:

    from llama import Llama, LlamaConfig, tiny

    model = Llama(tiny())
    logits = model(torch.randint(0, 256, (1, 16)))
"""

from .attention import Attention, build_causal_mask, repeat_kv
from .block import TransformerBlock
from .config import LlamaConfig, llama2_7b, llama3_8b, tiny
from .mlp import MLP
from .model import Llama
from .rmsnorm import RMSNorm
from .rope import RotaryEmbedding, apply_rotary, precompute_rope_tables, rotate_half

__version__ = "0.1.0"

__all__ = [
    "Attention",
    "Llama",
    "LlamaConfig",
    "MLP",
    "RMSNorm",
    "RotaryEmbedding",
    "TransformerBlock",
    "apply_rotary",
    "build_causal_mask",
    "llama2_7b",
    "llama3_8b",
    "precompute_rope_tables",
    "repeat_kv",
    "rotate_half",
    "tiny",
]
