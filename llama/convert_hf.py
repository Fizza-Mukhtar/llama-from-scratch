"""Load Hugging Face Llama weights into this implementation.

The name mapping
----------------
HF's `LlamaForCausalLM` wraps everything except the head in a `model.` submodule.
We flatten that away, so the mapping is a pure prefix rename -- every leaf name
below it is already identical, because `block.py` and `model.py` deliberately
copied HF's submodule names:

    model.embed_tokens.weight                          -> embed_tokens.weight
    model.layers.<i>.self_attn.{q,k,v,o}_proj.weight   -> layers.<i>.self_attn...
    model.layers.<i>.mlp.{gate,up,down}_proj.weight    -> layers.<i>.mlp...
    model.layers.<i>.input_layernorm.weight            -> layers.<i>.input_layernorm...
    model.layers.<i>.post_attention_layernorm.weight   -> layers.<i>.post_attention...
    model.norm.weight                                  -> norm.weight
    lm_head.weight                                     -> lm_head.weight

There are no other differences: no transposes, no reshapes, no dtype games.

===========================================================================
The q/k permutation -- and why this loader does NOT need it
===========================================================================
This is the part that trips everyone up, so it is worth being precise.

There are two RoPE channel-pairing conventions (see `llama/rope.py`):

  * **interleaved**: pair channel `2i` with `2i+1`. Used by Meta's original
    `llama` repo and by the raw `consolidated.*.pth` checkpoints they ship.
  * **rotate-half**: pair channel `i` with `i + Dh/2`. Used by Hugging Face.

They compute the same set of 2-D rotations, just on differently-arranged
channels. So a weight matrix trained under one convention produces garbage under
the other -- *unless* you permute the rows of `q_proj` and `k_proj` to move each
channel to where the other convention expects it.

HF's `convert_llama_weights_to_hf.py` does exactly this when converting Meta's
checkpoints, with this function:

    def permute(w, n_heads, dim1, dim2):
        return w.view(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2)

Read it as: within each head, rows are `[a0, b0, a1, b1, ...]` (interleaved
pairs); de-interleave them to `[a0, a1, ..., b0, b1, ...]` so that row `i` and
row `i + Dh/2` become partners. That is the interleaved -> rotate-half
permutation, applied to `q_proj` and `k_proj` only. `v_proj` and `o_proj` are
untouched, because RoPE is never applied to V and `o_proj` acts after the heads
are merged.

**We implement rotate-half, the same convention as HF. So loading an HF
checkpoint requires no permutation at all -- a straight copy is correct.** The
permutation would only be needed if:

  * you loaded a raw Meta `.pth` checkpoint (apply `permute_meta_to_hf`), or
  * you had implemented interleaved RoPE and wanted to load HF weights (apply
    `permute_hf_to_meta`), or
  * you wanted to export these weights back out to Meta's format.

Both directions are provided below and exercised in `tests/test_hf_parity.py`,
which proves the equivalence numerically rather than just asserting it. Note the
permutation depends on `n_heads` for `q_proj` but on `n_kv_heads` for `k_proj` --
under GQA those differ, and using the wrong one is a subtle way to corrupt only
the keys.

Not supported
-------------
`rope_scaling` (Llama 3.1+ long-context frequency rescaling) is detected and
rejected rather than silently ignored -- loading such a checkpoint without it
would produce a model that looks fine on short prompts and degrades on long ones.
"""

from __future__ import annotations

from typing import Any

import torch

from .config import LlamaConfig
from .model import Llama

_HF_PREFIX = "model."


# ---------------------------------------------------------------------------
# the permutation (not needed for HF -> us, provided for completeness)
# ---------------------------------------------------------------------------


def permute_meta_to_hf(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Interleaved-pair layout -> rotate-half layout.

    Within each head, row `2i + j` moves to row `j * (head_dim / 2) + i`.
    This is HF's `permute()` from `convert_llama_weights_to_hf.py`.

    Args:
        w: `(n_heads * head_dim, in_dim)` -- a `q_proj` or `k_proj` weight. Pass
            `n_heads = config.n_heads` for q and `config.n_kv_heads` for k.

    Returns:
        Same shape, rows rearranged.
    """
    out_dim, in_dim = w.shape
    if out_dim != n_heads * head_dim:
        raise ValueError(
            f"weight rows {out_dim} != n_heads * head_dim = {n_heads * head_dim}"
        )
    return (
        w.view(n_heads, head_dim // 2, 2, in_dim)  # (H, Dh/2, 2, in)  pairs are adjacent
        .transpose(1, 2)                           # (H, 2, Dh/2, in)  halves split
        .reshape(out_dim, in_dim)
    )


def permute_hf_to_meta(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Rotate-half layout -> interleaved-pair layout. Inverse of the above."""
    out_dim, in_dim = w.shape
    if out_dim != n_heads * head_dim:
        raise ValueError(
            f"weight rows {out_dim} != n_heads * head_dim = {n_heads * head_dim}"
        )
    return (
        w.view(n_heads, 2, head_dim // 2, in_dim)  # (H, 2, Dh/2, in)
        .transpose(1, 2)                           # (H, Dh/2, 2, in)
        .reshape(out_dim, in_dim)
    )


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def config_from_hf(hf_config: Any, **overrides) -> LlamaConfig:
    """Build a `LlamaConfig` from a Hugging Face `LlamaConfig`.

    `max_seq_len` comes from `max_position_embeddings`, which for the 8B models
    is 8192. Override it downwards if you want a smaller KV cache.
    """
    # transformers >= 5 always populates `rope_scaling`, using
    # {"rope_type": "default", ...} to mean "plain RoPE". Only a genuinely
    # non-default rope_type (llama3, linear, dynamic, yarn, ...) is unsupported.
    rope_scaling = getattr(hf_config, "rope_scaling", None) or {}
    rope_type = rope_scaling.get("rope_type") or rope_scaling.get("type") or "default"
    if rope_type != "default":
        raise NotImplementedError(
            f"this checkpoint uses rope_scaling={rope_scaling!r} (rope_type="
            f"{rope_type!r}, e.g. Llama 3.1+ long-context rescaling), which is not "
            "implemented here. Loading it without the rescaling would silently "
            "degrade long-context quality."
        )

    n_heads = hf_config.num_attention_heads
    kwargs = dict(
        vocab_size=hf_config.vocab_size,
        dim=hf_config.hidden_size,
        n_layers=hf_config.num_hidden_layers,
        n_heads=n_heads,
        n_kv_heads=getattr(hf_config, "num_key_value_heads", None) or n_heads,
        # Newer HF configs carry head_dim explicitly; older ones imply it.
        head_dim=getattr(hf_config, "head_dim", None) or hf_config.hidden_size // n_heads,
        max_seq_len=hf_config.max_position_embeddings,
        # transformers 5 moved rope_theta inside rope_scaling; older ones keep it
        # at the top level. Prefer the top-level value when present.
        rope_theta=float(
            getattr(hf_config, "rope_theta", None)
            or rope_scaling.get("rope_theta")
            or 10_000.0
        ),
        norm_eps=float(hf_config.rms_norm_eps),
        hidden_dim=hf_config.intermediate_size,
        tie_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
    )
    kwargs.update(overrides)
    return LlamaConfig(**kwargs)


# ---------------------------------------------------------------------------
# state dict
# ---------------------------------------------------------------------------


def remap_hf_state_dict(
    hf_state_dict: dict[str, torch.Tensor],
    config: LlamaConfig,
    from_meta_layout: bool = False,
) -> dict[str, torch.Tensor]:
    """Rename HF keys onto this model's keys.

    Args:
        hf_state_dict: an HF `LlamaForCausalLM` state dict.
        config: the matching `LlamaConfig` (used for shape checks and, if
            `from_meta_layout`, for the q/k permutation).
        from_meta_layout: set True only if the tensors came from a raw Meta
            checkpoint (interleaved RoPE layout) rather than from HF. For an HF
            checkpoint this must stay False -- see the module docstring.

    Returns:
        A state dict keyed for `Llama`.
    """
    out: dict[str, torch.Tensor] = {}
    skipped: list[str] = []

    for key, tensor in hf_state_dict.items():
        # HF stores the inverse frequencies as a (persistent, in old versions)
        # buffer. Ours are recomputed from rope_theta, so drop them.
        if key.endswith("rotary_emb.inv_freq"):
            skipped.append(key)
            continue

        new_key = key[len(_HF_PREFIX):] if key.startswith(_HF_PREFIX) else key

        if from_meta_layout and new_key.endswith("self_attn.q_proj.weight"):
            tensor = permute_meta_to_hf(tensor, config.n_heads, config.head_dim)
        elif from_meta_layout and new_key.endswith("self_attn.k_proj.weight"):
            # n_kv_heads, not n_heads -- k_proj is narrow under GQA.
            tensor = permute_meta_to_hf(tensor, config.n_kv_heads, config.head_dim)

        out[new_key] = tensor

    # HF omits lm_head.weight entirely when tie_word_embeddings is set.
    if "lm_head.weight" not in out and "embed_tokens.weight" in out:
        if not config.tie_embeddings:
            raise ValueError(
                "checkpoint has no lm_head.weight (weights are tied) but the "
                "config says tie_embeddings=False"
            )
        out["lm_head.weight"] = out["embed_tokens.weight"]

    if skipped:
        print(f"[convert_hf] dropped {len(skipped)} derived buffer(s): {skipped[:3]}...")
    return out


def load_hf_weights(
    model: Llama,
    hf_state_dict: dict[str, torch.Tensor],
    from_meta_layout: bool = False,
    strict: bool = True,
) -> Llama:
    """Copy an HF state dict into `model` in place.

    Raises on any missing or unexpected key when `strict=True`, which is what you
    want: a silently-skipped `q_proj` is the kind of bug that produces a model
    that runs, generates plausible-looking tokens, and is simply wrong.
    """
    remapped = remap_hf_state_dict(hf_state_dict, model.config, from_meta_layout)

    # Shape check with a readable message before torch's generic one.
    own = model.state_dict()
    for key, tensor in remapped.items():
        if key in own and tuple(own[key].shape) != tuple(tensor.shape):
            raise ValueError(
                f"shape mismatch for {key}: model has {tuple(own[key].shape)}, "
                f"checkpoint has {tuple(tensor.shape)}"
            )

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    # Tied lm_head is legitimately absent from our own state_dict listing.
    missing = [k for k in missing if k != "lm_head.weight" or not model.config.tie_embeddings]
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"state dict mismatch.\n  missing: {missing}\n  unexpected: {unexpected}"
        )
    if model.config.tie_embeddings:
        # load_state_dict may have replaced the tied tensor's storage; re-tie.
        model.lm_head.weight = model.embed_tokens.weight
    return model


# ---------------------------------------------------------------------------
# convenience
# ---------------------------------------------------------------------------


def from_hf(
    model_id: str,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    **config_overrides,
) -> Llama:
    """Build a `Llama` from a Hugging Face model id or local path.

    `transformers` is imported lazily and only here -- the model itself never
    depends on it. Install it with `pip install -e ".[hf]"`.

    Example:
        model = from_hf("TinyLlama/TinyLlama-1.1B-Chat-v1.0", dtype=torch.bfloat16)
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "loading HF checkpoints needs `transformers`: pip install -e '.[hf]'"
        ) from exc

    hf_config = AutoConfig.from_pretrained(model_id)
    config = config_from_hf(hf_config, **config_overrides)

    hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model = Llama(config).to(device=device, dtype=dtype)
    load_hf_weights(model, hf_model.state_dict())
    del hf_model
    return model.eval()
