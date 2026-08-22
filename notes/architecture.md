# Architecture notes

My working notes on each component: what it computes, why Llama does it that way,
and what I had to get right to make it match Hugging Face.

Shape vocabulary used everywhere:

| symbol | meaning | llama3-8b |
|---|---|---|
| `B` | batch size | — |
| `T` | tokens in this forward pass | — |
| `S` | total keys attended over (`start_pos + T`) | — |
| `D` | model width, `dim` | 4096 |
| `H` | query heads, `n_heads` | 32 |
| `Hk` | key/value heads, `n_kv_heads` | 8 |
| `Dh` | head width, `head_dim` | 128 |
| `F` | MLP inner width, `hidden_dim` | 14336 |

---

## 1. Config (`llama/config.py`)

Nothing downstream contains a literal number. Three fields are derived rather
than stored:

- `n_kv_heads = None` → `n_heads` (i.e. plain MHA)
- `head_dim = None` → `dim // n_heads`
- `hidden_dim = None` → the Llama FFN formula

The FFN formula is the interesting one:

```python
hidden = 4 * dim                    # what a vanilla transformer MLP would use
hidden = int(2 * hidden / 3)        # SwiGLU uses 3 matrices, not 2 -> shrink
if ffn_dim_multiplier: hidden = int(ffn_dim_multiplier * hidden)
hidden = multiple_of * ceil(hidden / multiple_of)
```

The 2/3 exists so that a SwiGLU block costs about the same as the ReLU block it
replaces: `3 * (2/3 * 4D) * D == 2 * (4D) * D`. The round-up keeps the matmul
shapes tensor-core friendly.

This reproduces the published widths exactly, which is how I know it's right:

| model | 4·dim | ×2/3 | ×mult | rounded | published |
|---|---|---|---|---|---|
| Llama 2 7B | 16384 | 10922 | — | **11008** (mult 256) | 11008 |
| Llama 3 8B | 16384 | 10922 | ×1.3 → 14198 | **14336** (mult 1024) | 14336 |

Two validations that catch real mistakes early: `n_heads % n_kv_heads == 0`
(every KV head must serve an equal-sized group) and `head_dim` even (RoPE
rotates in pairs).

---

## 2. RMSNorm (`llama/rmsnorm.py`)

```
rms(x) = sqrt( mean(x_i^2) + eps )
y      = x / rms(x) * g
```

versus LayerNorm's `y = (x - mean) / sqrt(var + eps) * g + b`.

**Why Llama dropped the mean subtraction.** The RMSNorm paper's finding is that
the benefit of LayerNorm comes from *re-scaling* (dividing by a magnitude), not
*re-centering* (subtracting the mean). Removing the mean pass costs no quality
and saves a full pass over the feature dimension. Norm layers at Llama scale are
memory-bandwidth bound, so that's a real end-to-end win. The bias goes too —
Llama has no bias anywhere, which is one fewer tensor to shard under tensor
parallelism.

**The float32 upcast is not optional.** `x.pow(2)` is the dangerous step:
float16 tops out at 65504, so an activation of 300 squares to `inf`, the sum
becomes `inf`, `rsqrt(inf)` is 0, and the layer silently emits zeros. Even
without overflow, accumulating `D` squared values in bf16 (8 mantissa bits)
gives a bad statistic that then rescales *every* channel.

**Op order matters for parity.** We do
`_norm(x.float()).type_as(x) * self.weight` — the cast back happens *before* the
gain multiply. That's what HF does, and it's why our output is bit-identical to
`LlamaRMSNorm` in both fp32 and bf16 (verified: max diff 0.0).

Scale invariance is the defining property: `norm(x) == norm(7x)`. The learned
gain still matters because it's *per-channel* — normalisation removes the
vector's overall magnitude, and `g` lets the model re-weight individual channels
before the next matmul.

---

## 3. RoPE (`llama/rope.py`)

Split each head into `Dh/2` 2-D pairs. Pair `i` gets frequency
`inv_freq[i] = theta^(-2i/Dh)`. A token at position `p` has pair `i` rotated by
angle `p * inv_freq[i]`.

**Why it encodes *relative* position.** With `R(a)` the 2-D rotation:

```
<q_m, k_n> = (R(mw)q) · (R(nw)k) = q^T R(mw)^T R(nw) k = q^T R((n-m)w) k
```

because rotations are orthogonal, so `R(a)^T R(b) = R(b-a)`. The score depends
only on `n - m`. Relative position falls out of an absolute-position operation,
with zero learned parameters and nothing added to the residual stream. My test
`test_dot_product_depends_only_on_relative_offset` shifts both positions by the
same amount and checks the score is unchanged.

**theta controls wavelength.** Pair 0 rotates once per ~2π tokens; the last pair
once per ~2π·theta tokens. Low pairs = fine local offsets, high pairs = coarse
long-range. Llama 3 raising theta 10k → 500k stretches every wavelength, which
is what lets it address 8k context without the fast pairs wrapping and aliasing.

### rotate-half vs interleaved — the thing I had to get straight

Two conventions for *which channels form a pair*:

| convention | pairs | used by |
|---|---|---|
| interleaved | `(0,1), (2,3), ...` | Meta's `llama` repo, raw `.pth` checkpoints |
| rotate-half | `(i, i+Dh/2)` | Hugging Face — **and this repo** |

They compute the same rotations on differently-arranged channels, so they are
**identical up to a fixed permutation of the head_dim axis**. I picked
rotate-half because it means HF weights load with no permutation at all, and
because it's two slices and a concat instead of a complex-tensor round trip.

**`start_pos` is what makes RoPE work with a KV cache.** During decoding we feed
one token that actually sits at absolute position `start_pos`. It must be
rotated by `start_pos` angles, not by 0. Get this wrong and the model generates
fine through the prompt and then degenerates token by token — which is a nasty
bug because it *looks* like a sampling problem.

Tables are float32 and non-persistent buffers (recomputable from `rope_theta`,
so they don't belong in a checkpoint and don't trip HF loading).

---

## 4. Grouped-Query Attention (`llama/attention.py`)

### MHA vs MQA vs GQA

The KV cache costs `2 · n_layers · B · T · Hk · Dh · bytes`. For Llama 2 7B in
bf16 at 4096 tokens that's **2.0 GB for one sequence**. Decoding is
memory-bandwidth bound — every new token streams the whole cache through the
ALUs — so cache size, not FLOPs, caps batch size and tokens/sec.

| | KV heads | 7B cache @4k bf16 | quality |
|---|---|---|---|
| MHA | `Hk = H` (32) | 2.0 GB | baseline |
| MQA | `Hk = 1` | 64 MB | measurably worse, less stable |
| GQA | `1 < Hk < H` (8) | 512 MB | ≈ MHA |

GQA buys back most of MQA's bandwidth win while keeping almost all of MHA's
quality, and it's tunable rather than all-or-nothing. `Hk == H` recovers MHA
exactly and `Hk == 1` recovers MQA exactly, so one module covers all three — I
test both endpoints.

### repeat_interleave vs expand

`repeat_interleave` materialises an `H`-head copy. `expand` is a zero-copy
stride trick and the `reshape` forces one contiguous copy — same numbers, and
it's what HF and Meta both ship (also composes better with `torch.compile`).

**The ordering is the part that actually matters.** KV head `h` must serve query
heads `h·n_rep … h·n_rep+n_rep−1` (interleaved). Using `repeat`/`tile` instead
gives the tiled order — same shape, model still runs, silently pairs every query
head with the wrong KV head. I pinned this with an explicit test because it's
the single easiest way to get GQA wrong.

### The KV cache

Preallocated `(B_max, max_seq_len, Hk, Dh)` per layer, written in place at
`start_pos`. Preallocating rather than `torch.cat`-ing a growing tensor means no
reallocation per token and a fixed, predictable footprint. Non-persistent
buffers, so checkpoints stay clean.

Cache flow per call: write `[start_pos, start_pos+T)`, then attend over
`[0, start_pos+T)`.

### Mask

Query `i` sits at absolute position `start_pos + i`; keys run `0 … start_pos+T−1`;
allowed iff `j <= start_pos + i`. Built with `finfo(dtype).min` rather than
`-inf` (matches HF, and stays safe if ever combined with a padding mask that
could produce an all-masked row).

When `T == 1` the mask is all zeros — a single new token legitimately attends to
everything cached — so the model skips building it during decode.

Softmax is computed in float32 and cast back: the exponential is the least
forgiving op in the block.

---

## 5. SwiGLU MLP (`llama/mlp.py`)

```
SwiGLU(x) = down( silu(gate(x)) * up(x) )        silu(z) = z·sigmoid(z)
```

**Why gating helps.** The structural change is a *data-dependent multiplicative*
interaction, not just additive mixing plus a fixed nonlinearity.
`silu(gate(x))` produces one multiplier per hidden channel and `up(x)` produces
the value being gated, so the layer can learn "let channel 37 through only when
this other linear feature is active". A ReLU MLP can only apply a fixed threshold
at zero; it can't let one feature modulate another. The output is also quadratic
in `x`, so one layer can represent feature products that a ReLU MLP would need
extra depth to approximate.

`silu` over `relu` for the gate: smooth, non-zero gradient for negatives (no
dying units), and it can produce small *negative* multipliers, which strictly
increases expressivity. Shazeer's own summary of why GLU variants win is that
they just do, empirically — but Llama, PaLM, Mistral, Qwen and Gemma all adopted
them.

Cost: three matrices instead of two, compensated by the 2/3 width factor above.

(Inference engines fuse `gate_proj` and `up_proj` into one `D → 2F` matmul since
they read the same input. I kept them separate to match HF's checkpoint layout.)

---

## 6. Transformer block (`llama/block.py`)

```
h = x + attn(attn_norm(x))
y = h + mlp(mlp_norm(h))
```

**Pre-norm vs post-norm.** The original Transformer was post-norm
(`norm(x + sublayer(x))`); every modern LLM is pre-norm. The difference is that
pre-norm leaves a completely unnormalised path from embedding to final norm —
sublayers only *add* to it. Gradients reach layer 0 without passing through a
single normalisation Jacobian, so deep stacks train stably without depth-tuned
warmup. Post-norm at 32+ layers typically needs careful warmup and often still
diverges.

The cost: the residual stream's magnitude grows with depth, which is exactly why
a final RMSNorm is mandatory.

Both norms live *inside* the residual branch. Writing
`norm(x + attn(x))` instead still trains — just worse. Classic silent bug.

Submodule names (`self_attn`, `mlp`, `input_layernorm`,
`post_attention_layernorm`) deliberately match HF's `LlamaDecoderLayer`.

---

## 7. Model (`llama/model.py`)

```
tokens (B,T) → embed → blocks → final RMSNorm → lm_head → logits (B,T,V)
```

- **No positional embedding is added to the token embeddings.** Position enters
  only through RoPE, inside attention, on q and k.
- **Final RMSNorm isn't optional** — see pre-norm above.
- RoPE tables and the mask are built once per forward and shared by all layers.
- **Weight tying** makes `lm_head.weight` literally the same tensor object as
  `embed_tokens.weight`. Llama 2 7B / Llama 3 8B don't tie; small models
  (Llama 3.2 1B, my `tiny`) do, because the embedding table would otherwise
  dominate.

**Init.** Everything is `normal(0, 0.02)`, except the two projections that write
*into* the residual stream — `o_proj` and `down_proj` — scaled by
`1/sqrt(2·n_layers)`. Each block adds two contributions, so after `n_layers`
blocks the stream has `2·n_layers` independent additions and its variance grows
linearly with depth. Scaling those projections keeps output variance O(1)
regardless of depth. This is the GPT-2 scheme.

Sanity check on the config arithmetic: my parameter formula gives **6.74B** for
llama2-7b and **8.03B** for llama3-8b, matching the published sizes.

---

## 8. Generation (`llama/generate.py`)

Without a cache, generating token `n` re-runs the whole length-`n` prefix →
`O(N²)`. With a cache, each token is one length-1 forward → `O(N)`. The
attention matmul at step `n` is `(1,Dh)×(Dh,n)` instead of `(n,Dh)×(Dh,n)`.

I kept a `use_cache=False` path purely so the tests can assert both produce
identical tokens — if they diverge, `start_pos` or the cache indexing is wrong.

**Filter order:** `logits → temperature → top-k → top-p → softmax → multinomial`.
Temperature first because it changes the *shape* of the distribution the
truncation filters then measure; applying top-p first would compute the nucleus
from the untempered distribution.

**top-k vs top-p.** top-k is fixed-size: always `k` candidates whether the model
is certain or not. top-p is adaptive — when the model is confident one or two
tokens cover `p` and the nucleus is tiny; when unsure it widens automatically.
That's why top-p generally reads better at the same nominal diversity.

**The top-p off-by-one.** The mask must be
`cumulative_before_this_token > p`, i.e. subtract the token's own probability
from the inclusive cumsum. Otherwise a token with probability 0.99 gets dropped
at `p=0.9` and the row is empty. I test that a very small `p` still leaves
exactly one token alive.

---

## 9. HF weight loading (`llama/convert_hf.py`)

Because I copied HF's submodule names, the mapping is a **pure prefix rename** —
strip `model.`. No transposes, no reshapes.

### The q/k permutation

HF's `convert_llama_weights_to_hf.py` permutes `q_proj` and `k_proj` rows when
converting Meta checkpoints:

```python
w.view(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2)
```

Read it as: within each head, rows are `[a0,b0,a1,b1,…]` (interleaved pairs);
de-interleave to `[a0,a1,…,b0,b1,…]` so row `i` and row `i+Dh/2` become
partners. That is precisely the interleaved → rotate-half permutation.

**Because I implemented rotate-half, loading HF weights needs no permutation.**
I initially assumed I'd need one. The permutation is only needed to:

- load a raw Meta `.pth` (`permute_meta_to_hf`),
- load HF weights into an *interleaved* implementation (`permute_hf_to_meta`),
- export back to Meta format.

Both directions are implemented and `from_meta_layout=True` applies them. Two
details: `v_proj` and `o_proj` are never permuted (RoPE never touches V, and
`o_proj` acts after heads are merged), and `q_proj` uses `n_heads` while
`k_proj` uses `n_kv_heads` — under GQA those differ, and using the wrong count
corrupts only the keys.

Rather than assert the equivalence, I proved it numerically in
`test_hf_parity.py`: I wrote an interleaved RoPE in the test file and showed
`interleaved(W·x) == unpermute(rotate_half(permute(W)·x))`, and separately that
the attention scores `q·k` are identical under either convention.

`rope_scaling` (Llama 3.1+) is rejected rather than ignored — loading such a
checkpoint without it looks fine on short prompts and degrades on long ones.
Note transformers ≥5 always populates `rope_scaling` with `{"rope_type":
"default"}`, so the check has to test `rope_type`, not truthiness. I hit exactly
that bug.

---

## 10. Training (`scripts/train_tiny.py`)

Byte-level tokenizer: vocab is exactly 256, no tokenizer dependency, no vocab
file, no train/inference mismatch.

- **AdamW, decay on 2-D tensors only.** RMSNorm gains are 1-D and are excluded —
  decaying them pulls the gain toward zero, fighting the layer's purpose.
- **Cosine schedule with linear warmup.** Warmup exists because Adam's second
  moment is unreliable for the first few dozen steps; full-size steps then can
  knock the model somewhere it never recovers from.
- **Grad clipping by global norm** — insurance against one bad batch.

300 steps on CPU, ~39s: loss 5.56 → 1.93 (val 1.97, ≈2.85 bits/byte). The
samples pick up Shakespeare's speaker-name-colon-newline structure, which is the
cheapest visible sign the thing learned real structure rather than unigram
frequencies.

---

## Gotchas I hit

1. **`self.cache_k = None` in `__init__` then `register_buffer("cache_k", …)`
   later** → `KeyError: attribute 'cache_k' already exists`. PyTorch refuses to
   register a buffer over a plain attribute. Fix: register it as a `None` buffer
   up front and assign to it afterwards.
2. **`rope_scaling` truthiness.** transformers ≥5 always populates it; must
   check `rope_type != "default"`.
3. **The permutation I didn't need** — see §9. Worth understanding anyway,
   because it's the thing everyone asks about.
4. **`n_kv_heads` vs `n_heads` in the k_proj permutation.** Silent corruption of
   keys only.
5. **float32 in RMSNorm and in softmax.** Both are cheap and both prevent real
   bf16/fp16 failures.
6. **KV cache shape ordering.** I keep `(B, T, Hk, Dh)` through RoPE and the
   cache, and only transpose to `(B, H, T, Dh)` for the matmul. HF stores
   `(B, Hk, T, Dh)`. Neither is wrong; mixing them up mid-function is.
