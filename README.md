# llama-from-scratch

A from-scratch implementation of the Llama 2 / Llama 3 architecture in pure
PyTorch: RMSNorm, rotary embeddings, grouped-query attention with a preallocated
KV cache, SwiGLU, and cached sampling. No `transformers`, no `flash-attn`, no
`xformers`, and no `scaled_dot_product_attention` in the main path — attention is
written out as an explicit `softmax(QKᵀ/√d)V`. Each module documents the math it
implements and the shape of every tensor at each step, and where a design choice
has a real alternative, says which one Llama uses. 111 CPU tests run in ~20s,
including logit-level parity against Hugging Face's `LlamaForCausalLM`.

```bash
pip install -e ".[dev,hf]"
pytest                          # 111 passed in ~20s
python scripts/train_tiny.py    # 5.56 -> 1.93 loss in ~39s on CPU
```

---

## Architecture

```mermaid
flowchart TD
    tok["tokens (B, T)"] --> emb["embed_tokens<br/>(B, T, D)"]
    emb --> blk

    subgraph blk ["TransformerBlock x n_layers"]
        direction TB
        n1["input_layernorm<br/>RMSNorm"] --> att["self_attn<br/>GQA + RoPE + KV cache"]
        att --> r1(("+"))
        r1 --> n2["post_attention_layernorm<br/>RMSNorm"]
        n2 --> mlp["mlp<br/>SwiGLU"]
        mlp --> r2(("+"))
    end

    blk --> fn["norm<br/>final RMSNorm"]
    fn --> head["lm_head<br/>(B, T, vocab)"]
    head --> out["logits"]
```

The residual stream is the unbroken path down the right: each sublayer reads a
*normalised copy* and adds its output back, never rescaling the stream itself.

Shapes through one attention call (`B` batch, `T` new tokens, `S = start_pos + T`
total keys):

```
x            (B, T, D)
 ├─ q_proj → (B, T, H,  Dh) ──RoPE──┐
 ├─ k_proj → (B, T, Hk, Dh) ──RoPE──┤
 └─ v_proj → (B, T, Hk, Dh)         │
                                    │
   KV cache write at [start_pos, start_pos+T)
   KV cache read  at [0, start_pos+T)   →  k, v (B, S, Hk, Dh)
                                    │
   repeat_kv(n_rep = H // Hk)       →  k, v (B, S, H, Dh)
                                    │
   transpose                        →  q (B, H, T, Dh)  k,v (B, H, S, Dh)
   scores = q @ kᵀ · 1/√Dh          →  (B, H, T, S)
   + causal mask, softmax in fp32   →  (B, H, T, S)
   @ v                              →  (B, H, T, Dh)
   merge heads → o_proj             →  (B, T, D)
```

---

## Components

| # | Component | File | Formula | Why |
|---|---|---|---|---|
| 1 | `LlamaConfig` | [`llama/config.py`](llama/config.py) | `hidden = round_up(⅔·4D · mult)` | No magic numbers; derives 11008 / 14336 rather than hardcoding them |
| 2 | RMSNorm | [`llama/rmsnorm.py`](llama/rmsnorm.py) | `x / √(mean(x²)+ε) · g` | One pass instead of LayerNorm's two; re-centering was never what helped |
| 3 | RoPE | [`llama/rope.py`](llama/rope.py) | `x·cos + rotate_half(x)·sin`, `ωᵢ = θ^(−2i/Dh)` | Relative position for free: `⟨q_m,k_n⟩` depends only on `n−m` |
| 4 | GQA attention | [`llama/attention.py`](llama/attention.py) | `softmax(QKᵀ/√Dh + M)V`, `Hk` KV heads shared `n_rep` ways | Shrinks the KV cache `n_rep`× at ~MHA quality; decoding is bandwidth bound |
| 5 | SwiGLU MLP | [`llama/mlp.py`](llama/mlp.py) | `down(silu(gate(x)) ⊙ up(x))` | Data-dependent multiplicative gating: one feature can modulate another |
| 6 | Block | [`llama/block.py`](llama/block.py) | `x + attn(norm(x))`; `h + mlp(norm(h))` | Pre-norm leaves an unnormalised gradient path to layer 0 → stable at depth |
| 7 | Model | [`llama/model.py`](llama/model.py) | `embed → blocks → norm → lm_head` | Final norm is mandatory: pre-norm lets the stream grow with depth |
| 8 | Generation | [`llama/generate.py`](llama/generate.py) | `temp → top-k → top-p → softmax → multinomial` | Cache turns `O(N²)` decoding into `O(N)` |
| 9 | HF loader | [`llama/convert_hf.py`](llama/convert_hf.py) | strip `model.` prefix | Names match HF exactly, so loading is a rename — see the permutation note below |

Weight init: `normal(0, 0.02)`, with `o_proj` and `down_proj` scaled by
`1/√(2·n_layers)` so residual-stream variance stays O(1) regardless of depth.

---

## Usage

### Tests

```bash
pytest
```

111 passed, 1 skipped in ~20s, CPU only. The skipped one downloads a real
checkpoint; opt in with:

```bash
LLAMA_HF_PARITY_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0 pytest tests/test_hf_parity.py
```

What the interesting tests actually pin:

| Test | Property |
|---|---|
| `test_rope.py::test_dot_product_depends_only_on_relative_offset` | Shifting `q` and `k` by the same offset leaves `q·k` unchanged |
| `test_attention.py::test_kv_cache_matches_full_recompute` | Incremental decode == full recompute (atol 1e-5) |
| `test_attention.py::test_gqa_with_equal_heads_is_mha` | `n_kv_heads == n_heads` reduces to textbook MHA |
| `test_attention.py::test_repeat_kv_head_ordering_is_interleaved_not_tiled` | KV head `h` serves query heads `h·n_rep …`, not the tiled order |
| `test_generate.py::test_cached_generation_matches_uncached` | Same tokens with the cache on and off |
| `test_hf_parity.py::test_logits_match_hf` | Logits match HF within 1e-4 across GQA / MHA / MQA / tied / θ=500k |
| `test_hf_parity.py::test_interleaved_and_rotate_half_are_a_permutation_apart` | The two RoPE conventions really are one permutation apart |

### Train the tiny model

```bash
python scripts/train_tiny.py --steps 300
```

Downloads TinyShakespeare, tokenizes as raw UTF-8 bytes (vocab = 256, no
tokenizer dependency), and trains the `tiny` preset (771k params, 4 layers,
dim 128, GQA 4→2 heads) with AdamW, cosine LR + warmup, and grad clipping.

On a laptop CPU, 300 steps in ~39s:

```
step    0/300  loss 5.5643  lr 3.33e-05  |grad| 5.04   0.2s
step  150/300  loss 2.0790  lr 6.28e-04  |grad| 1.22  19.4s
step  299/300  loss 1.9329  lr 1.00e-04  |grad| 1.42  38.7s
           val loss 1.9723  (bits/byte 2.845)
```

Step 0 starts at 5.564 ≈ `ln(256) = 5.545`, i.e. a uniform guess over the byte
vocabulary — the expected starting point for a correctly initialised model.

```
KING RICHARD III:
Ay me I whach the of him, your lords as thy cland
The whe have yound some our thee and bece:
```

Not good English — it's 771k parameters and 300 steps — but it has learned the
speaker-name / colon / newline structure, which is the point.

### Generate

```bash
python scripts/sample.py --prompt "KING RICHARD" --temperature 0.8 --top-k 40
python scripts/sample.py --prompt "KING RICHARD" --temperature 0.0            # greedy
python scripts/sample.py --prompt "KING RICHARD" --no-cache                   # same text, slower
```

### Load Hugging Face weights

```python
from llama.convert_hf import from_hf

model = from_hf("TinyLlama/TinyLlama-1.1B-Chat-v1.0")   # no gated weights needed
logits = model(tokens)
```

or from a config + state dict you already have:

```python
from llama import Llama
from llama.convert_hf import config_from_hf, load_hf_weights

config = config_from_hf(hf_model.config)
model  = Llama(config)
load_hf_weights(model, hf_model.state_dict())           # strict by default
```

```bash
python scripts/sample.py --hf TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompt "Hello"
```

### Benchmark

```bash
python scripts/benchmark.py --new-tokens 64 256
python scripts/benchmark.py --dim 512 --n-layers 8 --n-heads 8 --n-kv-heads 2
```

---

## Benchmark results

Laptop CPU, PyTorch 2.11, float32, batch 1, 32-token prompt, greedy decoding.
(No CUDA on this machine — the script reports `torch.cuda.max_memory_allocated`
when a GPU is present, and the analytic KV-cache size otherwise.)

**22M params** (dim 512, 8 layers, H=8, Hk=2):

| new tokens | cache on | cache off | speedup |
|---|---|---|---|
| 64 | 91.7 tok/s | 39.0 tok/s | **2.35×** |
| 256 | 86.7 tok/s | 18.8 tok/s | **4.60×** |

**771k params** (`tiny` preset):

| new tokens | cache on | cache off | speedup |
|---|---|---|---|
| 32 | 386 tok/s | 300 tok/s | 1.29× |
| 128 | 357 tok/s | 234 tok/s | 1.53× |
| 512 | 322 tok/s | 116 tok/s | **2.78×** |

The shape of this is the whole story: **cache-on throughput is flat in sequence
length; cache-off decays roughly linearly**, so the speedup keeps widening. That
is `O(N)` vs `O(N²)` showing up in wall-clock. Any benchmark that only generates
32 tokens badly understates the cache.

Prefill (batched, 32 tokens) hits 13,393 tok/s on the tiny model versus ~390
tok/s decoding — two orders of magnitude, because prefill is compute bound with
large matmuls while decode is memory-bandwidth bound on tiny ones.

**Memory.** The KV cache is the term that scales:

```
2 (K,V) · n_layers · B · seq_len · n_kv_heads · head_dim · bytes
```

| model | context | MHA cache | GQA cache | saving |
|---|---|---|---|---|
| Llama 2 7B (Hk=32) bf16 | 4096 | 2.00 GiB | — | — |
| Llama 3 8B (Hk=8) bf16 | 8192 | 4.00 GiB* | 1.00 GiB | **4×** |
| `tiny` fp32 | 256 | 1.0 MiB | 512 KiB | 2× |

\* what it *would* cost without GQA.

**Manual vs `F.scaled_dot_product_attention`** (opt-in via
`model.set_attention_impl("sdpa")`): 0.83×–1.26× on CPU, i.e. within noise. This
is the honest result — the fused kernel's win is avoiding a round trip of the
`(B, H, T, S)` score matrix through HBM, which barely matters at `T=1` decode on
a CPU. Expect a real gap on GPU at long context. The manual path stays the
default; SDPA exists only so the benchmark can quantify it.

---

## What I learned / gotchas

**The HF q/k permutation — which this loader turns out not to need.** Meta's
checkpoints use *interleaved* RoPE (pairs `(0,1),(2,3),…`); HF uses *rotate-half*
(pairs `(i, i+Dh/2)`). The two are the same math up to a fixed permutation of the
head-dim channels, which is why HF's conversion script permutes `q_proj` and
`k_proj` rows. Since this repo implements rotate-half — HF's convention —
**loading HF weights needs no permutation at all**. I implemented both directions
anyway (`permute_meta_to_hf` / `permute_hf_to_meta`, for raw Meta `.pth` files)
and rather than assert the equivalence, proved it numerically: the test file
contains an interleaved RoPE and shows `q·k` is identical under either
convention. Two traps inside the permutation itself: `v_proj` and `o_proj` must
*not* be permuted, and `k_proj` uses `n_kv_heads` while `q_proj` uses `n_heads` —
under GQA those differ, and the wrong one silently corrupts only the keys.

**float32 in RMSNorm is a correctness bug, not a nicety.** `x.pow(2)` overflows
float16 at |x| > 256 (max finite 65504), so the sum becomes `inf`, `rsqrt(inf)`
is 0, and the layer silently emits zeros. There is a test that feeds `x = 300.0`
in fp16/bf16 and asserts finiteness. The op *order* matters too: casting back
before multiplying by the gain is what makes our output bit-identical (max diff
0.0) to HF's `LlamaRMSNorm` in both fp32 and bf16.

**KV cache shapes.** I keep `(B, T, Hk, Dh)` through RoPE and the cache and only
transpose to `(B, H, T, Dh)` for the matmul; HF stores `(B, Hk, T, Dh)`. Neither
is wrong — mixing them up mid-function is. Preallocating
`(B_max, max_seq_len, Hk, Dh)` and writing in place beats `torch.cat`-ing a
growing tensor: no realloc per token, and a footprint you can compute up front.

**`start_pos` is the whole KV-cache correctness story.** A decoded token sits at
absolute position `start_pos` and must be rotated by `start_pos` angles, not 0.
Get it wrong and generation looks fine through the prompt then degrades token by
token — which reads like a sampling bug, not a positional one. The `use_cache=False`
path exists purely so a test can assert both paths emit identical tokens.

**`repeat_kv` ordering is the easiest way to get GQA silently wrong.** KV head
`h` must serve query heads `h·n_rep … h·n_rep+n_rep−1`. `repeat`/`tile` produces
the same *shape* with every query head reading the wrong KV head. The model
trains, generates, and is simply worse. Pinned with an explicit test.

**PyTorch buffer registration.** Setting `self.cache_k = None` in `__init__` and
calling `register_buffer("cache_k", …)` later raises
`KeyError: attribute 'cache_k' already exists`. Register it as a `None` buffer up
front, then assign. Caught by the tests on first run.

**Library defaults drift.** `transformers` ≥5 always populates `rope_scaling`
with `{"rope_type": "default"}`, so a truthiness check on it rejects *every*
checkpoint. Must compare `rope_type`. Also caught by the tests on first run —
which is the argument for writing the parity test before trusting the loader.

**Making tests non-vacuous.** A parity test that passes proves little unless you
check it can fail. Deliberately applying the unnecessary permutation to `q_proj`
moves the max logit diff from `1.5e-7` to `1.0e-2` — five orders of magnitude,
comfortably caught by the 1e-4 threshold.

---

## Known limitations / what I'd do next

Scope was deliberately kept to the model. What is missing, and what I would add
first:

**Not implemented**

- **No GPU benchmarks.** Every number above is CPU float32 on one laptop. The
  manual-vs-SDPA result in particular (within noise) is a CPU artifact — the
  fused kernel's win is avoiding a round trip of the `(B, H, T, S)` score matrix
  through HBM, so it should show a real gap on GPU at long context.
- **No `rope_scaling`.** Llama 3.1+ long-context frequency rescaling is detected
  and rejected, not implemented, so 3.1 / 3.2 / 3.3 checkpoints will not load.
  Llama 2 and Llama 3.0 are fine.
- **No tokenizer training.** Training uses raw UTF-8 bytes (vocab 256); the
  `--hf` sampling path borrows the checkpoint's own tokenizer. No BPE or
  SentencePiece implementation here.
- **No ragged batching.** There is no padding mask, so batched generation
  requires equal-length prompts. Left-padding plus a combined padding/causal mask
  is the fix.
- **Single device, fp32 training.** No FSDP/DDP, no tensor parallelism, no
  gradient checkpointing, no `autocast`/`GradScaler` in the training loop.
- **The 7B/8B presets are config-only.** They are validated against published
  parameter counts and FFN widths, but never instantiated — 7B in fp32 needs
  ~28 GB.
- **Static KV cache.** Preallocated to `max_seq_len`, with no paged attention,
  eviction, sliding window, or cache quantisation.
- **Minimal sampling.** No repetition penalty, min-p, or beam search.
- Checkpoints are a plain `torch.save` dict, not safetensors.

**What I'd do next, in order**

1. Re-run `scripts/benchmark.py` on a CUDA box in bf16 at 2k–8k context, and
   report the manual-vs-SDPA gap where it actually matters.
2. Implement `rope_scaling` (the Llama 3 low/high-frequency piecewise rescaling)
   so 3.1+ checkpoints load, and extend the parity test to cover it.
3. Add a padding mask and left-padding so ragged prompts can be batched.
4. `torch.compile` the block and measure it against the eager path.
5. Gradient checkpointing plus bf16 `autocast`, then FSDP, to make the training
   script useful above the tiny preset.

---

## Layout

```
llama/          config, rmsnorm, rope, attention, mlp, block, model, generate, convert_hf
tests/          6 files, 111 passing + 1 opt-in (real-checkpoint parity), ~20s on CPU
scripts/        train_tiny.py, sample.py, benchmark.py
notes/          architecture.md -- longer written explanation of each component
```

Requires Python ≥3.10 and PyTorch ≥2.0. `transformers` is needed only for
`convert_hf.py` and the parity tests, and is imported lazily — the model itself
imports nothing but `torch`.

---

## License

MIT — see [LICENSE](LICENSE).
