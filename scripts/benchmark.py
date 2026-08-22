"""Benchmark generation throughput and memory: KV cache on/off, manual vs SDPA.

What is being measured
----------------------
* **Decode throughput** (tokens/sec): the steady-state rate of producing new
  tokens one at a time. This is the number that matters for interactive serving,
  and it is memory-bandwidth bound, not FLOP bound.
* **Prefill throughput**: processing a whole prompt in one batched forward.
  Much higher tok/s than decode because the matmuls are large and compute bound.
* **Peak memory**: `torch.cuda.max_memory_allocated` on GPU; on CPU we report the
  analytically-computed KV cache size instead, since Python has no cheap
  equivalent and the cache is the part that actually scales.

Why cache-off is so much slower
-------------------------------
Without the cache, generating token `n` re-runs the entire prefix of length `n`.
Total work is O(N^2) in the number of generated tokens instead of O(N), so the
gap *widens* as you generate more -- a 32-token benchmark understates it badly.
The script sweeps a couple of lengths to make that visible.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --preset tiny --new-tokens 64 256
    python scripts/benchmark.py --dim 512 --n-layers 8 --dtype bfloat16
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama.config import LlamaConfig, PRESETS  # noqa: E402
from llama.generate import generate  # noqa: E402
from llama.model import Llama  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def kv_cache_bytes(config: LlamaConfig, batch_size: int, dtype: torch.dtype) -> int:
    """Analytic size of the full preallocated KV cache.

    2 (K and V) * n_layers * B * max_seq_len * n_kv_heads * head_dim * itemsize
    """
    element_size = torch.empty((), dtype=dtype).element_size()
    return (
        2
        * config.n_layers
        * batch_size
        * config.max_seq_len
        * config.n_kv_heads
        * config.head_dim
        * element_size
    )


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_bytes(device: torch.device) -> int | None:
    return torch.cuda.max_memory_allocated() if device.type == "cuda" else None


def time_generation(
    model: Llama,
    prompt: torch.Tensor,
    new_tokens: int,
    use_cache: bool,
    device: torch.device,
    warmup: int = 1,
    repeats: int = 3,
) -> tuple[float, int | None]:
    """Return (best tokens/sec, peak bytes)."""
    for _ in range(warmup):
        generate(model, prompt, max_new_tokens=min(4, new_tokens),
                 temperature=0.0, use_cache=use_cache)
    sync(device)
    reset_peak(device)

    best = 0.0
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        out = generate(model, prompt, max_new_tokens=new_tokens,
                       temperature=0.0, use_cache=use_cache)
        sync(device)
        elapsed = time.perf_counter() - start
        produced = out.shape[1] - prompt.shape[1]
        best = max(best, produced / elapsed)
    return best, peak_bytes(device)


def time_prefill(
    model: Llama, tokens: torch.Tensor, device: torch.device, repeats: int = 3
) -> float:
    with torch.no_grad():
        model(tokens)  # warmup
    sync(device)
    best = 0.0
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        with torch.no_grad():
            model(tokens)
        sync(device)
        elapsed = time.perf_counter() - start
        best = max(best, tokens.numel() / elapsed)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    # Overrides so you can benchmark a bigger-than-tiny model without a preset.
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = DTYPES[args.dtype]

    overrides = {
        k: v
        for k, v in (
            ("dim", args.dim),
            ("n_layers", args.n_layers),
            ("n_heads", args.n_heads),
            ("n_kv_heads", args.n_kv_heads),
            ("max_seq_len", args.max_seq_len),
        )
        if v is not None
    }
    # Default max_seq_len must fit prompt + the longest generation requested.
    needed = args.prompt_len + max(args.new_tokens)
    config = LlamaConfig.from_preset(args.preset, **overrides)
    if config.max_seq_len < needed:
        config = LlamaConfig.from_preset(
            args.preset, **{**overrides, "max_seq_len": needed}
        )

    torch.manual_seed(0)
    model = Llama(config).to(device=device, dtype=dtype).eval()

    print("=" * 74)
    print(f"device        : {device}" + (
        f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    ))
    print(f"dtype         : {args.dtype}")
    print(f"torch         : {torch.__version__}")
    print(f"config        : {args.preset}  dim={config.dim} layers={config.n_layers} "
          f"heads={config.n_heads} kv_heads={config.n_kv_heads} "
          f"max_seq_len={config.max_seq_len}")
    print(f"parameters    : {model.num_parameters():,}")
    print(f"batch / prompt: {args.batch_size} / {args.prompt_len}")
    cache_size = kv_cache_bytes(config, args.batch_size, dtype)
    print(f"KV cache (full): {human_bytes(cache_size)}  "
          f"[2 * {config.n_layers} layers * {args.batch_size} * {config.max_seq_len} "
          f"* {config.n_kv_heads} kv_heads * {config.head_dim}]")
    mha_size = cache_size * config.n_rep
    if config.n_rep > 1:
        print(f"  same cache with MHA ({config.n_heads} kv heads): "
              f"{human_bytes(mha_size)}  -> GQA saves {config.n_rep}x")
    print("=" * 74)

    prompt = torch.randint(
        0, config.vocab_size, (args.batch_size, args.prompt_len), device=device
    )

    # --- prefill ---
    prefill_tps = time_prefill(model, prompt, device, args.repeats)
    print(f"\nprefill ({args.prompt_len} tokens, batched)   : {prefill_tps:10,.1f} tok/s")

    # --- decode: cache on vs off ---
    print(f"\n{'new tokens':>11}  {'cache on':>13}  {'cache off':>13}  {'speedup':>8}")
    print("-" * 52)
    results = []
    for n in args.new_tokens:
        on, on_peak = time_generation(
            model, prompt, n, use_cache=True, device=device, repeats=args.repeats
        )
        model.free_caches()
        off, off_peak = time_generation(
            model, prompt, n, use_cache=False, device=device, repeats=args.repeats
        )
        results.append((n, on, off, on_peak, off_peak))
        print(f"{n:>11}  {on:>8,.1f} tok/s  {off:>8,.1f} tok/s  {on / off:>7.2f}x")

    # --- manual vs SDPA ---
    print(f"\n{'new tokens':>11}  {'manual attn':>13}  {'sdpa attn':>13}  {'ratio':>8}")
    print("-" * 52)
    for n in args.new_tokens:
        model.set_attention_impl("manual")
        manual, _ = time_generation(
            model, prompt, n, use_cache=True, device=device, repeats=args.repeats
        )
        model.set_attention_impl("sdpa")
        fused, _ = time_generation(
            model, prompt, n, use_cache=True, device=device, repeats=args.repeats
        )
        model.set_attention_impl("manual")
        print(f"{n:>11}  {manual:>8,.1f} tok/s  {fused:>8,.1f} tok/s  "
              f"{fused / manual:>7.2f}x")

    # --- memory ---
    print("\nmemory")
    print("-" * 52)
    if device.type == "cuda":
        for n, _, _, on_peak, off_peak in results:
            print(f"  {n:>4} tokens  peak cache-on {human_bytes(on_peak)}  "
                  f"cache-off {human_bytes(off_peak)}")
    else:
        print("  peak-memory tracking needs CUDA; the analytic KV cache size above")
        print("  is the figure that scales with context and batch.")
        print(f"  per token, per layer, per sequence: "
              f"{human_bytes(kv_cache_bytes(config, 1, dtype) / config.n_layers / config.max_seq_len)}")

    print()


if __name__ == "__main__":
    main()
