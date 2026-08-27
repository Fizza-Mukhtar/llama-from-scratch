"""Generate text from a checkpoint saved by `scripts/train_tiny.py`, or from an
HF Llama checkpoint.

Usage:
    python scripts/sample.py --prompt "KING RICHARD"
    python scripts/sample.py --ckpt checkpoints/tiny.pt --temperature 0.8 --top-k 40
    python scripts/sample.py --hf TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompt "Hello"

Tokenization matches whatever produced the checkpoint: raw UTF-8 bytes for the
tiny local models, and the model's own HF tokenizer for `--hf`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama.config import LlamaConfig  # noqa: E402
from llama.generate import generate  # noqa: E402
from llama.model import Llama  # noqa: E402


def make_stdout_printable() -> None:
    """Stop `print` from crashing on characters the console cannot encode.

    A byte-level model emits byte sequences that are not always valid UTF-8, and
    HF tokenizers can decode to characters outside the console codepage. Either
    way, a Windows console defaulting to cp1252 raises `UnicodeEncodeError` on
    the result. Generation succeeded; only the printing would fail.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # not a reconfigurable stream
            pass


def load_checkpoint(path: Path, device: torch.device) -> Llama:
    """Rebuild a `Llama` from a training checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    config = LlamaConfig(**payload["config"])
    model = Llama(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    print(
        f"loaded {path} -- {model.num_parameters():,} params, "
        f"trained {payload.get('steps', '?')} steps, "
        f"final train loss {payload.get('final_train_loss', float('nan')):.4f}"
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ckpt", type=Path, default=Path("checkpoints/tiny.pt"))
    source.add_argument("--hf", type=str, default=None, help="HF model id or path")
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="0.0 for greedy decoding"
    )
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--no-cache", action="store_true", help="disable the KV cache (slow; for demos)"
    )
    args = parser.parse_args()

    make_stdout_printable()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # --- load model and set up tokenization ---
    if args.hf:
        from transformers import AutoTokenizer

        from llama.convert_hf import from_hf

        model = from_hf(args.hf, device=device)
        hf_tokenizer = AutoTokenizer.from_pretrained(args.hf)
        encode = lambda s: hf_tokenizer.encode(s, return_tensors="pt")  # noqa: E731
        decode = lambda ids: hf_tokenizer.decode(ids, skip_special_tokens=True)  # noqa: E731
        eos_token_id = hf_tokenizer.eos_token_id
    else:
        if not args.ckpt.exists():
            raise SystemExit(
                f"no checkpoint at {args.ckpt}. Train one first:\n"
                "  python scripts/train_tiny.py"
            )
        model = load_checkpoint(args.ckpt, device)
        # Byte-level, matching train_tiny.py.
        encode = lambda s: torch.tensor(  # noqa: E731
            [list(s.encode("utf-8"))], dtype=torch.long
        )
        decode = lambda ids: bytes(ids).decode("utf-8", errors="replace")  # noqa: E731
        eos_token_id = None

    if args.seed is not None:
        torch.manual_seed(args.seed)
    generator = (
        torch.Generator(device="cpu").manual_seed(args.seed)
        if args.seed is not None
        else None
    )

    prompt = encode(args.prompt).to(device)
    print(f"prompt: {args.prompt!r} ({prompt.shape[1]} tokens)")

    for i in range(args.num_samples):
        start = time.perf_counter()
        out = generate(
            model,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            use_cache=not args.no_cache,
            eos_token_id=eos_token_id,
            generator=generator,
        )
        elapsed = time.perf_counter() - start
        n_new = out.shape[1] - prompt.shape[1]

        print(f"\n--- sample {i + 1}/{args.num_samples} ---")
        print(decode(out[0].tolist()))
        print(
            f"--- {n_new} tokens in {elapsed:.2f}s "
            f"({n_new / elapsed:.1f} tok/s, cache={'off' if args.no_cache else 'on'}) ---"
        )


if __name__ == "__main__":
    main()
