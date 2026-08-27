"""Train the `tiny` Llama on a small text file. Proof that the model learns.

This is deliberately not a training framework: one file, one loop, no config
system, no logging backend. It exists to show the architecture is wired
correctly end to end, and to give `scripts/sample.py` a checkpoint to load.

Tokenizer
---------
Raw UTF-8 bytes, so the vocabulary is exactly 256 and there is no tokenizer
dependency, no vocab file, and no train/inference mismatch. Multi-byte
characters simply span several tokens; the model learns the byte patterns. This
matches the `tiny` preset's `vocab_size=256`.

Optimizer notes
---------------
* **AdamW with decoupled weight decay**, applied *only* to tensors with 2+ dims
  (the matmul weights and the embedding table). RMSNorm gains are 1-D and are
  excluded -- decaying them pulls the normalisation gain toward zero, which
  fights the layer's purpose. This split is what GPT-2/Llama training recipes do.
* **Cosine schedule with linear warmup.** Warmup exists because Adam's second
  moment estimate is garbage for the first few dozen steps; taking full-size
  steps then can knock the model into a bad region it never recovers from.
* **Gradient clipping by global norm.** Cheap insurance against a single bad
  batch producing an enormous update.

Usage:
    python scripts/train_tiny.py                    # downloads TinyShakespeare
    python scripts/train_tiny.py --data mytext.txt --steps 500
"""

from __future__ import annotations

import argparse
import math
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama.config import LlamaConfig, tiny  # noqa: E402
from llama.model import Llama  # noqa: E402

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def make_stdout_printable() -> None:
    """Stop `print` from crashing on characters the console cannot encode.

    A byte-level model that is not yet well trained emits byte sequences that are
    not valid UTF-8. Decoding those with `errors="replace"` yields U+FFFD, and a
    Windows console defaulting to cp1252 raises `UnicodeEncodeError` on it -- so
    a short training run would traceback on the final sample print even though
    training itself succeeded and the checkpoint was already saved.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # not a reconfigurable stream
            pass


def load_text(path: Path | None) -> str:
    """Read a local text file, or fetch and cache TinyShakespeare."""
    if path is not None:
        return path.read_text(encoding="utf-8")

    cache = Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")

    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading TinyShakespeare -> {cache}")
    try:
        with urllib.request.urlopen(TINYSHAKESPEARE_URL, timeout=30) as response:
            text = response.read().decode("utf-8")
    except Exception as exc:
        raise SystemExit(
            f"could not download TinyShakespeare ({exc}).\n"
            "Pass a local file instead: python scripts/train_tiny.py --data FILE.txt"
        ) from exc
    cache.write_text(text, encoding="utf-8")
    return text


def encode(text: str) -> torch.Tensor:
    """UTF-8 bytes -> (N,) int64 token ids in [0, 256)."""
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows.

    Returns `(x, y)` each `(B, T)`, where `y` is `x` shifted one token left --
    predicting the next token at every position, so one forward pass produces
    `B * T` training signals rather than one.
    """
    max_start = len(data) - seq_len - 1
    starts = torch.randint(max_start, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + seq_len] for i in starts])
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in starts])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# schedule and optimizer
# ---------------------------------------------------------------------------


def cosine_lr(step: int, warmup: int, total: int, lr_max: float, lr_min: float) -> float:
    """Linear warmup for `warmup` steps, then cosine decay to `lr_min`."""
    if step < warmup:
        return lr_max * (step + 1) / warmup
    if step >= total:
        return lr_min
    progress = (step - warmup) / max(1, total - warmup)  # 0 -> 1
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: Llama, lr: float, weight_decay: float, betas: tuple[float, float]
) -> torch.optim.AdamW:
    """AdamW with weight decay on 2-D tensors only (see module docstring)."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        (decay if param.dim() >= 2 else no_decay).append(param)

    print(
        f"optimizer: {len(decay)} decayed tensors "
        f"({sum(p.numel() for p in decay):,} params), "
        f"{len(no_decay)} undecayed ({sum(p.numel() for p in no_decay):,})"
    )
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )


@torch.no_grad()
def estimate_loss(
    model: Llama,
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    iters: int,
    generator: torch.Generator,
) -> float:
    """Average loss over `iters` random batches (a stable-ish val number)."""
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, batch_size, seq_len, device, generator)
        _, loss = model(x, targets=y)
        total += loss.item()
    model.train()
    return total / iters


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=None, help="UTF-8 text file")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--out", type=Path, default=Path("checkpoints/tiny.pt"), help="checkpoint path"
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    make_stdout_printable()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device: {device}")

    # --- data ---
    text = load_text(args.data)
    tokens = encode(text)
    split = int(0.9 * len(tokens))
    train_data, val_data = tokens[:split], tokens[split:]
    print(f"data: {len(tokens):,} bytes -> {len(train_data):,} train / {len(val_data):,} val")

    # --- model ---
    config: LlamaConfig = tiny(max_seq_len=max(args.seq_len, 256))
    model = Llama(config).to(device)
    print(f"model: {model.num_parameters():,} params ({config.n_layers} layers, dim {config.dim})")

    optimizer = build_optimizer(model, args.lr, args.weight_decay, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(args.seed)

    # --- loop ---
    model.train()
    start_time = time.perf_counter()
    for step in range(args.steps):
        lr = cosine_lr(step, args.warmup, args.steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device, generator)
        _, loss = model(x, targets=y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % 10 == 0 or step == args.steps - 1:
            elapsed = time.perf_counter() - start_time
            print(
                f"step {step:4d}/{args.steps}  loss {loss.item():.4f}  "
                f"lr {lr:.2e}  |grad| {grad_norm:.2f}  {elapsed:.1f}s"
            )

        if args.eval_every and (step + 1) % args.eval_every == 0:
            val = estimate_loss(
                model, val_data, args.batch_size, args.seq_len, device,
                args.eval_iters, generator,
            )
            print(f"           val loss {val:.4f}  (bits/byte {val / math.log(2):.3f})")

    # --- save ---
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(config),
            "model": model.state_dict(),
            "steps": args.steps,
            "final_train_loss": loss.item(),
        },
        args.out,
    )
    print(f"saved checkpoint -> {args.out}")

    # --- a quick taste of the output ---
    from llama.generate import generate

    model.eval()
    prompt = encode("\n")[None].to(device)
    out = generate(model, prompt, max_new_tokens=200, temperature=0.8, top_k=40)
    sample = bytes(out[0].tolist()).decode("utf-8", errors="replace")
    print("\n--- sample ---")
    print(sample)


if __name__ == "__main__":
    main()
