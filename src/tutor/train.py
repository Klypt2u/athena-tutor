"""Pretrain the from-scratch GPT on the tokenized corpus."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[2]

ARCHES = {
    "small": dict(n_layer=6, n_head=6, n_embd=384),   # ~10M params
    "base": dict(n_layer=8, n_head=8, n_embd=512),    # ~30M params
    "wide": dict(n_layer=10, n_head=8, n_embd=640),   # ~65M params
}


def get_batch(data: np.memmap, block_size: int, batch_size: int, device: str):
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)
    for row, start in enumerate(starts):
        x[row] = data[start : start + block_size]
        y[row] = data[start + 1 : start + 1 + block_size]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    progress = min(1.0, progress)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, split_data, args, device, iters: int) -> float:
    model.eval()
    losses = torch.zeros(iters)
    for i in range(iters):
        x, y = get_batch(split_data, args.block_size, args.batch_size, device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "tokenized"))
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "pretrain"))
    parser.add_argument("--arch", choices=sorted(ARCHES), default="base")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    print(f"train tokens {len(train_data):,} | val tokens {len(val_data):,}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    print(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device_type == "cuda" else ""))

    cfg = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        dropout=args.dropout,
        **ARCHES[args.arch],
    )
    model = GPT(cfg).to(device)
    print(f"parameters {model.num_parameters():,} (non-embedding {model.num_parameters(True):,})")
    print(f"tokens per step {args.batch_size * args.grad_accum * args.block_size:,}")

    optimizer = model.configure_optimizers(
        args.weight_decay, args.lr, device_type=device_type
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    best_val = float("inf")
    latest = out_dir / "latest.pt"
    if args.resume and latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"] + 1
        best_val = checkpoint.get("best_val", float("inf"))
        print(f"resumed from {latest} at step {start_step}")

    log_path = out_dir / "log.jsonl"
    log_handle = open(log_path, "a", encoding="utf-8")
    tokens_per_step = args.batch_size * args.grad_accum * args.block_size
    started = time.time()

    model.train()
    for step in range(start_step, args.steps):
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            step_loss += loss.item()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.log_interval == 0:
            elapsed = time.time() - started
            rate = tokens_per_step * (step - start_step + 1) / max(elapsed, 1e-9)
            print(
                f"step {step:6d} | loss {step_loss:.4f} | lr {lr:.2e} | {rate / 1e3:.1f}k tok/s"
            )
            log_handle.write(
                json.dumps(
                    {"step": step, "loss": step_loss, "lr": lr, "tokens_per_sec": rate}
                )
                + "\n"
            )
            log_handle.flush()

        if step > 0 and step % args.eval_interval == 0:
            val_loss = evaluate(model, val_data, args, device, args.eval_iters)
            print(f"  eval @ {step}: val loss {val_loss:.4f} (perplexity {math.exp(val_loss):.1f})")
            log_handle.write(json.dumps({"step": step, "val_loss": val_loss}) + "\n")
            log_handle.flush()
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {"model": model.state_dict(), "config": cfg.to_dict(), "step": step,
                     "val_loss": val_loss, "best_val": best_val},
                    out_dir / "best.pt",
                )
            model.train()

        if step > 0 and step % args.save_interval == 0:
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "config": cfg.to_dict(), "step": step, "best_val": best_val},
                out_dir / "latest.pt",
            )

    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
         "config": cfg.to_dict(), "step": args.steps - 1, "best_val": best_val},
        out_dir / "latest.pt",
    )
    final_val = evaluate(model, val_data, args, device, args.eval_iters)
    print(f"final val loss {final_val:.4f} (perplexity {math.exp(final_val):.1f})")
    log_handle.write(json.dumps({"step": args.steps, "final_val_loss": final_val}) + "\n")
    log_handle.close()


if __name__ == "__main__":
    main()
