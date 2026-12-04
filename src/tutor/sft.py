"""Instruction-tune the from-scratch model to answer as a tutor.

Loads a pretrained checkpoint and continues training on grade/subject tagged
question-answer pairs, with the loss applied only to the answer tokens.

Be realistic about this stage: a ~30M-parameter model learns the *shape* of an
answer here (the markers, the length, the register), not reliable facts. The
QLoRA path in tutor.finetune.qlora is what produces a model worth using.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from .chat_format import build_example, build_prompt
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[2]


def load_examples(path: Path, tokenizer: BPETokenizer, block_size: int) -> list[tuple[list[int], int]]:
    """Return (token ids, index where the answer starts) pairs."""
    examples: list[tuple[list[int], int]] = []
    skipped = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            full = build_example(
                record["grade"], record["subject"], record["question"], record["answer"]
            )
            prompt = build_prompt(record["grade"], record["subject"], record["question"])
            ids = tokenizer.encode(full)
            prompt_len = len(tokenizer.encode(prompt))
            if len(ids) > block_size or prompt_len >= len(ids):
                skipped += 1
                continue
            examples.append((ids, prompt_len))
    if skipped:
        print(f"  skipped {skipped} examples that exceeded block_size={block_size}")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "pretrain" / "best.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "sft" / "tutor_seed.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "sft"))
    parser.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = BPETokenizer.load(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    cfg = GPTConfig(**checkpoint["config"])
    model = GPT(cfg).to(args.device)
    model.load_state_dict(checkpoint["model"])
    print(f"loaded pretrained checkpoint (step {checkpoint.get('step')}, val loss {checkpoint.get('val_loss')})")

    examples = load_examples(Path(args.data), tokenizer, cfg.block_size)
    if not examples:
        raise SystemExit(f"No usable examples in {args.data}")
    print(f"  {len(examples)} training examples")

    pad_id = tokenizer.vocab.get("<pad>", 0)
    device_type = "cuda" if args.device.startswith("cuda") else "cpu"
    optimizer = model.configure_optimizers(0.0, args.lr, device_type=device_type)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(0)
    model.train()
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(examples)
        total_loss, batches = 0.0, 0
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start : start + args.batch_size]
            width = max(len(ids) for ids, _ in batch)
            x = torch.full((len(batch), width), pad_id, dtype=torch.long)
            y = torch.full((len(batch), width), -1, dtype=torch.long)
            for row, (ids, prompt_len) in enumerate(batch):
                x[row, : len(ids)] = torch.tensor(ids)
                # Next-token targets: logits at position t predict ids[t + 1], so the
                # first answer token must sit at position prompt_len - 1.
                y[row, prompt_len - 1 : len(ids) - 1] = torch.tensor(ids[prompt_len:])
            x, y = x.to(args.device), y.to(args.device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            step += 1
            if step % 10 == 0:
                print(f"epoch {epoch + 1} step {step} | sft loss {total_loss / batches:.4f}")
        print(f"epoch {epoch + 1} mean loss {total_loss / max(batches, 1):.4f}")
        torch.save(
            {"model": model.state_dict(), "config": cfg.to_dict(), "step": step,
             "sft_epoch": epoch + 1},
            out_dir / "latest.pt",
        )

    # The SFT checkpoint is the one to chat with.
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step}, out_dir / "best.pt")
    print(f"saved {out_dir / 'best.pt'}")
    print(f"try: python -m tutor.chat --backend scratch --checkpoint {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
