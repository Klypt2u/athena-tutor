"""Sample text from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[2]


def load_checkpoint(path: str | Path, device: str):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "pretrain" / "best.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    parser.add_argument("--prompt", default="Photosynthesis is the process by which")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    tokenizer = BPETokenizer.load(args.tokenizer)
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    print(f"checkpoint step {checkpoint.get('step')} | val loss {checkpoint.get('val_loss')}")
    print(f"prompt: {args.prompt!r}\n")

    ids = tokenizer.encode(args.prompt, add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_id=tokenizer.eos_id,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
