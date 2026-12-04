"""Tokenize the corpus into flat uint16 arrays for training.

Produces:
  data/tokenizer.json          the learned BPE merges
  data/tokenized/train.bin     little-endian uint16 token ids
  data/tokenized/val.bin       held-out split
  data/tokenized/meta.json     sizes and provenance
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from ..tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[3]
RAW_TEXT = ROOT / "data" / "raw" / "text"
OUT_DIR = ROOT / "data" / "tokenized"


def load_records(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(RAW_TEXT))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--max-docs", type=int, default=None, help="Cap documents (smoke runs).")
    parser.add_argument("--max-tokens", type=int, default=150_000_000, help="Cap total training tokens.")
    parser.add_argument("--tokenizer-chars", type=int, default=120_000_000,
                        help="Characters of sample used to learn merges.")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(data_dir.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No corpus found in {data_dir}. Run -m tutor.data.build_corpus first.")
    print(f"Reading {len(paths)} corpus file(s) from {data_dir}")
    records = load_records(paths)
    if args.max_docs:
        records = records[: args.max_docs]
    print(f"  {len(records):,} documents, {sum(len(r['text']) for r in records) / 1e6:.1f}M chars")

    random.Random(args.seed).shuffle(records)
    split = max(1, int(len(records) * (1 - args.val_frac)))
    train_records, val_records = records[:split], records[split:]
    print(f"  train {len(train_records):,} / val {len(val_records):,} documents")

    # --- learn the tokenizer on a bounded sample (BPE cost grows with corpus)
    sample: list[str] = []
    budget = args.tokenizer_chars
    for record in train_records:
        text = record["text"]
        sample.append(text)
        budget -= len(text)
        if budget <= 0:
            break
    print(f"Learning BPE on {sum(len(s) for s in sample) / 1e6:.1f}M chars")
    tokenizer = BPETokenizer.train(sample, vocab_size=args.vocab_size)
    tokenizer_path = ROOT / "data" / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    print(f"  saved {tokenizer_path}")

    # --- tokenize
    def encode_split(name: str, subset: list[dict], cap: int | None) -> tuple[int, int]:
        tokens: list[np.ndarray] = []
        total = 0
        docs = 0
        for record in subset:
            ids = tokenizer.encode(record["text"], add_eos=True)
            if not ids:
                continue
            tokens.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
            docs += 1
            if docs % 20000 == 0:
                print(f"  [{name}] {docs:,} docs, {total / 1e6:.1f}M tokens")
            if cap is not None and total >= cap:
                break
        array = np.concatenate(tokens) if tokens else np.zeros(0, dtype=np.uint16)
        path = out_dir / f"{name}.bin"
        array.tofile(path)
        print(f"  [{name}] {docs:,} docs, {array.size / 1e6:.2f}M tokens -> {path.name}")
        return int(array.size), docs

    train_tokens, train_docs = encode_split("train", train_records, args.max_tokens)
    val_tokens, val_docs = encode_split("val", val_records, max(1_000_000, train_tokens // 50))

    meta = {
        "vocab_size": len(tokenizer),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_docs": train_docs,
        "val_docs": val_docs,
        "dtype": "uint16",
        "tokenizer": str(tokenizer_path.relative_to(ROOT)),
        "sources": sorted({r["source"] for r in records}),
        "licences": sorted({r["licence"] for r in records}),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir / 'meta.json'}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
