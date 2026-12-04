"""A BPE tokenizer written from scratch.

No `tokenizers`, no `tiktoken`. Training uses the classic Sennrich-style
word-frequency algorithm, but with an incremental pair index and a lazily
invalidated max-heap so that each merge only touches the words it actually
changes. Naive implementations rescan every word after every merge and are
thousands of times slower at 8k merges.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# GPT-2 style pre-tokenizer: split on word / number / punctuation / whitespace
# boundaries so that BPE never merges across them.
_SPLIT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


class BPETokenizer:
    """Character-level BPE over anything the pre-tokenizer can split."""

    def __init__(self, vocab: dict[str, int], merges: list[list[str]]):
        self.vocab = dict(vocab)
        self.merges: list[tuple[str, str]] = [tuple(m) for m in merges]  # type: ignore[misc]
        self.ranks: dict[tuple[str, str], int] = {m: i for i, m in enumerate(self.merges)}
        self.inverse: dict[int, str] = {i: s for s, i in self.vocab.items()}
        self._cache: dict[str, tuple[int, ...]] = {}
        self.unk_id = self.vocab.get("<unk>", UNK_ID)
        self.eos_id = self.vocab.get("<eos>", EOS_ID)
        self.bos_id = self.vocab.get("<bos>", BOS_ID)

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        texts,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        log=print,
    ) -> "BPETokenizer":
        """Learn merges from an iterable of raw strings."""
        word_counts: Counter[str] = Counter()
        for text in texts:
            word_counts.update(_SPLIT.findall(text))
        log(f"  distinct pre-tokens: {len(word_counts):,}")

        words: list[list[str]] = []
        counts: list[int] = []
        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: defaultdict[tuple[str, str], set[int]] = defaultdict(set)

        for word, count in word_counts.items():
            symbols = list(word)
            idx = len(words)
            words.append(symbols)
            counts.append(count)
            for a, b in zip(symbols, symbols[1:]):
                pair_counts[(a, b)] += count
                pair_words[(a, b)].add(idx)

        vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for ch in sorted({ch for symbols in words for ch in symbols}):
            vocab[ch] = len(vocab)
        log(f"  initial vocabulary: {len(vocab):,} symbols")

        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapify(heap)
        merges: list[tuple[str, str]] = []

        while len(vocab) < vocab_size:
            best = None
            while heap:
                neg_count, pair = heappop(heap)
                # A stale entry no longer matches the live pair count.
                if pair_counts.get(pair, 0) == -neg_count and -neg_count >= min_frequency:
                    best = pair
                    break
            if best is None:
                log("  stopped early: no pair meets min_frequency")
                break

            a, b = best
            merged = a + b
            vocab[merged] = len(vocab)
            merges.append(best)

            for word_id in list(pair_words.pop(best, ())):
                symbols = words[word_id]
                count = counts[word_id]
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] -= count

                out: list[str] = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(symbols[i])
                        i += 1
                words[word_id] = out

                for pair in zip(out, out[1:]):
                    pair_counts[pair] += count
                    pair_words[pair].add(word_id)
                    heappush(heap, (-pair_counts[pair], pair))

            if len(merges) % 1000 == 0:
                log(f"  merges {len(merges):,} / {vocab_size - len(SPECIAL_TOKENS):,}")

        log(f"  learned {len(merges):,} merges, vocabulary {len(vocab):,}")
        return cls({tok: i for tok, i in vocab.items()}, [list(m) for m in merges])

    # ---------------------------------------------------------------- encoding
    def _encode_token(self, token: str) -> tuple[int, ...]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        symbols = list(token)
        while len(symbols) > 1:
            best_rank = None
            best_at = -1
            for i in range(len(symbols) - 1):
                rank = self.ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_at = i
            if best_rank is None:
                break
            symbols = symbols[:best_at] + [symbols[best_at] + symbols[best_at + 1]] + symbols[best_at + 2 :]
        ids = tuple(self.vocab.get(s, self.unk_id) for s in symbols)
        if len(self._cache) < 500_000:
            self._cache[token] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for token in _SPLIT.findall(text):
            ids.extend(self._encode_token(token))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids) -> str:
        pieces = []
        for i in ids:
            s = self.inverse.get(int(i))
            if s is None or s in SPECIAL_TOKENS:
                continue
            pieces.append(s)
        return "".join(pieces)

    # -------------------------------------------------------------------- i/o
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab": self.vocab, "merges": [list(m) for m in self.merges]}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["vocab"], payload["merges"])

    def __len__(self) -> int:
        return len(self.vocab)
