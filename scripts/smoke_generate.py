"""Check that cached generation produces exactly what uncached generation does.

The KV cache is an optimisation, so it must not change results. With greedy
decoding and identical weights, both paths have to emit the same token ids.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutor.model import GPT, GPTConfig  # noqa: E402


def reference_generate(model, idx, max_new_tokens: int):
    """The old, cache-free loop: re-run the whole window for every token."""
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = idx[:, -model.cfg.block_size :]
            logits, _ = model(window)
            next_id = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
    return idx


def main() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=512, block_size=64, n_layer=2, n_head=4, n_embd=128)
    model = GPT(cfg)

    torch.manual_seed(1)
    start = torch.randint(0, cfg.vocab_size, (1, 10))

    cached = model.generate(start.clone(), max_new_tokens=24, temperature=0.0)
    reference = reference_generate(model, start.clone(), 24)

    print("cached:   ", cached[0].tolist())
    print("reference:", reference[0].tolist())
    assert torch.equal(cached, reference), "cached generation diverged from the reference"

    # Also exercise the window-slide path: generate past block_size.
    long_out = model.generate(start.clone(), max_new_tokens=cfg.block_size + 8, temperature=0.0)
    assert long_out.shape[1] == 10 + cfg.block_size + 8
    print("window slide: ok,", long_out.shape[1], "tokens")

    # And the sampling path, to be sure top-p/top-k do not crash.
    sampled = model.generate(start.clone(), max_new_tokens=12, temperature=0.9, top_k=40, top_p=0.9)
    assert sampled.shape[1] == 22
    print("sampling: ok")

    print("\nPASS: KV cache is exact")


if __name__ == "__main__":
    main()
