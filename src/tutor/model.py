"""A decoder-only transformer, written from scratch (no pretrained weights).

Architecture choices follow the modern consensus: pre-norm RMSNorm, rotary
position embeddings, SwiGLU feed-forward, no biases, tied input/output
embeddings. At ~30M parameters this trains in hours on a single 8 GB GPU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed * self.weight


_ROPE_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _rope(seq_len: int, head_dim: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (seq_len, head_dim, str(device))
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, inv_freq)
    out = (angles.cos(), angles.sin())
    _ROPE_CACHE[key] = out
    return out


def _apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0
) -> torch.Tensor:
    # x: (batch, heads, seq, head_dim); rotate adjacent even/odd pairs.
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos[offset : offset + x.size(2)]
    sin = sin[offset : offset + x.size(2)]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = x_even * cos - x_odd * sin
    rotated[..., 1::2] = x_even * sin + x_odd * cos
    return rotated


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        shape = (batch, seq, self.n_head, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)

        cos, sin = _rope(seq, self.head_dim, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.proj(out)

    def forward_cached(self, x: torch.Tensor, past=None, offset: int = 0):
        """Attend one step at a time, reusing keys/values from earlier tokens.

        Without this, every generated token re-runs the whole prefix, which makes
        generation quadratic in length. On CPU that is the difference between a
        responsive model and an unusable one.
        """
        batch, seq, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        shape = (batch, seq, self.n_head, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)

        cos, sin = _rope(offset + seq, self.head_dim, x.device)
        q = _apply_rope(q, cos, sin, offset)
        k = _apply_rope(k, cos, sin, offset)

        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)

        # A fresh multi-token pass needs the causal mask; a cached single step sees
        # only the past, so it attends to everything it is given.
        causal = past is None
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.proj(out), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x)))
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x

    def forward_cached(self, x: torch.Tensor, past=None, offset: int = 0):
        attended, new_past = self.attn.forward_cached(self.attn_norm(x), past, offset)
        x = x + self.dropout(attended)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x, new_past


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # tied embeddings

        self.apply(self._init_weights)
        # Scale residual-branch projections down by depth, as in GPT-2.
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            total -= self.token_embedding.weight.numel()
        return total

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, seq = idx.shape
        if seq > self.cfg.block_size:
            raise ValueError(f"sequence length {seq} exceeds block_size {self.cfg.block_size}")
        x = self.dropout(self.token_embedding(idx))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cuda",
    ) -> torch.optim.Optimizer:
        # Norms and embeddings do not get weight decay.
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() < 2 or name.endswith("token_embedding.weight"):
                no_decay.append(param)
            else:
                decay.append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        if device_type == "cuda":
            try:
                return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=True)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)

    def _forward_cached(self, hidden: torch.Tensor, caches, offset: int):
        new_caches = []
        for block, past in zip(self.blocks, caches):
            hidden, updated = block.forward_cached(hidden, past, offset)
            new_caches.append(updated)
        return hidden, new_caches

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k, top_p) -> torch.Tensor:
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            cutoff = torch.topk(logits, k, dim=-1).values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if top_p is not None and top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            keep = cumulative - sorted_probs < top_p
            keep[:, 0] = True
            filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
            filtered = filtered / filtered.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(filtered, 1)
            return sorted_idx.gather(-1, choice)
        return torch.multinomial(probs, 1)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.9,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        window = idx[:, -self.cfg.block_size :]
        caches = [None] * len(self.blocks)

        hidden = self.token_embedding(window)
        hidden, caches = self._forward_cached(hidden, caches, 0)
        logits = self.lm_head(self.final_norm(hidden))[:, -1, :].float()
        position = window.size(1)

        for _ in range(max_new_tokens):
            next_id = self._sample(logits, temperature, top_k, top_p)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and (next_id == eos_id).all():
                break

            if position >= self.cfg.block_size:
                # Slid past the context window: rebuild the cache from scratch.
                window = idx[:, -self.cfg.block_size :]
                caches = [None] * len(self.blocks)
                hidden = self.token_embedding(window)
                hidden, caches = self._forward_cached(hidden, caches, 0)
                logits = self.lm_head(self.final_norm(hidden))[:, -1, :].float()
                position = window.size(1)
                continue

            hidden = self.token_embedding(next_id)
            hidden, caches = self._forward_cached(hidden, caches, position)
            logits = self.lm_head(self.final_norm(hidden))[:, -1, :].float()
            position += 1

        return idx
