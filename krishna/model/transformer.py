"""Decoder-only Transformer, written from scratch in PyTorch.

Components (each is a few lines; read them top to bottom):
  RMSNorm            normalisation without mean-centering (cheaper than LayerNorm)
  RoPE               rotary position embeddings: rotate q/k by position-dependent angles
  Attention (GQA)    n_heads query heads share n_kv_heads key/value heads -> smaller KV cache
  SwiGLU             gated feed-forward: (silu(xW1) * xW3) W2
  TaskAdapter        tiny per-task bottleneck (our "task-conditioned expert branch")
  KV cache           stores past keys/values so generation is O(T) per token, not O(T^2)
All weights are randomly initialised. Nothing pretrained is loaded.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from krishna.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(seq_len: int, head_dim: int, theta: float, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                      
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads, self.n_kv = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        past = 0
        if cache is not None and cache[0] is not None:
            past = cache[0].shape[2]
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v) if cache is not None else None
        rep = self.n_heads // self.n_kv                    # GQA: share each K/V head with `rep` Q heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if past == 0:
            mask, causal = None, True
        elif T == 1:
            mask, causal = None, False                     # one new token may see everything before it
        else:                                              # chunked prefill on top of a cache
            i = torch.arange(T, device=x.device)[:, None] + past
            j = torch.arange(past + T, device=x.device)[None, :]
            mask, causal = (j <= i), False
        # PyTorch fused attention (FlashAttention / memory-efficient kernel when available)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.d_model)
        hidden = 64 * ((hidden + 63) // 64)                # multiple of 64: faster matmuls on GPU
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TaskAdapter(nn.Module):
    """Per-task low-rank residual branch: x + up_t(silu(down_t(x))).
    Shares the backbone, adds <1% params per task. up is zero-initialised so
    the adapter starts as an identity and can't hurt pretraining."""

    def __init__(self, d_model: int, n_tasks: int, rank: int = 16):
        super().__init__()
        self.down = nn.Parameter(torch.randn(n_tasks, d_model, rank) * 0.02)
        self.up = nn.Parameter(torch.zeros(n_tasks, rank, d_model))

    def forward(self, x, task_ids):
        if task_ids is None:
            return x
        d, u = self.down[task_ids], self.up[task_ids]      # (B, d, r), (B, r, d)
        return x + torch.bmm(F.silu(torch.bmm(x, d)), u)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm, self.ffn_norm = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn, self.ffn = Attention(cfg), SwiGLU(cfg)
        self.adapter = TaskAdapter(cfg.d_model, cfg.n_tasks)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, task_ids=None, cache=None):
        a, new_cache = self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return self.adapter(x, task_ids), new_cache


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.task_emb = nn.Embedding(cfg.n_tasks, cfg.d_model)     # task conditioning signal
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                   # weight tying
        hd = cfg.d_model // cfg.n_heads
        cos, sin = rope_cache(cfg.max_seq_len * 2, hd, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.grad_checkpointing = False
        self.apply(self._init)
        for n, p in self.named_parameters():                        # GPT-2 style scaled residual init
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def embed(self, idx, task_ids=None):
        x = self.tok_emb(idx)
        if task_ids is not None:
            x = x + self.task_emb(task_ids)[:, None, :]
        return x

    def run_blocks(self, x, task_ids=None, kv_cache=None, start_pos: int = 0, inject=None):
        """inject = (layer_index, fn): fn(x) is applied to the residual stream BEFORE that block
        (used by the conversational memory's cross-attention read)."""
        T = x.shape[1]
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]
        new_caches = []
        for i, blk in enumerate(self.blocks):
            if inject is not None and i == inject[0]:
                x = inject[1](x)
            cache = kv_cache[i] if kv_cache is not None else None
            if self.grad_checkpointing and self.training and cache is None:
                x, nc = checkpoint(blk, x, cos, sin, task_ids, None, use_reentrant=False)
            else:
                x, nc = blk(x, cos, sin, task_ids, cache)
            new_caches.append(nc)
        return self.norm(x), (new_caches if kv_cache is not None else None)


def count_params(model: nn.Module) -> int:
    seen, total = set(), 0
    for p in model.parameters():          # tied weights counted once
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def estimate_train_memory_gb(n_params: int, cfg: ModelConfig, batch: int, seq: int, amp: bool = True) -> float:
    """Rough VRAM estimate: weights+grads+AdamW states (16 B/param in fp32 master)
    plus activations (~ 34 * B * T * d * L bytes in mixed precision)."""
    states = n_params * 16
    acts = 34 * batch * seq * cfg.d_model * cfg.n_layers * (1 if amp else 2)
    logits = batch * seq * cfg.vocab_size * (2 + 4)
    return (states + acts + logits) / 1e9
