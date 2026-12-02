"""Recurrent Latent Reasoning Engine (RLRE): iterative refinement of token states inside the Transformer.

    h_0     = residual stream entering layer k of the shared language backbone (x = h_0)
    h_{t+1} = h_t + g * ( B( h_t + e_t + P x ) - ( h_t + e_t + P x ) ) [+ memory read]      t = 0..T-1
    p_t     = sigmoid( w . RMSNorm(h_{t+1}) + b )                                              halting
    y       = sum_t  w_t h_{t+1}     (ACT, Graves 2016: w_t = p_t until the cumulative sum reaches 1-eps,
                                      the remainder R goes to the last step N)
    ponder  = N + R                  (added to the loss as  lambda * ponder: thinking has a cost)

B is ONE Transformer block (causal self-attention + SwiGLU) whose weights are shared by every iteration,
e_t a learned iteration embedding, P an input-injection projection, g = tanh(beta) with beta = 0 at
initialisation: the engine starts as an exact identity, so adding it to a trained language model changes
nothing until training shows that extra computation helps. mode="fixed" always uses the last iteration
(fixed-depth baseline B1); mode="act" learns per-token depth (B2).

Causality is preserved: B uses causal attention; iteration t of token i only attends to iteration-t states
of tokens <= i. Each iteration has its own KV cache, so incremental decoding equals a full forward pass.

Inference depth: a prompt is processed with all T_max iterations (filling every iteration's cache). The
decoder then uses depth D = ceil(ponder of the last prompt token) for the reply's tokens (per-reply adaptive
depth; ACT weights are truncated at D). Depth is a measured, logged quantity - it is never shown as
"thoughts". Whether more iterations help must be established by the B0/B1/B2 ablation, not assumed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from krishna.config import ModelConfig
from krishna.model.transformer import Block, RMSNorm


class RecurrentReasoner(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.max_iters = cfg.reason_iters
        self.min_iters = max(1, min(cfg.reason_min_iters, cfg.reason_iters))
        self.mode = cfg.reason_mode
        self.eps = 0.01
        self.block = Block(cfg)                                    # shared across iterations
        self.iter_emb = nn.Parameter(torch.zeros(self.max_iters, cfg.d_model))
        self.inject = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.halt_norm = RMSNorm(cfg.d_model)
        self.halt = nn.Linear(cfg.d_model, 1)
        self.beta = nn.Parameter(torch.zeros(1))                   # tanh(0) = 0 -> identity at init
        nn.init.normal_(self.iter_emb, 0.0, 0.02)
        nn.init.normal_(self.inject.weight, 0.0, 0.02)
        nn.init.normal_(self.halt.weight, 0.0, 0.02)
        nn.init.zeros_(self.halt.bias)
        for n, p in self.block.named_parameters():                 # same scaled init as the backbone
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))
            elif p.dim() >= 2 and "adapter" not in n:
                nn.init.normal_(p, 0.0, 0.02)

    def gate(self) -> float:
        return float(torch.tanh(self.beta).abs())

    def forward(self, x, cos, sin, task_ids=None, caches=None, mem_read=None, depth: int | None = None):
        """x (B,T,D). caches: list of max_iters (k,v) tuples or None. Returns (y, new_caches, stats)."""
        T_it = self.max_iters if depth is None else max(1, min(depth, self.max_iters))
        g = torch.tanh(self.beta).to(x.dtype)
        inj = self.inject(x)
        h = x
        states, halts, new_caches = [], [], []
        for t in range(T_it):
            z = h + self.iter_emb[t].to(x.dtype) + inj
            cache = caches[t] if caches is not None else None
            z2, nc = self.block(z, cos, sin, task_ids, cache)
            h = h + g * (z2 - z)
            if mem_read is not None:
                h = mem_read(h)
            states.append(h)
            halts.append(torch.sigmoid(self.halt(self.halt_norm(h)).float()).squeeze(-1))   # (B,T)
            new_caches.append(nc)
        if caches is not None and len(caches) > T_it:          # keep deeper caches untouched (unused now)
            new_caches += list(caches[T_it:])
        S = torch.stack(states, 0)                               # (I,B,T,D)
        if self.mode == "fixed":
            y = S[-1]
            ponder = torch.full(x.shape[:2], float(T_it), device=x.device)
            n_used = ponder
        else:
            w, ponder, n_used = self.act_weights(torch.stack(halts, 0))
            y = (w.to(S.dtype).unsqueeze(-1) * S).sum(0)
        stats = {"ponder": ponder, "iters": n_used, "depth_run": T_it, "halts": torch.stack(halts, 0)}
        return y, (new_caches if caches is not None else None), stats

    def act_weights(self, p: torch.Tensor):
        """p (I,B,T) halting probabilities -> ACT weights (I,B,T), ponder cost N+R (B,T), N (B,T)."""
        I = p.shape[0]
        p = p.clone()
        p[: self.min_iters - 1] = 0.0                            # at least min_iters iterations
        thresh = 1.0 - self.eps
        cum = torch.zeros_like(p[0])
        running = torch.ones_like(p[0], dtype=torch.bool)
        w = torch.zeros_like(p)
        n = torch.zeros_like(p[0])
        rem = torch.zeros_like(p[0])
        for t in range(I):
            last = t == I - 1
            halts_now = running & ((cum + p[t] > thresh) | torch.tensor(last, device=p.device))
            r = (1.0 - cum).clamp(min=0.0)
            w[t] = torch.where(halts_now, r, torch.where(running, p[t], torch.zeros_like(r)))
            rem = torch.where(halts_now, r, rem)
            n = n + running.float()
            cum = cum + torch.where(running & ~halts_now, p[t], torch.zeros_like(r))
            running = running & ~halts_now
        return w, n + rem, n
