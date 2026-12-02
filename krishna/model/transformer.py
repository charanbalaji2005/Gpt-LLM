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


def _attn_mask(T: int, past: int, offset: int, k_len: int, window: int, device):
    """Boolean (T, k_len) mask: query i (absolute past+i) may see key j (absolute offset+j) iff
    key <= query and, with a sliding window, key > query - window."""
    q = torch.arange(T, device=device)[:, None] + past
    k = torch.arange(k_len, device=device)[None, :] + offset
    m = k <= q
    if window:
        m = m & (k > q - window)
    return m


class Attention(nn.Module):
    """Causal self-attention with configurable variants (ModelConfig.attn_type / sliding_window):
       gqa  grouped-query attention; n_kv_heads == n_heads is standard MHA, n_kv_heads == 1 is MQA
       mla  multi-head LATENT attention: K and V are re-expanded from a small per-token latent c = W_down x
            (rank kv_latent_dim). The KV cache stores only c -> compressed KV cache; RoPE is applied to the
            re-expanded keys at their absolute positions.
       sliding_window > 0: local attention over the last `window` tokens; every `global_every`-th layer stays
            global (local + global attention). Local layers keep only the last `window` keys in their cache."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads, self.n_kv = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.mla = cfg.attn_type == "mla"
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        if self.mla:
            r = cfg.kv_latent_dim or max(32, cfg.d_model // 4)
            self.wkv_down = nn.Linear(cfg.d_model, r, bias=False)
            self.kv_norm = RMSNorm(r)
            self.wk_up = nn.Linear(r, cfg.n_kv_heads * self.head_dim, bias=False)
            self.wv_up = nn.Linear(r, cfg.n_kv_heads * self.head_dim, bias=False)
        else:
            self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
            self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        is_global = cfg.global_every and (layer_idx + 1) % cfg.global_every == 0
        self.window = cfg.sliding_window if (cfg.sliding_window > 0 and not is_global) else 0

    def _past(self, cache):
        """-> (cached length, absolute offset of the first cached key)."""
        if cache is None or cache[0] is None:
            return 0, 0
        n = cache[0].shape[1] if self.mla else cache[0].shape[2]
        off = cache[2] if len(cache) > 2 else 0
        return n, off

    def forward(self, x, cos, sin, cache=None, rope_all=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        n_cached, offset = self._past(cache)
        past = offset + n_cached                                   # absolute position of the first new token
        if self.mla:
            c = self.kv_norm(self.wkv_down(x))
            c_all = torch.cat([cache[0], c], dim=1) if n_cached else c
            L = c_all.shape[1]
            k = self.wk_up(c_all).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.wv_up(c_all).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
            ca, sa = rope_all
            k = apply_rope(k, ca[offset:offset + L], sa[offset:offset + L])
            new_cache = (c_all, None) if cache is not None else None
        else:
            k = self.wk(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.wv(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            k = apply_rope(k, cos, sin)
            if n_cached:
                k = torch.cat([cache[0], k], dim=2)
                v = torch.cat([cache[1], v], dim=2)
            new_cache = None
            if cache is not None:
                if self.window and k.shape[2] > self.window:       # compressed cache for local layers
                    drop = k.shape[2] - self.window
                    new_cache = (k[:, :, drop:], v[:, :, drop:], offset + drop)
                else:
                    new_cache = (k, v, offset) if offset else (k, v)
        rep = self.n_heads // self.n_kv                            # GQA: share each K/V head with `rep` Q heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        k_len = k.shape[2]
        if self.window == 0 and n_cached == 0 and offset == 0:
            mask, causal = None, True
        elif self.window == 0 and T == 1:
            mask, causal = None, False                             # one new token may see everything before it
        else:
            mask, causal = _attn_mask(T, past, offset, k_len, self.window, x.device), False
        # PyTorch fused attention (FlashAttention / memory-efficient kernel when available)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1)), new_cache


class SelectiveSSM(nn.Module):
    """Selective state-space mixer (Mamba-inspired; Gu & Dao 2023), an OPTIONAL replacement for attention.

        x, z = split(W_in u);  x = SiLU(causal depthwise conv(x))
        dt = softplus(W_dt (W_x x)_dt);  B, C = (W_x x)_B, (W_x x)_C          (input-dependent = "selective")
        h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t ;  y_t = C_t . h_t + D * x_t
        out = W_out (y * SiLU(z))
    A = -exp(A_log) is diagonal (d_inner x d_state). The scan is sequential (a reference implementation, no fused
    kernel: correct but slower than attention at short lengths). Generation cache = (conv window, state h): O(1)
    memory per token instead of a growing KV cache."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.d_inner, self.d_state, self.k = cfg.ssm_expand * d, cfg.ssm_state, cfg.ssm_conv
        self.dt_rank = max(1, d // 16)
        self.in_proj = nn.Linear(d, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, self.k, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, self.d_state + 1, dtype=torch.float).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d, bias=False)
        with torch.no_grad():                                   # dt initialised in [1e-3, 1e-1] (log-uniform)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, u, cos=None, sin=None, cache=None, rope_all=None):
        B, T, _ = u.shape
        x, z = self.in_proj(u).chunk(2, dim=-1)
        xt = x.transpose(1, 2)                                  # (B, d_inner, T)
        prev = cache[0] if (cache is not None and cache[0] is not None) else \
            torch.zeros(B, self.d_inner, self.k - 1, device=u.device, dtype=xt.dtype)
        xc = torch.cat([prev.to(xt.dtype), xt], dim=-1)
        x = F.silu(self.conv(xc)).transpose(1, 2)               # causal: kernel only sees past + current
        conv_state = xc[:, :, -(self.k - 1):]
        dbc = self.x_proj(x)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).float()               # (B, T, d_inner)
        A = -torch.exp(self.A_log.float())                      # (d_inner, d_state)
        h = cache[1].float() if (cache is not None and cache[1] is not None) else \
            torch.zeros(B, self.d_inner, self.d_state, device=u.device)
        xf, Bf, Cf = x.float(), Bm.float(), Cm.float()
        ys = []
        for t in range(T):
            dA = torch.exp(dt[:, t, :, None] * A)               # (B, d_inner, d_state)
            h = dA * h + dt[:, t, :, None] * Bf[:, t, None, :] * xf[:, t, :, None]
            ys.append((h * Cf[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + xf * self.D
        out = self.out_proj((y.to(u.dtype)) * F.silu(z))
        new_cache = (conv_state, h) if cache is not None else None
        return out, new_cache


def _ffn_hidden(cfg: ModelConfig) -> int:
    hidden = int(cfg.ffn_mult * cfg.d_model)
    return 64 * ((hidden + 63) // 64)                              # multiple of 64: faster matmuls on GPU


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig, hidden: int | None = None, glu: str = "swiglu"):
        super().__init__()
        hidden = hidden or _ffn_hidden(cfg)
        self.act = {"swiglu": F.silu, "geglu": F.gelu, "reglu": F.relu}[glu]
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(self.act(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """Sparse mixture-of-experts feed-forward layer (ModelConfig.ffn_type="moe").

    Router logits -> softmax -> top-k experts per token (weights renormalised). Each expert only processes the
    tokens routed to it (sparse activation); during training an expert accepts at most
    capacity = ceil(capacity_factor * N * k / E) tokens (overflow tokens skip that expert; counted as dropped).
    An optional always-on shared expert carries common knowledge. Losses (in .last_aux): Switch load-balancing
    E * sum_e f_e P_e, router z-loss mean(logsumexp(logits)^2). Monitoring: per-expert utilisation, normalised
    routing entropy, dropped fraction, `collapsed` when utilisation entropy < 0.5 (most tokens on few experts).
    Specialisation (maths, code, ...) is NOT hard-coded: it can only emerge from training and must be measured."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        E = cfg.moe_experts
        self.k, self.cf = min(cfg.moe_topk, E), cfg.moe_capacity_factor
        h = max(64, 64 * ((_ffn_hidden(cfg) // max(1, cfg.moe_topk) + 63) // 64))
        self.router = nn.Linear(cfg.d_model, E, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg, h, cfg.glu) for _ in range(E))
        self.shared = SwiGLU(cfg, h, cfg.glu) if cfg.moe_shared else None
        self.last_aux: dict = {}

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        N, E = flat.shape[0], len(self.experts)
        logits = self.router(flat).float()
        probs = torch.softmax(logits, -1)
        topv, topi = torch.topk(probs, self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        cap = math.ceil(self.cf * N * self.k / E) if self.training and self.cf > 0 else N
        dropped, counts = 0, []
        for e, expert in enumerate(self.experts):
            hit = topi == e                                        # (N, k)
            rows = hit.any(-1).nonzero().flatten()
            counts.append(int(rows.numel()))
            if rows.numel() == 0:
                continue
            if rows.numel() > cap:
                dropped += int(rows.numel() - cap)
                rows = rows[:cap]
            w = (topv * hit).sum(-1)[rows].to(flat.dtype)
            out = out.index_add(0, rows, w[:, None] * expert(flat[rows]))
        if self.shared is not None:
            out = out + self.shared(flat)
        f = F.one_hot(topi[:, 0], E).float().mean(0)
        util = torch.tensor(counts, dtype=torch.float) / max(1, N * self.k)
        ent = -(util.clamp(min=1e-9) * util.clamp(min=1e-9).log()).sum() / math.log(E)
        self.last_aux = {"balance": E * (f * probs.mean(0)).sum(),
                         "z_loss": torch.logsumexp(logits, -1).pow(2).mean(),
                         "utilisation": util, "entropy": float(ent), "dropped_frac": dropped / max(1, N * self.k),
                         "collapsed": float(ent) < 0.5}
        return out.reshape(B, T, D)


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
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.attn_norm, self.ffn_norm = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        use_ssm = cfg.ssm_every > 0 and (layer_idx % cfg.ssm_every == cfg.ssm_every - 1)
        self.attn = SelectiveSSM(cfg) if use_ssm else Attention(cfg, layer_idx)   # token mixer
        use_moe = cfg.ffn_type == "moe" and (layer_idx % max(1, cfg.moe_every) == max(1, cfg.moe_every) - 1)
        self.ffn = MoE(cfg) if use_moe else SwiGLU(cfg, glu=cfg.glu)
        self.adapter = TaskAdapter(cfg.d_model, cfg.n_tasks)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, task_ids=None, cache=None, rope_all=None):
        a, new_cache = self.attn(self.attn_norm(x), cos, sin, cache, rope_all)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return self.adapter(x, task_ids), new_cache


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.task_emb = nn.Embedding(cfg.n_tasks, cfg.d_model)     # task conditioning signal
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                   # weight tying
        hd = cfg.d_model // cfg.n_heads
        cos, sin = rope_cache(int(cfg.max_seq_len * max(2.0, cfg.rope_scaling)), hd,
                              cfg.rope_theta * (cfg.rope_scaling if cfg.rope_scaling > 1 else 1.0))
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
        rope_all = (self.rope_cos, self.rope_sin) if self.cfg.attn_type == "mla" else None
        new_caches = []
        for i, blk in enumerate(self.blocks):
            if inject is not None and i == inject[0]:
                x = inject[1](x)
            cache = kv_cache[i] if kv_cache is not None else None
            if self.grad_checkpointing and self.training and cache is None:
                x, nc = checkpoint(blk, x, cos, sin, task_ids, None, rope_all, use_reentrant=False)
            else:
                x, nc = blk(x, cos, sin, task_ids, cache, rope_all)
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
