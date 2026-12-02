"""Krishna Neural Brain modules on ONE shared language backbone (no second language model).

    CognitiveHeads   semantic comprehension (HCCE 1, 5): intent, emotion, dialogue act, reply length,
                     follow-up question, clarification need, complexity - from the backbone's state at the
                     reply boundary h_c (the <ASSISTANT><TASK> position: "what has been understood so far").
    ResponsePlanner  (HCCE 6) plan vector p = sum_k P(act=k) E_act[k] + P(len) E_len + P(follow) E_f + P(emo) E_emo,
                     added to the decoder's token embeddings of the REPLY: what to say is decided before how.
    GlobalWorkspace  (KNB 4) K learned workspace slots; recurrent cross-attention over module outputs
                     (understanding, plan, emotion, memory slots) weighted by each module's confidence
                     (information bottleneck: K small); reply tokens read it with gated cross-attention.
    ANCF             (KNB 5) per-token routing over neural modules in the residual stream:
                         s_i = w_i . RMSNorm(h) + b_i - lambda c_i,   p = softmax(s) (unavailable modules masked)
                         alpha = p (soft) or top-k renormalised (sparse)
                         z = h + sum_i alpha_i P_i(f_i(h))
                     modules: LSTM memory read, recurrent reasoner (RLRE), E small SwiGLU experts.
                     Losses: Switch-style load balance, expected computational cost; routing supervision is
                     available from intent labels. Utilisation is returned for monitoring.
    RelevanceVerifier (KNB G / HCCE 7) dual encoder: score(context h_c, reply r) = s * cos(f(h_c), g(r)),
                     trained with in-batch InfoNCE (other replies are negatives); used for candidate
                     reranking and as the metacognitive confidence signal. krishna.brain.hcce adds
                     context-dependent hard negatives, and a second instance (mem_scorer) for memory retrieval.

Identity at initialisation everywhere a module writes into the language stream (plan tables, expert output
projections, workspace read gate are zero), so a validated language model is unchanged until these
modules are trained. ANCF/workspace are an implementation of the PROPOSED algorithm; whether they help is
decided by the B0-B7 ablation, not assumed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.brain import labels as L
from krishna.config import ModelConfig
from krishna.model.transformer import RMSNorm


def _xattn(q_in, kv, wq, wk, wv, wo, heads: int, mask=None):
    B, T, D = q_in.shape
    S = kv.shape[1]
    hd = D // heads
    q = wq(q_in).view(B, T, heads, hd).transpose(1, 2)
    k = wk(kv).view(B, S, heads, hd).transpose(1, 2)
    v = wv(kv).view(B, S, heads, hd).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return wo(y.transpose(1, 2).reshape(B, T, D))


def _heads_for(d: int, want: int) -> int:
    return next(h for h in (want, 8, 4, 2, 1) if d % h == 0)


class CognitiveHeads(nn.Module):
    SPECS = {"intent": len(L.INTENTS), "emotion": len(L.EMOTIONS), "act": len(L.ACTS), "length": len(L.LENGTHS),
             "follow_up": 2, "clarify": 2, "complexity": len(L.COMPLEXITY)}

    def __init__(self, d: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.trunk = nn.Sequential(nn.Linear(d, d), nn.SiLU())
        self.heads = nn.ModuleDict({k: nn.Linear(d, n) for k, n in self.SPECS.items()})

    def forward(self, h_c: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(self.norm(h_c.float()))
        return {k: head(z) for k, head in self.heads.items()}


class ResponsePlanner(nn.Module):
    FIELDS = ("act", "length", "follow_up", "emotion")

    def __init__(self, d: int):
        super().__init__()
        self.tables = nn.ParameterDict({f: nn.Parameter(torch.zeros(CognitiveHeads.SPECS[f], d)) for f in self.FIELDS})

    def forward(self, logits: dict, gold: dict | None = None) -> torch.Tensor:
        """Soft plan from predicted distributions; with `gold` (teacher forcing) the known labels are used
        where present (label != -100)."""
        out = 0
        for f in self.FIELDS:
            p = torch.softmax(logits[f].float(), -1)
            if gold is not None and f in gold:
                g = gold[f]
                known = g >= 0
                onehot = F.one_hot(g.clamp(min=0), p.shape[-1]).float()
                p = torch.where(known[:, None], onehot, p)
            out = out + p @ self.tables[f]
        return out


class GlobalWorkspace(nn.Module):
    def __init__(self, d: int, slots: int = 4, iters: int = 2, heads: int = 4):
        super().__init__()
        self.slots, self.iters, self.heads = slots, iters, _heads_for(d, heads)
        self.init = nn.Parameter(torch.randn(slots, d) * 0.02)
        self.w_norm, self.s_norm, self.f_norm, self.r_norm = RMSNorm(d), RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.rq, self.rk, self.rv, self.ro = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.alpha = nn.Parameter(torch.zeros(1))                # read gate: identity at init
        for lin in (self.wq, self.wk, self.wv, self.wo, self.rq, self.rk, self.rv, self.ro):
            nn.init.normal_(lin.weight, 0.0, 0.02)

    def build(self, sources: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        """sources (B,S,D), confidence (B,S) in [0,1] -> workspace (B,K,D). Recurrent, weight-shared updates."""
        B = sources.shape[0]
        src = self.s_norm(sources.float()) * confidence.float().unsqueeze(-1)
        w = self.init.unsqueeze(0).expand(B, -1, -1).float()
        for _ in range(self.iters):
            w = w + _xattn(self.w_norm(w), src, self.wq, self.wk, self.wv, self.wo, self.heads)
            w = w + self.ffn(self.f_norm(w))
        return w

    def read(self, x: torch.Tensor, ws: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
        """x (B,T,D); pos_mask (B,T) True where the token may read (reply positions only: causal-safe)."""
        y = _xattn(self.r_norm(x), ws.to(x.dtype), self.rq, self.rk, self.rv, self.ro, self.heads)
        return x + torch.tanh(self.alpha).to(x.dtype) * y * pos_mask.unsqueeze(-1).to(x.dtype)

    def gate(self) -> float:
        return float(torch.tanh(self.alpha).abs())


class Expert(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w1, self.w3 = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)                  # P_i: into the shared latent space
        nn.init.zeros_(self.proj.weight)                         # identity at init

    def forward(self, h):
        z = self.norm(h)
        return self.proj(self.w2(F.silu(self.w1(z)) * self.w3(z)))


class ANCF(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.names = ["memory", "reasoner"] + [f"expert_{i}" for i in range(cfg.n_experts)]
        self.experts = nn.ModuleList(Expert(d, max(64, d // 2)) for _ in range(cfg.n_experts))
        self.norm = RMSNorm(d)
        self.router = nn.Linear(d, len(self.names))
        nn.init.normal_(self.router.weight, 0.0, 0.02)
        nn.init.zeros_(self.router.bias)
        # normalised computational cost c_i (relative to one backbone block), used in s_i = ... - lambda c_i
        reason_cost = float(max(1, cfg.reason_iters))
        cost = [0.15, reason_cost] + [0.25] * cfg.n_experts
        self.register_buffer("cost", torch.tensor(cost) / max(cost), persistent=False)
        self.lam, self.topk = cfg.ancf_cost_lambda, cfg.ancf_topk
        # ablation control (inference only): None = learned routing | "uniform" | ("fixed", module index)
        self.override = None

    def route(self, h: torch.Tensor, available: torch.Tensor):
        """h (B,T,D), available (N,) bool -> alpha (B,T,N), probs (B,T,N)."""
        if self.override is not None:
            N = len(self.names)
            if self.override == "uniform":
                w = available.float()
            else:
                w = torch.zeros(N, device=h.device)
                idx = self.override[1]
                w[idx if bool(available[idx]) else int(available.float().argmax())] = 1.0
            p = (w / w.sum()).expand(*h.shape[:2], N)
            return p, p
        s = self.router(self.norm(h).float()) - self.lam * self.cost
        s = s.masked_fill(~available, float("-inf"))
        p = torch.softmax(s, -1)
        if self.topk and self.topk < int(available.sum()):
            top = torch.topk(p, self.topk, dim=-1)
            a = torch.zeros_like(p).scatter_(-1, top.indices, top.values)
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-9)
        else:
            a = p
        return a, p

    def forward(self, h: torch.Tensor, mem_read=None, reason_fn=None, keep: tuple = ()):
        """keep: modules that must run even with zero weight (the reasoner when a KV cache is in use: its
        per-iteration caches must cover every position)."""
        dev = h.device
        available = torch.tensor([mem_read is not None, reason_fn is not None] + [True] * len(self.experts), device=dev)
        alpha, probs = self.route(h, available)
        out = h
        for i, name in enumerate(self.names):
            a = alpha[..., i]
            if not available[i] or (not self.training and name not in keep and float(a.max()) <= 0.0):
                continue                                         # sparse activation: skip unused modules
            if name == "memory":
                delta = mem_read(h) - h
            elif name == "reasoner":
                delta = reason_fn(h) - h
            else:
                delta = self.experts[i - 2](h)
            out = out + a.unsqueeze(-1).to(h.dtype) * delta
        N = len(self.names)
        top1 = F.one_hot(probs.argmax(-1), N).float()
        f = top1.mean((0, 1))
        pbar = probs.mean((0, 1))
        balance = N * (f * pbar).sum()                           # Switch-Transformer load-balancing loss
        cost = (alpha * self.cost).sum(-1).mean()
        stats = {"alpha_mean": alpha.mean((0, 1)).detach(), "top1_frac": f.detach(), "balance_loss": balance,
                 "cost_loss": cost, "probs": probs}
        return out, stats


class RelevanceVerifier(nn.Module):
    def __init__(self, d: int, k: int = 128):
        super().__init__()
        self.ctx = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, k))
        self.rep = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, k))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.calib = nn.Parameter(torch.tensor([1.0, 0.0]), requires_grad=False)   # Platt scaling (fitted later)
        self.register_buffer("trained", torch.zeros(1))          # set to 1 by krishna.brain.hcce.train_hcce

    def embed(self, h_c, r):
        return F.normalize(self.ctx(h_c.float()), dim=-1), F.normalize(self.rep(r.float()), dim=-1)

    def score(self, h_c, r):
        c, e = self.embed(h_c, r)
        return self.log_scale.exp() * (c * e).sum(-1)

    def prob(self, h_c, r):
        return torch.sigmoid(self.calib[0] * self.score(h_c, r) + self.calib[1])

    def infonce(self, h_c, r):
        c, e = self.embed(h_c, r)
        logits = self.log_scale.exp() * c @ e.T
        tgt = torch.arange(len(c), device=c.device)
        return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)), \
            (logits.argmax(-1) == tgt).float().mean()


class BrainModules(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = CognitiveHeads(d)
        self.planner = ResponsePlanner(d)
        self.workspace = GlobalWorkspace(d, cfg.workspace_slots, cfg.workspace_iters, cfg.n_heads)
        self.ancf = ANCF(cfg)
        self.verifier = RelevanceVerifier(d, cfg.verifier_dim)
        # HCCE 8: memory relevance (context state, stored fact); same dual-encoder form, trained with positive
        # and negative facts by krishna.brain.hcce. Reads the stream only, never writes into it.
        self.mem_scorer = RelevanceVerifier(d, cfg.verifier_dim)
        self.u_proj = nn.Linear(d, d, bias=False)                # understanding -> workspace source
        self.use_plan, self.use_workspace = True, True           # ablation switches (inference)
        self.emo_table = nn.Parameter(torch.randn(len(L.EMOTIONS), d) * 0.02)

    def sources(self, h_c, logits, plan, mem_slots=None):
        """Module outputs offered to the workspace, each with a confidence in [0,1]."""
        conf_u = torch.softmax(logits["intent"].float(), -1).max(-1).values
        conf_p = torch.softmax(logits["act"].float(), -1).max(-1).values
        pe = torch.softmax(logits["emotion"].float(), -1)
        src = [self.u_proj(h_c.float()), plan.float(), pe @ self.emo_table]
        conf = [conf_u, conf_p, pe.max(-1).values]
        S = torch.stack(src, 1)
        C = torch.stack(conf, 1)
        if mem_slots is not None:
            S = torch.cat([S, mem_slots.float()], 1)
            C = torch.cat([C, torch.ones(mem_slots.shape[:2], device=C.device)], 1)
        return S, C
