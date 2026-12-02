"""Exact parameter counts, active parameters (MoE), FLOPs per token and KV-cache memory for a ModelConfig.

Counts come from instantiating the model (no hand formulas for parameters). FLOPs use the standard
approximation 2 * active_non_embedding_params per token for the matmuls plus 2 * L * ctx * d for attention
scores/values (window-limited for local layers), forward only; training is about 3x forward.
"""
from __future__ import annotations

from krishna.config import ModelConfig


def report(cfg: ModelConfig, ctx: int | None = None) -> dict:
    from krishna.model.friendlm import FriendLM
    from krishna.model.transformer import MoE
    ctx = ctx or cfg.max_seq_len
    m = FriendLM(cfg)
    total = m.num_params()
    emb = m.backbone.tok_emb.weight.numel()
    inactive = 0
    for b in m.backbone.blocks:
        if isinstance(b.ffn, MoE):
            per_expert = sum(p.numel() for p in b.ffn.experts[0].parameters())
            inactive += per_expert * (len(b.ffn.experts) - b.ffn.k)
    active = total - inactive
    groups = {"embeddings (tied)": emb,
              "attention": sum(p.numel() for b in m.backbone.blocks for p in b.attn.parameters()),
              "feed-forward": sum(p.numel() for b in m.backbone.blocks for p in b.ffn.parameters()),
              "task adapters": sum(p.numel() for b in m.backbone.blocks for p in b.adapter.parameters()),
              "memory": sum(p.numel() for p in m.memory.parameters()) if m.memory is not None else 0,
              "mtp heads": sum(p.numel() for p in m.mtp_heads.parameters()),
              "reasoner": sum(p.numel() for p in m.reasoner.parameters()) if m.reasoner is not None else 0,
              "brain": sum(p.numel() for p in m.brain.parameters()) if m.brain is not None else 0}
    hd = cfg.d_model // cfg.n_heads
    kv_bytes = 0
    attn_flops = 0
    for b in m.backbone.blocks:
        a = b.attn
        span = min(ctx, a.window) if a.window else ctx
        if a.mla:
            kv_bytes += a.wkv_down.out_features * 2                      # bf16 latent per token
        else:
            kv_bytes += 2 * cfg.n_kv_heads * hd * 2                      # K and V, bf16
        attn_flops += 2 * 2 * span * cfg.d_model                         # QK^T and AV
    mm_flops = 2 * (active - emb) + 2 * emb                              # lm_head matmul uses the tied embedding
    return {"total_params": total, "active_params": active, "embedding_params": emb, "groups": groups,
            "flops_per_token_fwd": mm_flops + attn_flops, "kv_cache_bytes_per_token": kv_bytes,
            "kv_cache_mb_at_ctx": round(kv_bytes * ctx / 1e6, 3), "ctx": ctx,
            "attention": cfg.attn_type + (f" + sliding window {cfg.sliding_window}" if cfg.sliding_window else ""),
            "complexity": "O(T*w) local / O(T^2) global attention" if cfg.sliding_window else "O(T^2) attention"}
