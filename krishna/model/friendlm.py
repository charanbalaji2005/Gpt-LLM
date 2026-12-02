"""FriendLM = Transformer backbone + recurrent (LSTM/GRU) conversational memory.

How the hybrid works (turn by turn), memory_type="xattn" (default since 2026-12-02):

  WRITE  after a turn, a learned query attends over the turn's final hidden states (attention pooling:
         the network chooses which words matter) -> one vector -> LSTMCell (or GRUCell) -> new state h.
  READ   h is projected to M memory slots. In the MIDDLE of the Transformer (where token states are
         already contextual) every token attends to those slots with gated cross-attention:
             x <- x + tanh(alpha) * CrossAttn(RMSNorm(x), slots)        alpha initialised to 0
         so the memory is an exact identity at initialisation and can never damage the language model
         before it has learned something useful; the Transformer decides per token what to read.

Why it replaced the old design (memory_type="gated_add", still loadable for old checkpoints): the old
memory mean-pooled a whole turn into one vector and ADDED it (sigmoid-gated, gate bias -2 => ~12% open)
to every input embedding. Measured on nano_memory: the LSTM state increased next-token divergence on
unrelated prompts and made replies worse (loops, wrong names). Mean pooling dilutes the content, and
perturbing every embedding from step 0 forces the backbone to compensate.

The recurrent state is a COMPRESSED summary of the conversation, not a database: exact facts (your name)
are stored in the SQLite episodic memory, and the recent turns are also in the prompt itself.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import ModelConfig
from krishna.model.transformer import RMSNorm, Transformer, count_params


class LSTMMemory(nn.Module):
    """LEGACY memory (memory_type="gated_add"): kept so checkpoints trained before 2026-12-02 still load."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.LSTMCell(d_model, hidden)
        self.proj = nn.Linear(hidden, d_model, bias=False)
        self.gate = nn.Linear(2 * d_model, d_model)
        nn.init.constant_(self.gate.bias, -2.0)

    def init_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch, self.hidden, device=device)
        return z, z.clone()

    def fuse(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        m = self.proj(h)[:, None, :].expand_as(x)
        g = torch.sigmoid(self.gate(torch.cat([x, m], dim=-1)))
        return x + g * m

    def update(self, hidden_states, mask, state):
        mask = mask.float().unsqueeze(-1)
        pooled = (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.cell(pooled, state)


class RecurrentMemory(nn.Module):
    """Attention-pooled write, LSTM/GRU recurrence, gated cross-attention read (see module docstring)."""

    def __init__(self, d_model: int, hidden: int, n_slots: int = 4, n_heads: int = 4, cell: str = "lstm"):
        super().__init__()
        assert cell in ("lstm", "gru")
        assert d_model % n_heads == 0
        self.hidden, self.n_slots, self.n_heads, self.cell_type = hidden, n_slots, n_heads, cell
        self.d_model = d_model
        # write
        self.pool_norm = RMSNorm(d_model)
        self.pool_query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.pool_key = nn.Linear(d_model, d_model, bias=False)
        self.cell = nn.LSTMCell(d_model, hidden) if cell == "lstm" else nn.GRUCell(d_model, hidden)
        # read
        self.to_slots = nn.Linear(hidden, n_slots * d_model)
        self.slot_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))          # tanh(0) = 0 -> identity at initialisation
        for lin in (self.pool_key, self.to_slots, self.wq, self.wk, self.wv, self.wo):
            nn.init.normal_(lin.weight, 0.0, 0.02)
        nn.init.zeros_(self.to_slots.bias)

    # ---------------------------------------------------------------- state
    def init_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch, self.hidden, device=device)
        return z, z.clone()          # GRU uses only [0]; the tuple keeps one interface for both cells

    def update(self, hidden_states: torch.Tensor, mask: torch.Tensor, state):
        """hidden_states (B,T,d), mask (B,T) of tokens belonging to the finished turn."""
        h = self.pool_norm(hidden_states.float())
        scores = (self.pool_key(h) @ self.pool_query) / math.sqrt(self.d_model)        # (B,T)
        scores = scores.masked_fill(~mask.bool(), float("-inf"))
        w = torch.softmax(scores, dim=-1).nan_to_num(0.0)
        pooled = (w.unsqueeze(-1) * h).sum(1)
        if self.cell_type == "lstm":
            return self.cell(pooled, (state[0].float(), state[1].float()))
        nh = self.cell(pooled, state[0].float())
        return nh, nh

    # ---------------------------------------------------------------- read
    def slots(self, state) -> torch.Tensor:
        B = state[0].shape[0]
        return self.slot_norm(self.to_slots(state[0]).view(B, self.n_slots, self.d_model))

    def read(self, x: torch.Tensor, state) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, D // self.n_heads
        mem = self.slots(state).to(x.dtype)                                            # (B,S,D)
        q = self.wq(self.q_norm(x)).view(B, T, H, hd).transpose(1, 2)
        k = self.wk(mem).view(B, self.n_slots, H, hd).transpose(1, 2)
        v = self.wv(mem).view(B, self.n_slots, H, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)                                    # no mask: slots are past
        y = self.wo(y.transpose(1, 2).reshape(B, T, D))
        return x + torch.tanh(self.alpha).to(x.dtype) * y

    def gate_value(self) -> float:
        return float(torch.tanh(self.alpha).abs())


class FriendLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = Transformer(cfg)
        self.memory = None
        if cfg.use_lstm_memory:
            if cfg.memory_type == "gated_add":
                self.memory = LSTMMemory(cfg.d_model, cfg.lstm_hidden)
            else:
                heads = next(h for h in (cfg.n_heads, 4, 2, 1) if cfg.d_model % h == 0)
                self.memory = RecurrentMemory(cfg.d_model, cfg.lstm_hidden, cfg.memory_slots, heads,
                                              cfg.memory_cell)
        self.reasoner = None
        if cfg.reason_iters > 0:
            from krishna.brain.reasoning import RecurrentReasoner
            self.reasoner = RecurrentReasoner(cfg)

    def empty_cache(self) -> list:
        """KV cache for generation: one entry per backbone block + one per reasoning iteration."""
        n = self.cfg.n_layers + (self.reasoner.max_iters if self.reasoner is not None else 0)
        return [(None, None)] * n

    @property
    def memory_layer(self) -> int:
        return self.cfg.n_layers // 2

    def forward(self, idx, targets=None, loss_mask=None, task_ids=None, mem_state=None,
                kv_cache=None, start_pos: int = 0, return_hidden: bool = False, reason_depth: int | None = None):
        x = self.backbone.embed(idx, task_ids)
        L = self.cfg.n_layers
        bb_cache = kv_cache[:L] if kv_cache is not None else None
        rs_cache = None
        if kv_cache is not None and self.reasoner is not None:
            rs_cache = list(kv_cache[L:]) + [(None, None)] * (self.reasoner.max_iters - len(kv_cache[L:]))
        mem_read = None
        if self.memory is not None and mem_state is not None:
            if isinstance(self.memory, LSTMMemory):
                x = self.memory.fuse(x, mem_state[0])
            else:
                mem_read = lambda h: self.memory.read(h, mem_state)  # noqa: E731
        holder: dict = {}
        inject = None
        if self.reasoner is not None:
            T = idx.shape[1]
            cos = self.backbone.rope_cos[start_pos:start_pos + T]
            sin = self.backbone.rope_sin[start_pos:start_pos + T]

            def inject_fn(h):
                if mem_read is not None:
                    h = mem_read(h)
                y, nc, st = self.reasoner(h, cos, sin, task_ids, rs_cache, mem_read, reason_depth)
                holder["cache"], holder["stats"] = nc, st
                return y
            inject = (self.memory_layer, inject_fn)
        elif mem_read is not None:
            inject = (self.memory_layer, mem_read)
        h, new_cache = self.backbone.run_blocks(x, task_ids, bb_cache, start_pos, inject=inject)
        if new_cache is not None and self.reasoner is not None:
            new_cache = list(new_cache) + list(holder.get("cache") or rs_cache)
        logits = self.backbone.lm_head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   reduction="none").view_as(targets)
            m = loss_mask.float() if loss_mask is not None else (targets != -100).float()
            loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        out = {"logits": logits, "loss": loss, "kv_cache": new_cache}
        if "stats" in holder:
            st = holder["stats"]
            out["ponder"] = st["ponder"].float().mean()
            out["reason_iters_last"] = float(st["iters"][:, -1].float().max())
            out["reason_ponder_last"] = float(st["ponder"][:, -1].float().max())
            out["reason_halts_last"] = [round(float(v), 4) for v in st["halts"][:, 0, -1]]
            out["reason_gate"] = self.reasoner.gate()
            out["aux_loss"] = self.cfg.ponder_weight * out["ponder"] if self.cfg.reason_mode == "act" else None
        if return_hidden:
            out["hidden"] = h
        return out

    # ------------------------------------------------------------ persistence
    def save(self, path: Path, extra: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from krishna.tokenizer.bpe import tokenizer_fingerprint
        extra = {**(extra or {})}
        extra.setdefault("tokenizer_fp", tokenizer_fingerprint())
        torch.save({"config": self.cfg.to_dict(), "model": self.state_dict(), "extra": extra}, path)
        try:  # safetensors copy for distribution (no pickle, safe to share)
            from safetensors.torch import save_model
            save_model(self, str(path.with_suffix(".safetensors")))
            path.with_suffix(".json").write_text(json.dumps(self.cfg.to_dict(), indent=2))
        except ImportError:
            pass

    @classmethod
    def load(cls, path: Path, device="cpu", overrides: dict | None = None) -> tuple["FriendLM", dict]:
        """overrides: config changes that ADD modules (e.g. reason_iters=4 on a trained language model).
        Weights of added modules keep their identity-at-init values; everything else must match exactly."""
        ck = torch.load(path, map_location=device, weights_only=False)
        conf = dict(ck["config"])
        if "memory_type" not in conf:          # saved before 2026-12-02: the old additive memory
            conf["memory_type"] = "gated_add"
        conf.update(overrides or {})
        model = cls(ModelConfig(**conf))
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("reasoner.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"checkpoint/model mismatch: missing {bad_missing[:5]}, unexpected {unexpected[:5]}")
        return model.to(device), ck.get("extra", {})

    def num_params(self) -> int:
        return count_params(self)
