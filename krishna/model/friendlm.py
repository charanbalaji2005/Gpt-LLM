"""FriendLM = Transformer backbone + LSTM conversational memory (gated fusion).

How the hybrid works (turn by turn):
  1. The Transformer reads the current turn. Its input embeddings are mixed
     with the LSTM memory vector m through a learned gate g:
         x_t <- x_t + g_t * P(m),   g_t = sigmoid(W [x_t ; P(m)])
     so each token decides how much "conversation so far" it needs.
  2. After the turn, the final hidden states are mean-pooled into one vector
     and fed to an LSTMCell, which updates (h, c). h is the new memory m.
The LSTM is a *compressed* state, not a database: facts that must be exact
(your name, your project) are stored in the SQLite episodic memory instead.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import ModelConfig
from krishna.model.transformer import Transformer, count_params


class LSTMMemory(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.LSTMCell(d_model, hidden)
        self.proj = nn.Linear(hidden, d_model, bias=False)
        self.gate = nn.Linear(2 * d_model, d_model)
        nn.init.constant_(self.gate.bias, -2.0)   # start mostly closed: memory is opt-in, learned

    def init_state(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch, self.hidden, device=device)
        return z, z.clone()

    def fuse(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        m = self.proj(h)[:, None, :].expand_as(x)
        g = torch.sigmoid(self.gate(torch.cat([x, m], dim=-1)))
        return x + g * m

    def update(self, hidden_states, mask, state):
        """hidden_states (B,T,d), mask (B,T) of tokens belonging to the turn."""
        mask = mask.float().unsqueeze(-1)
        pooled = (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.cell(pooled, state)


class FriendLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = Transformer(cfg)
        self.memory = LSTMMemory(cfg.d_model, cfg.lstm_hidden) if cfg.use_lstm_memory else None

    def forward(self, idx, targets=None, loss_mask=None, task_ids=None, mem_state=None,
                kv_cache=None, start_pos: int = 0, return_hidden: bool = False):
        x = self.backbone.embed(idx, task_ids)
        if self.memory is not None and mem_state is not None:
            x = self.memory.fuse(x, mem_state[0])
        h, new_cache = self.backbone.run_blocks(x, task_ids, kv_cache, start_pos)
        logits = self.backbone.lm_head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   reduction="none").view_as(targets)
            m = loss_mask.float() if loss_mask is not None else (targets != -100).float()
            loss = (loss * m).sum() / m.sum().clamp(min=1.0)
        out = {"logits": logits, "loss": loss, "kv_cache": new_cache}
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
    def load(cls, path: Path, device="cpu") -> tuple["FriendLM", dict]:
        ck = torch.load(path, map_location=device, weights_only=False)
        model = cls(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        return model.to(device), ck.get("extra", {})

    def num_params(self) -> int:
        return count_params(self)
