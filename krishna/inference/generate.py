"""Autoregressive generation with KV cache, streaming and the usual samplers."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from krishna.model.friendlm import FriendLM


@dataclass
class GenConfig:
    max_new_tokens: int = 160
    temperature: float = 0.8      # 0 -> greedy
    top_k: int = 40
    top_p: float = 0.92
    repetition_penalty: float = 1.15
    seed: int | None = None
    min_new_tokens: int = 1       # stop tokens are masked until this many tokens exist (no empty replies)
    penalize_prompt: bool = False # True = also penalise prompt tokens (old behaviour: punished words the
                                  # user just said, e.g. a greeting could not echo 'hi')


# Task-specific decoding: precise tasks decode near-greedily, chat keeps diversity.
TASK_DECODING = {
    "math": {"temperature": 0.0, "max_new_tokens": 96},
    "code": {"temperature": 0.2, "top_p": 0.9, "max_new_tokens": 256, "repetition_penalty": 1.05},
    "dsa": {"temperature": 0.2, "top_p": 0.9, "max_new_tokens": 256, "repetition_penalty": 1.05},
    "information": {"temperature": 0.5},
    "reasoning": {"temperature": 0.4},
}


def task_config(base: GenConfig, task: str | None) -> GenConfig:
    """Overlay the task policy on the user's config (an explicit seed always survives)."""
    return GenConfig(**{**base.__dict__, **TASK_DECODING.get(task or "", {})})


def sample_next(logits: torch.Tensor, prev: list[int], g: GenConfig, gen=None) -> int:
    logits = logits.float().clone()
    if g.repetition_penalty != 1.0 and prev:
        idx = torch.tensor(sorted(set(prev[-256:])), device=logits.device)
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / g.repetition_penalty, vals * g.repetition_penalty)
    if g.temperature <= 0:
        return int(logits.argmax())
    logits = logits / g.temperature
    if g.top_k:
        kth = torch.topk(logits, min(g.top_k, logits.numel())).values[-1]
        logits[logits < kth] = -float("inf")
    probs = torch.softmax(logits, -1)
    if g.top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cut = torch.cumsum(sp, -1) - sp > g.top_p      # keep smallest set with mass >= top_p
        sp[cut] = 0
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen))


class StreamDecoder:
    """UTF-8-safe streaming detokenizer.

    Byte-level BPE splits multi-byte characters (Hindi, Telugu, emoji, curly quotes) across tokens.
    Decoding ONE token at a time therefore yields U+FFFD fragments, which (a) show garbage and
    (b) crash Windows consoles with a cp1252/cp850 encoding - the old 'empty reply, then the CLI
    exits' bug. This decodes the whole reply so far and emits only the new, complete suffix."""

    def __init__(self, tok):
        self.tok, self.ids, self.emitted = tok, [], 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        stable = text.rstrip("�")          # hold back an unfinished multi-byte character
        out = stable[self.emitted:] if len(stable) > self.emitted else ""
        self.emitted = max(self.emitted, len(stable))
        return out

    def flush(self) -> str:
        text = self.tok.decode(self.ids)
        out = text[self.emitted:]
        self.emitted = len(text)
        return out


@torch.no_grad()
def generate(model: FriendLM, prompt_ids: list[int], stop_ids: set[int], g: GenConfig,
             task_id: int | None = None, mem_state=None, on_token=None, banned_ids: set[int] | None = None,
             cond: dict | None = None):
    """Returns (new_ids, stats). on_token(id) is called per token for streaming."""
    model.eval()
    device = next(model.parameters()).device
    max_ctx = model.cfg.max_seq_len
    prompt_ids = prompt_ids[-(max_ctx - g.max_new_tokens):]      # keep the most recent context
    gen = torch.Generator(device=device).manual_seed(g.seed) if g.seed is not None else None
    tid = torch.tensor([task_id], device=device) if task_id is not None else None
    cache = model.empty_cache()
    t0 = time.perf_counter()
    x = torch.tensor(prompt_ids, device=device)[None]
    out = model(x, task_ids=tid, mem_state=mem_state, kv_cache=cache, start_pos=0, cond=cond)
    # reasoning engine: the prompt runs all iterations; the reply uses the depth the prompt needed
    depth = math.ceil(out["reason_ponder_last"]) if "reason_ponder_last" in out else None
    ttft = None
    new: list[int] = []
    pos = len(prompt_ids)
    for step in range(g.max_new_tokens):
        logits = out["logits"][0, -1].float().clone()
        if banned_ids:
            logits[list(banned_ids)] = -float("inf")
        if step < g.min_new_tokens and stop_ids:      # no empty / truncated replies (premature EOS)
            logits[list(stop_ids)] = -float("inf")
        nxt = sample_next(logits, (prompt_ids + new) if g.penalize_prompt else new, g, gen)
        if ttft is None:
            ttft = time.perf_counter() - t0
        if nxt in stop_ids:
            break
        new.append(nxt)
        if on_token:
            on_token(nxt)
        if pos >= max_ctx * 2 - 1:
            break
        out = model(torch.tensor([[nxt]], device=device), task_ids=tid, mem_state=mem_state,
                    kv_cache=out["kv_cache"], start_pos=pos, reason_depth=depth, cond=cond)
        pos += 1
    dt = time.perf_counter() - t0
    stats = {"ttft_s": ttft or dt, "total_s": dt, "tokens": len(new), "tok_per_s": len(new) / max(dt, 1e-6)}
    if depth is not None:
        stats["reason_depth"] = depth
    return new, stats
