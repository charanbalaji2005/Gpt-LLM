"""Confidence calibration (spec 29): ECE, Brier score, reliability bins, selective prediction.

`evaluate_answer_confidence` measures how well the model's OWN token probability predicts correctness on
VERIFIABLE held-out tasks (self-play generators). This quantifies the gap the spec warns about: token probability
is not evidence of correctness, and ECE says by how much it is wrong.
"""
from __future__ import annotations

import math

import torch


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    n = len(conf)
    if n == 0:
        return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            tot += len(idx) / n * abs(acc - avg)
    return tot


def brier(conf: list[float], correct: list[bool]) -> float:
    return sum((c - float(y)) ** 2 for c, y in zip(conf, correct)) / max(1, len(conf))


def reliability(conf: list[float], correct: list[bool], bins: int = 10) -> list[dict]:
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if lo < c <= hi or (b == 0 and c == 0.0)]
        if idx:
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx),
                        "accuracy": round(sum(correct[i] for i in idx) / len(idx), 4),
                        "confidence": round(sum(conf[i] for i in idx) / len(idx), 4)})
    return out


def selective(conf: list[float], correct: list[bool], thresholds=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    """Accuracy and coverage when answering only above a confidence threshold (the rest abstain)."""
    out = []
    for t in thresholds:
        idx = [i for i, c in enumerate(conf) if c >= t]
        out.append({"threshold": t, "coverage": round(len(idx) / max(1, len(conf)), 4),
                    "accuracy": round(sum(correct[i] for i in idx) / len(idx), 4) if idx else None})
    return out


@torch.no_grad()
def evaluate_answer_confidence(model, tok, n: int = 200, difficulty: int = 1, domains=None, seed: int = 4242,
                               max_new_tokens: int = 48) -> dict:
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    from krishna.training.selfplay import task_batch, verify
    dev = next(model.parameters()).device
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    conf, ok = [], []
    for t in task_batch(n, difficulty, domains, seed=seed):
        ids, _ = tok.encode_chat([{"role": "user", "content": t.prompt}], task="reasoning", system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        new, _ = generate(model, ids, stop, GenConfig(max_new_tokens=max_new_tokens, temperature=0.0),
                          TASK_INDEX["reasoning"], None, None, banned)
        text = tok.decode(new)
        if new:
            x = torch.tensor(ids + new, device=dev)[None]
            lp = torch.log_softmax(model(x[:, :-1])["logits"].float(), -1)[0, len(ids) - 1:]
            tl = lp.gather(-1, torch.tensor(new, device=dev)[:, None]).squeeze(-1)
            c = math.exp(float(tl.mean()))                       # geometric-mean token probability
        else:
            c = 0.0
        conf.append(c)
        ok.append(verify(t, text)[0] >= 1.0)
    return {"n": n, "accuracy": round(sum(ok) / max(1, n), 4), "mean_confidence": round(sum(conf) / max(1, n), 4),
            "ece": round(ece(conf, ok), 4), "brier": round(brier(conf, ok), 4), "reliability": reliability(conf, ok),
            "selective": selective(conf, ok),
            "note": "confidence = geometric-mean token probability of the model's own answer; correctness from "
                    "deterministic checkers on held-out generated tasks"}
