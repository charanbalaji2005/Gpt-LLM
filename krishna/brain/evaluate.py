"""Reasoning evaluation: UNAIDED neural accuracy and TOOL-ASSISTED accuracy, always reported separately.

Held-out test split only (never trained on). Answers are extracted from the generated text:
  reasoning  StrategyQA ("... So the answer is yes.")      -> yes/no
             OpenBookQA / CommonsenseQA ("The answer is B) ...") -> option letter
  math       GSM8K-style ("... The answer is 72.")          -> final number
Tool-assisted math runs the verified SymPy engine on the question; it measures the SYSTEM, not the network.
Also measured: reasoning depth used, latency, peak VRAM.
"""
from __future__ import annotations

import json
import random
import re
import time

import torch

from krishna.config import PROCESSED_DIR

_YN = re.compile(r"\banswer is (yes|no)\b", re.I)
_MC = re.compile(r"\banswer is \(?([A-E])\)", re.I)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _last_number(text: str) -> float | None:
    m = _NUM.findall(text.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def extract(task: str, reference: str, text: str):
    """Return (gold, predicted) in a comparable form, or (None, None) if the item is not scorable."""
    if task == "reasoning":
        g = _YN.search(reference)
        if g:
            p = _YN.search(text) or re.search(r"^\W*(yes|no)\b", text, re.I)
            return g.group(1).lower(), (p.group(1).lower() if p else None)
        g = _MC.search(reference)
        if g:
            p = _MC.search(text) or re.search(r"\b([A-E])\)", text)
            return g.group(1).upper(), (p.group(1).upper() if p else None)
        return None, None
    if task == "math":
        g = _last_number(reference)
        return (g, _last_number(text)) if g is not None else (None, None)
    return None, None


def load_items(task: str, split: str = "test", n: int = 200, seed: int = 0) -> list[dict]:
    p = PROCESSED_DIR / split / f"chat_{task}.jsonl"
    if not p.exists():
        return []
    items = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            m = r.get("messages", [])
            if len(m) >= 2 and m[-1]["role"] == "assistant":
                gold, _ = extract(task, m[-1]["content"], "")
                if gold is not None:
                    items.append({"messages": m[:-1], "reference": m[-1]["content"], "task": task})
    random.Random(seed).shuffle(items)
    return items[:n]


@torch.no_grad()
def evaluate_model(model, tok, tasks=("reasoning", "math"), n: int = 200, max_new_tokens: int = 128,
                   tools: bool = True, depth: int | None = None, log=print) -> dict:
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    dev = next(model.parameters()).device
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res: dict = {}
    for task in tasks:
        items = load_items(task, n=n)
        if not items:
            res[task] = {"error": "no scorable held-out items"}
            continue
        correct = answered = tool_correct = tool_answered = 0
        depths, lat, examples = [], [], []
        for it in items:
            ids, _ = tok.encode_chat(it["messages"], task=task, system=SYSTEM_PROMPT, add_generation_prompt=True)
            ids = ids[-(model.cfg.max_seq_len - max_new_tokens):]
            t0 = time.perf_counter()
            new, st = generate(model, ids, stop, GenConfig(max_new_tokens=max_new_tokens, temperature=0.0),
                               TASK_INDEX.get(task), None, None, banned)
            lat.append(time.perf_counter() - t0)
            if "reason_depth" in st:
                depths.append(st["reason_depth"])
            text = tok.decode(new)
            gold, pred = extract(task, it["reference"], text)
            answered += pred is not None
            ok = pred is not None and (abs(pred - gold) < 1e-6 if task == "math" else pred == gold)
            correct += ok
            if len(examples) < 5:
                examples.append({"question": it["messages"][-1]["content"][:200], "reference": it["reference"][:200],
                                 "model": text[:200], "correct": ok})
            if tools and task == "math":
                from krishna.tools.math_engine import MathError, solve_query
                try:
                    r = solve_query(it["messages"][-1]["content"])
                    v = _last_number(str(r.answer)) if r and r.verified else None
                except (MathError, Exception):
                    v = None
                tool_answered += v is not None
                tool_correct += v is not None and abs(v - gold) < 1e-6
        k = len(items)
        res[task] = {"n": k, "unaided_accuracy": round(correct / k, 4), "answer_extracted": round(answered / k, 4),
                     "mean_latency_s": round(sum(lat) / k, 4),
                     "mean_reason_depth": round(sum(depths) / len(depths), 3) if depths else None,
                     "examples": examples}
        if tools and task == "math":
            res[task]["tool_assisted_accuracy"] = round(tool_correct / k, 4)
            res[task]["tool_answered"] = round(tool_answered / k, 4)
        log(f"  {task}: unaided {correct}/{k}" + (f", tool-assisted {tool_correct}/{k}" if tools and task == "math" else ""))
    res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev.type == "cuda" else 0.0
    return res
