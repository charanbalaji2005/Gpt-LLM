"""Evaluation harness. Every number here is measured, never estimated.

lm_perplexity       held-out perplexity of a checkpoint
retrieval_metrics   Recall@K, MRR, nDCG@10 for BM25 / dense / hybrid
math_exact_match    GSM8K-style: unaided model vs tool-assisted, reported separately
ablation            B0..B7 system configurations on one shared eval set
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch


ABLATIONS = {   # name: (forced components or None for AHMRR, use_lstm, use_dense)
    "B0_transformer":        ((), False, False),
    "B1_transformer_lstm":   (("memory",), True, False),
    "B2_bm25_rag":           (("rag",), False, False),
    "B3_hybrid_rag":         (("rag",), False, True),
    "B4_lstm_rag":           (("memory", "rag"), True, True),
    "B5_reasoning_tools":    (("math", "code"), False, False),
    "B6_all_components":     (("memory", "rag", "web", "math", "code"), True, True),
    "B7_ahmrr_adaptive":     (None, True, True),
}


@torch.no_grad()
def lm_perplexity(model, split: str = "val", seq_len: int = 256, batches: int = 50, bs: int = 8, seed: int = 0):
    from krishna.training.data import PretrainDataset, collate
    random.seed(seed)
    ds = PretrainDataset(split, seq_len)
    model.eval()
    dev = next(model.parameters()).device
    losses = []
    for _ in range(batches):
        b = collate([ds[0] for _ in range(bs)])
        out = model(b["input_ids"].to(dev), targets=b["targets"].to(dev), loss_mask=b["loss_mask"].to(dev))
        losses.append(out["loss"].item())
    m = float(np.mean(losses))
    return {"split": split, "loss": m, "perplexity": math.exp(min(20, m)), "batches": batches}


def _qa_pairs(split: str, limit: int):
    from krishna.data.prepare import iter_processed
    pairs = []
    for r in iter_processed(split, "chat_"):
        if r.get("context"):
            pairs.append((r["messages"][0]["content"], r["context"]))
            if len(pairs) >= limit:
                break
    return pairs


def retrieval_metrics(tok, encoder=None, split: str = "test", limit: int = 500, ks=(1, 5, 10), device="cpu"):
    from krishna.rag.encoder import batch_encode
    from krishna.rag.index import Chunk, KnowledgeIndex
    pairs = _qa_pairs(split, limit) or _qa_pairs("test" if split == "val" else "val", limit)
    if not pairs:
        return {"error": "no (question, context) pairs in held-out data"}
    passages = list(dict.fromkeys(p for _, p in pairs))
    chunks = [Chunk(i, p, "eval", "eval", 0) for i, p in enumerate(passages)]
    emb = batch_encode(encoder, tok, passages, device).numpy() if encoder else None
    idx = KnowledgeIndex(chunks, emb)
    results = {}
    for mode in (["bm25"] + (["dense", "hybrid"] if encoder else [])):
        rr, rec, ndcg = [], {k: [] for k in ks}, []
        for q, gold in pairs:
            q_emb = batch_encode(encoder, tok, [q], device)[0].numpy() if encoder else None
            hits = idx.search(q, k=max(ks + (10,)), q_emb=q_emb, mode=mode)
            ranks = [h.chunk.text for h in hits]
            r = ranks.index(gold) + 1 if gold in ranks else None
            rr.append(1 / r if r else 0.0)
            ndcg.append(1 / math.log2(r + 1) if r and r <= 10 else 0.0)
            for k in ks:
                rec[k].append(1.0 if r and r <= k else 0.0)
        results[mode] = {"MRR": float(np.mean(rr)), "nDCG@10": float(np.mean(ndcg)),
                         **{f"Recall@{k}": float(np.mean(v)) for k, v in rec.items()}, "queries": len(pairs)}
    return results


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _final_number(text: str):
    if "####" in text:
        text = text.split("####")[-1]
    nums = _NUM.findall(text.replace(",", ""))
    return nums[-1].rstrip(".") if nums else None


def math_exact_match(engine, split: str = "test", limit: int = 100):
    """Unaided: the model's own reply. Tool-assisted: deterministic tool output (when the tool fires)."""
    from krishna.data.prepare import iter_processed
    items = [r for r in iter_processed(split, "chat_math")][:limit]
    if not items:
        return {"error": f"no math items in {split}"}
    unaided = assisted = tool_fired = 0
    for r in items:
        q, gold = r["messages"][0]["content"], _final_number(r["messages"][1]["content"])
        resp = engine.respond(q, force=("math",))
        engine.reset()
        model_ok = _final_number(resp.text) == gold
        unaided += model_ok
        t = next((x for x in resp.tools if x.tool == "math" and x.verified), None)
        if t:
            tool_fired += 1
            assisted += _final_number(t.summary) == gold   # verified tool answer takes precedence
        else:
            assisted += model_ok                           # tool did not fire -> model answer stands
    n = len(items)
    return {"items": n, "unaided_exact_match": unaided / n, "tool_assisted_exact_match": assisted / n,
            "tool_coverage": tool_fired / n}


def build_eval_set(per_task: int = 30, split: str = "test", seed: int = 0) -> list[dict]:
    from krishna.data.prepare import iter_processed
    by_task: dict[str, list] = {}
    for r in iter_processed(split, "chat_"):
        t = r.get("task", "friendly")
        if len(by_task.setdefault(t, [])) < per_task * 5:
            by_task[t].append({"question": r["messages"][0]["content"], "answer": r["messages"][1]["content"],
                               "task": t})
    rnd = random.Random(seed)
    out = []
    for t, xs in by_task.items():
        rnd.shuffle(xs)
        out += xs[:per_task]
    return out


def _correct(pred: str, gold: str, task: str) -> bool:
    if task == "math":
        return _final_number(pred) == _final_number(gold)
    g = set(re.findall(r"\w+", gold.lower()))
    p = set(re.findall(r"\w+", pred.lower()))
    return bool(g) and len(g & p) / len(g) >= 0.5        # token-recall proxy; pair with human eval


def ablation(engine_factory, eval_set: list[dict], configs: list[str] | None = None, save_dev: Path | None = None,
             log=print) -> dict:
    """Runs each configuration on the same eval set; returns real measured metrics."""
    results, dev_rows = {}, {}
    for name in configs or list(ABLATIONS):
        force, use_lstm, use_dense = ABLATIONS[name]
        eng = engine_factory()
        if not use_dense:
            eng.encoder = None
        if not use_lstm and eng.model is not None:
            eng.lstm_state = None
        correct, tool_ok, lat, comps = 0, 0, [], []
        for ex in eval_set:
            t = time.perf_counter()
            r = eng.respond(ex["question"], force=force)
            lat.append(time.perf_counter() - t)
            ok = _correct(r.text, ex["answer"], ex["task"])
            tok = any(x.verified for x in r.tools if x.verified is not None and _correct(x.summary, ex["answer"], ex["task"]))
            correct += ok
            tool_ok += ok or tok
            comps.append(r.strategy)
            row = dev_rows.setdefault(ex["question"], {"probs": r.probs, "flags": eng.router.rule.flags(ex["question"]),
                                                       "outcomes": {}})
            row["outcomes"][r.strategy] = {"correct": int(ok or tok), "latency_s": lat[-1]}
            eng.history = []
            if use_lstm and eng.model is not None and eng.model.memory is not None:
                eng.lstm_state = eng.model.memory.init_state(1, eng.device)
            elif eng.model is not None:
                eng.lstm_state = None
        n = max(1, len(eval_set))
        results[name] = {"model_correct": correct / n, "model_or_tool_correct": tool_ok / n,
                         "latency_mean_s": float(np.mean(lat)), "latency_p95_s": float(np.percentile(lat, 95)),
                         "strategies": {s: comps.count(s) for s in set(comps)}, "n": len(eval_set)}
        log(f"{name}: {results[name]}")
    if save_dev:
        with open(save_dev, "w", encoding="utf-8") as f:
            for row in dev_rows.values():
                f.write(json.dumps(row) + "\n")
    return results

