"""KCIN contrastive response learning entry points (spec 15-18) on top of krishna/training/ccrl.py.

All mechanics live in ccrl.py (typed hard negatives, InfoNCE / margin / both, context-ablation evaluation, PMI
reranking); this module only resolves checkpoints by size and adds a per-negative-type evaluation so it is visible
WHICH kind of wrong reply the model still prefers.

Status: IMPLEMENTED and unit-tested on tiny CPU models. NOT yet trained or validated on a real checkpoint.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch

from krishna.training import ccrl as K


def parse_mix(spec: str | dict | None) -> dict | None:
    """'context_swap=0.5,entity_sub=0.5' | 'default' | dict | None (None = original CCRL negatives)."""
    if spec is None or isinstance(spec, dict):
        return spec
    if spec.strip().lower() in ("", "none", "original"):
        return None
    if spec.strip().lower() == "default":
        return dict(K.DEFAULT_NEG_MIX)
    out = {}
    for part in spec.split(","):
        name, _, w = part.partition("=")
        out[name.strip()] = float(w) if w else 1.0
    bad = set(out) - set(K.NEGATIVE_TYPES)
    if bad:
        raise ValueError(f"unknown negative types {sorted(bad)}; choose from {K.NEGATIVE_TYPES}")
    return out


def _paths(size, ckpt_dir, init, out_name):
    from krishna.kcin.rl import _resolve
    from krishna.config import CKPT_DIR
    ck = _resolve(size, ckpt_dir, init, stages=("sft",))
    out = Path(ckpt_dir or CKPT_DIR) / f"{size}_{out_name}"
    if out.resolve() == ck.parent.resolve():
        raise ValueError("output directory equals the init checkpoint directory; refusing to overwrite")
    return ck, out


def train_contrastive(size: str = "knb-tiny", steps: int = 2000, neg_mix: str | dict | None = "default",
                      loss: str = "infonce", margin: float = 0.2, batch: int = 8, k: int = 4, seq: int = 256,
                      lr: float = 5e-5, tau: float = 0.1, lam: float = 1.0, eval_every: int = 250, eval_n: int = 150,
                      max_lm_regress: float = 0.05, init: Path | None = None, ckpt_dir: Path | None = None,
                      out_name: str = "kcin_ccrl", tok=None, device: str = "auto", data_dir: Path | None = None,
                      tasks=K.DEFAULT_TASKS, seed: int = 1337, log=print) -> dict:
    """CCRL with typed negatives from `checkpoints/<size>_sft/best.pt`; saves `<size>_<out_name>/best.pt` only
    through train_ccrl's gate (held-out rank@1 up, LM loss within `max_lm_regress`). Init is never written."""
    from krishna.training.trainer import pick_device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    ck, out = _paths(size, ckpt_dir, init, out_name)
    dev = pick_device(device) if isinstance(device, str) else device
    mix = parse_mix(neg_mix)
    log(f"[kcin-ccrl] init {ck} -> {out} · negatives {mix or 'original'} · loss {loss}")
    res = K.train_ccrl(ck, tok, dev, out, steps=steps, batch=batch, k=k, seq=seq, lr=lr, tau=tau, lam=lam,
                       eval_every=eval_every, eval_n=eval_n, max_lm_regress=max_lm_regress, tasks=tasks,
                       seed=seed, log=log, data_dir=data_dir, neg_mix=mix, loss=loss, margin=margin)
    return {**res, "init": str(ck), "neg_mix": mix, "loss": loss}


@torch.no_grad()
def negative_type_accuracy(model, tok, device, split: str = "val", n: int = 100, k: int = 6, seq: int = 256,
                           lam: float = 0.5, mix: dict | None = None, tasks=K.DEFAULT_TASKS, seed: int = 3,
                           data_dir: Path | None = None) -> dict:
    """Per negative type: fraction of pairs where the true reply scores above that negative (plain likelihood),
    plus rank@1 among the candidates with plain likelihood (lam=0) and with PMI reranking (lam)."""
    was = model.training
    model.eval()
    items = K.load_pairs(split, tasks, limit=max(n * 3, 50), seed=seed, data_dir=data_dir)
    rng = random.Random(seed)
    wins: dict[str, list[int]] = {}
    r1_plain = r1_pmi = used = 0
    for i, it in enumerate(items):
        if used >= n:
            break
        cands, types = K.build_negatives(items, i, k, rng, mix or K.DEFAULT_NEG_MIX, with_types=True)
        if len(cands) < 2:
            continue
        ranked = K.rerank_replies(model, tok, it["msgs"], cands, lam=0.0, task=it["task"], ctx=it.get("ctx"),
                                  seq=seq, device=device)
        if len(ranked) != len(dict.fromkeys(c.strip() for c in cands)) or not ranked:
            continue
        cond = {r["reply"]: r["cond"] for r in ranked}
        pmi = {r["reply"]: r["cond"] - lam * r["uncond"] for r in ranked}
        pos = cands[0].strip()
        for c, t in zip(cands[1:], types[1:]):
            wins.setdefault(t, []).append(int(cond[pos] > cond[c.strip()]))
        r1_plain += int(max(cond, key=cond.get) == pos)
        r1_pmi += int(max(pmi, key=pmi.get) == pos)
        used += 1
    model.train(was)
    if not used:
        return {"n": 0}
    return {"n": used, "k": k, "lam": lam, "rank1_plain": round(r1_plain / used, 4),
            "rank1_pmi": round(r1_pmi / used, 4),
            "true_beats": {t: round(sum(v) / len(v), 4) for t, v in sorted(wins.items())},
            "pairs": {t: len(v) for t, v in sorted(wins.items())}}


def evaluate_contrastive(size: str = "knb-tiny", checkpoint: Path | None = None, n: int = 200, k: int = 10,
                         seq: int = 256, lam: float = 0.5, split: str = "val", ckpt_dir: Path | None = None,
                         tok=None, device: str = "auto", data_dir: Path | None = None, tasks=K.DEFAULT_TASKS,
                         log=print) -> dict:
    """Context sensitivity (incl. removed / shuffled context ablations) + per-negative-type accuracy + PMI
    reranking, for each available stage (sft, ccrl, kcin_ccrl) or one explicit checkpoint."""
    from krishna.config import CKPT_DIR
    from krishna.model.friendlm import FriendLM
    from krishna.training.trainer import pick_device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    dev = pick_device(device) if isinstance(device, str) else device
    root = Path(ckpt_dir or CKPT_DIR)
    cks = [Path(checkpoint)] if checkpoint else [p for st in ("sft", "ccrl", "kcin_ccrl")
                                                  if (p := root / f"{size}_{st}" / "best.pt").exists()]
    out = {}
    for ck in cks:
        m, _ = FriendLM.load(ck, dev)
        r = {"context": K.evaluate_context_sensitivity(m, tok, dev, split=split, n=n, k=k, seq=seq, tasks=tasks,
                                                       data_dir=data_dir),
             "negatives": negative_type_accuracy(m, tok, dev, split=split, n=n, k=min(k, 6), seq=seq, lam=lam,
                                                 tasks=tasks, data_dir=data_dir)}
        out[ck.parent.name] = r
        log(f"[kcin-ccrl eval] {ck.parent.name}: {r}")
        del m
    return out
