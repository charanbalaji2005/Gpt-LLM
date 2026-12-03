"""KCIN recurrent latent reasoning (spec 4, 9, 13, 14) - built ON the existing RLRE, not beside it.

Audit of krishna.brain.reasoning.RecurrentReasoner (RLRE) against the KCIN update rule
    h_{t+1} = h_t + F(h_t, m_t, c_t, g_t),   p_halt = sigmoid(W h + b)
  present in RLRE                                   added here (ConditionedLatentReasoner)
  ---------------------------------------------     ------------------------------------------------------------
  residual update with a weight-shared block F       concept c_t and goal g_t conditioning (zero-init projections:
  memory m_t via the recurrent-memory read hook        identity at init, so a trained RLRE is unchanged)
  learned halting sigmoid(w.RMSNorm(h)+b), ACT       budgets 1..16 (iteration embeddings beyond RLRE's max_iters)
  ponder cost N+R, min iterations                    convergence monitoring: ||h_{t+1}-h_t|| / ||h_t|| per step
  fixed-depth baseline, depth truncation             early stop when every row converged (inference only)
                                                     loop safety: hard cap, non-finite and divergence guards
                                                     GRU / LSTM cell alternatives for F (comparative baselines)
The wrapper REUSES the RLRE's block, iteration embeddings, input injection, halting head, gate beta and its
ACT weighting (`RecurrentReasoner.act_weights`); only the pieces in the right column are new parameters.

KCINReasoningLM runs a FriendLM backbone with the conditioned reasoner injected at the same layer the RLRE uses
(`FriendLM.memory_layer`), so every loss (LM on the answer, choice contrast, ponder) reaches the shared
backbone. Goal g = learned embedding of the task family (0 = generic); concept c = causal running mean of the
residual stream (or an external concept vector, e.g. from krishna.brain.concepts.ConceptModule).

Logical reasoning evaluation (`evaluate_reasoning_model`) is MODEL-ONLY: answers are chosen by the model's own
length-normalised likelihood over the task's closed choice set - no SymPy, RAG, web or tools are called.
Benchmarks (CommonsenseQA / OpenBookQA / StrategyQA from datasets/raw/reasoning) are scored the same way;
because `dataset prepare` mixes those files into chat_reasoning, items whose question text occurs in the
processed TRAIN split are counted and reported separately (`clean_accuracy` excludes them).

Status: implemented and unit-tested on tiny CPU models (shapes, causality, halting, early stop, gradients,
gate). Not yet trained at scale; no accuracy numbers exist until `train_logic_reasoning`/`evaluate_reasoning`
are run by the user.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna import config as C
from krishna.brain.reasoning import RecurrentReasoner
from krishna.kcin import logic_tasks as LT
from krishna.kcin._common import chat_lm_loss, device_of, resolve_ckpt, safe_out_path
from krishna.model.transformer import RMSNorm

MAX_BUDGET = 16
CELLS = ("block", "gru", "lstm")
REASONING_TASK = "reasoning"


def causal_mean(h: torch.Tensor) -> torch.Tensor:
    """(B,T,D) -> running mean over positions <= t (causal context summary)."""
    n = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
    return h.cumsum(1) / n


class ConditionedLatentReasoner(nn.Module):
    """h_{t+1} = h_t + g * (F(z_t) - z_t),  z_t = h_t + e_t + P x + W_c c + W_g g   (F = shared RLRE block),
    or h_{t+1} = h_t + g * (Cell(z_t, h_t) - h_t) for cell in {gru, lstm}. Memory read after each step."""

    def __init__(self, base: RecurrentReasoner, d_model: int, cell: str = "block", max_budget: int = MAX_BUDGET):
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"cell must be one of {CELLS}")
        self.base, self.cell, self.d = base, cell, d_model
        self.max_budget = max(1, min(int(max_budget), MAX_BUDGET))
        self.cond_c = nn.Linear(d_model, d_model, bias=False)
        self.cond_g = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.cond_c.weight)                       # identity at init: a trained RLRE is unchanged
        nn.init.zeros_(self.cond_g.weight)
        extra = max(0, self.max_budget - base.max_iters)
        self.extra_iter_emb = nn.Parameter(torch.randn(extra, d_model) * 0.02) if extra else None
        if cell != "block":
            self.cell_norm = RMSNorm(d_model)
            self.rnn = nn.GRUCell(d_model, d_model) if cell == "gru" else nn.LSTMCell(d_model, d_model)
            self.cell_beta = nn.Parameter(torch.zeros(1))         # own gate (tanh(0)=0: identity at init)

    def iter_emb(self, t: int) -> torch.Tensor:
        if t < self.base.max_iters:
            return self.base.iter_emb[t]
        return self.extra_iter_emb[t - self.base.max_iters]

    def gate(self) -> float:
        return float(torch.tanh(self.cell_beta if self.cell != "block" else self.base.beta).abs())

    def forward(self, x, cos, sin, task_ids=None, mem_read=None, concept=None, goal=None, budget: int | None = None,
                early_stop_tol: float | None = None, max_growth: float = 50.0):
        """x (B,T,D); concept (B,D) or (B,T,D) or None; goal (B,D) or None. Returns (y, stats).
        stats: deltas [per-iteration mean relative update], row_delta (I,B) max over tokens, iters_run,
        stop_reason, converged, ponder (B,T), iters (B,T), halts (I,B,T)."""
        T_it = max(1, min(int(budget or self.base.max_iters), self.max_budget))
        dt = x.dtype
        cond = self.base.inject(x)
        if concept is not None:
            c = concept if concept.dim() == 3 else concept[:, None, :]
            cond = cond + self.cond_c(c.to(dt))
        if goal is not None:
            cond = cond + self.cond_g(goal.to(dt))[:, None, :]
        g = torch.tanh(self.cell_beta if self.cell != "block" else self.base.beta).to(dt)
        h = x
        h0n = x.float().norm(dim=-1).mean().clamp(min=1e-6)
        c_state = torch.zeros_like(x).reshape(-1, self.d) if self.cell == "lstm" else None
        states, halts, deltas, row_d = [], [], [], []
        stop = "budget"
        for t in range(T_it):
            z = h + self.iter_emb(t).to(dt) + cond
            if self.cell == "block":
                z2, _ = self.base.block(z, cos, sin, task_ids, None)
                h_new = h + g * (z2 - z)
            else:
                zin = self.cell_norm(z).reshape(-1, self.d)
                hp = h.reshape(-1, self.d)
                if self.cell == "gru":
                    cand = self.rnn(zin, hp)
                else:
                    cand, c_state = self.rnn(zin, (hp, c_state))
                h_new = h + g * (cand.view_as(h) - h)
            if mem_read is not None:
                h_new = mem_read(h_new)
            if not torch.isfinite(h_new).all():                   # loop safety: keep the last finite state
                stop = "nonfinite"
                break
            rel = ((h_new - h).float().norm(dim=-1) / h.float().norm(dim=-1).clamp(min=1e-6))   # (B,T)
            deltas.append(float(rel.mean()))
            row_d.append(rel.max(-1).values.detach())
            h = h_new
            states.append(h)
            halts.append(torch.sigmoid(self.base.halt(self.base.halt_norm(h)).float()).squeeze(-1))
            if float(h.float().norm(dim=-1).mean()) > max_growth * float(h0n):
                stop = "diverged"
                break
            if (early_stop_tol is not None and not self.training and t + 1 >= self.base.min_iters
                    and float(rel.max()) < early_stop_tol):
                stop = "converged"
                break
        if not states:                                            # first step non-finite: identity fallback
            states = [x]
            halts = [torch.ones(x.shape[:2], device=x.device)]
            deltas, row_d = [0.0], [torch.zeros(x.shape[0], device=x.device)]
        S = torch.stack(states, 0)
        H = torch.stack(halts, 0)
        n_run = S.shape[0]
        if self.base.mode == "fixed":
            y = S[-1]
            ponder = torch.full(x.shape[:2], float(n_run), device=x.device)
            n_used = ponder
        else:
            w, ponder, n_used = self.base.act_weights(H)
            y = (w.to(S.dtype).unsqueeze(-1) * S).sum(0)
        stats = {"deltas": deltas, "row_delta": torch.stack(row_d, 0), "iters_run": n_run, "stop_reason": stop,
                 "converged": stop == "converged", "ponder": ponder, "iters": n_used, "halts": H}
        return y, stats


class KCINReasoningLM(nn.Module):
    """FriendLM backbone + ConditionedLatentReasoner at FriendLM.memory_layer + goal embeddings.
    forward() mirrors FriendLM.forward's interface for (idx, targets, loss_mask, task_ids) so the existing
    sequence scorers (krishna.training.ccrl.score_sequences) work unchanged."""

    def __init__(self, lm, cell: str = "block", max_budget: int = MAX_BUDGET, n_goals: int = len(LT.FAMILIES) + 1,
                 reason_iters: int = 4):
        super().__init__()
        if lm.reasoner is None:                                  # LM trained without RLRE: add a fresh one
            from dataclasses import replace
            lm.cfg = replace(lm.cfg, reason_iters=reason_iters)
            lm.reasoner = RecurrentReasoner(lm.cfg).to(next(lm.parameters()).device)
        self.lm = lm
        d = lm.cfg.d_model
        self.reasoner = ConditionedLatentReasoner(lm.reasoner, d, cell, max_budget)
        self.goal_emb = nn.Embedding(n_goals, d)
        nn.init.normal_(self.goal_emb.weight, 0.0, 0.02)
        self.n_goals, self.cell = n_goals, cell

    @property
    def cfg(self):
        return self.lm.cfg

    def forward(self, idx, targets=None, loss_mask=None, task_ids=None, goal_ids=None, concept=None,
                budget: int | None = None, early_stop_tol: float | None = None, return_hidden: bool = False):
        bb = self.lm.backbone
        x = bb.embed(idx, task_ids)
        T = idx.shape[1]
        cos, sin = bb.rope_cos[:T], bb.rope_sin[:T]
        goal = self.goal_emb(goal_ids.to(idx.device)) if goal_ids is not None else None
        holder: dict = {}

        def inject(h):
            c = concept if concept is not None else causal_mean(h)
            y, st = self.reasoner(h, cos, sin, task_ids, None, c, goal, budget, early_stop_tol)
            holder["stats"] = st
            return y

        h, _ = bb.run_blocks(x, task_ids, None, 0, inject=(self.lm.memory_layer, inject))
        logits = bb.lm_head(h)
        out = {"logits": logits, "reason": holder.get("stats")}
        st = holder["stats"]
        out["ponder"] = st["ponder"].float().mean()
        out["aux_loss"] = self.cfg.ponder_weight * out["ponder"] if self.lm.reasoner.mode == "act" else None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   reduction="none").view_as(targets)
            m = loss_mask.float() if loss_mask is not None else (targets != -100).float()
            out["loss"] = (loss * m).sum() / m.sum().clamp(min=1.0)
        else:
            out["loss"] = None
        if return_hidden:
            out["hidden"] = h
        return out

    # --------------------------------------------------------------------- persistence
    def kcin_state(self) -> dict:
        sd = {k: v for k, v in self.state_dict().items() if not k.startswith(("lm.", "reasoner.base."))}
        return {"cell": self.cell, "max_budget": self.reasoner.max_budget, "n_goals": self.n_goals, "state": sd}

    def save(self, path: Path, extra: dict | None = None):
        self.lm.save(path, extra={**(extra or {}), "kcin_reasoning": self.kcin_state()})

    @classmethod
    def load(cls, path: Path, device="cpu", reason_iters: int = 4, reason_mode: str = "act", cell: str = "block",
             max_budget: int = MAX_BUDGET) -> tuple["KCINReasoningLM", dict]:
        """Loads a KCIN reasoning checkpoint, or wraps any FriendLM checkpoint (adds an RLRE if it has none)."""
        from krishna.model.friendlm import FriendLM
        ck = torch.load(path, map_location="cpu", weights_only=False)
        has_reasoner = ck["config"].get("reason_iters", 0) > 0
        over = None if has_reasoner else {"reason_iters": reason_iters, "reason_mode": reason_mode}
        lm, extra = FriendLM.load(path, device, overrides=over)
        ks = extra.get("kcin_reasoning")
        m = cls(lm, ks["cell"] if ks else cell, ks["max_budget"] if ks else max_budget,
                ks["n_goals"] if ks else len(LT.FAMILIES) + 1, reason_iters)
        if ks:
            missing, unexpected = m.load_state_dict(ks["state"], strict=False)
            bad = [k for k in missing if not k.startswith(("lm.", "reasoner.base."))]
            if bad or unexpected:
                raise RuntimeError(f"kcin reasoning state mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")
        return m.to(device), extra


def goal_id(family: str | None) -> int:
    return LT.FAMILIES.index(family) + 1 if family in LT.FAMILIES else 0


# ------------------------------------------------------------------------------- likelihood scoring (model only)
def _encode(tok, prompt: str, reply: str, seq: int):
    from krishna.training.ccrl import encode_candidate
    return encode_candidate(tok, {"msgs": [{"role": "user", "content": prompt}], "task": REASONING_TASK,
                                  "ctx": None}, reply, seq)


def score_seqs(model, seqs, goal_ids, pad_id: int, device, budget=None):
    """(length-normalised log-likelihood, nll_sum, n_tok, reason stats|None). Works for KCINReasoningLM (goal-
    conditioned) and plain FriendLM."""
    L = max(len(ids) for ids, _ in seqs)
    X = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    M = torch.zeros((len(seqs), L))
    for r, (ids, mask) in enumerate(seqs):
        X[r, :len(ids)] = torch.tensor(ids)
        M[r, :len(mask)] = torch.tensor(mask, dtype=torch.float)
    X, M = X.to(device), M.to(device)
    tid = torch.full((len(seqs),), C.TASKS.index(REASONING_TASK), device=device)
    if isinstance(model, KCINReasoningLM):
        o = model(X[:, :-1], task_ids=tid, goal_ids=torch.tensor(goal_ids, device=device), budget=budget)
    else:
        o = model(X[:, :-1], task_ids=tid)
    logp = -F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].size(-1)), X[:, 1:].reshape(-1),
                            reduction="none").view(len(seqs), -1)
    m = M[:, 1:]
    n = m.sum(1).clamp(min=1.0)
    lp = (logp * m).sum(1)
    return lp / n, -lp, n, o


@torch.no_grad()
def prompt_iterations(model, tok, prompt: str, device, goal: int = 0, budget=None, early_stop_tol=1e-3):
    """Reasoning iterations the model actually uses at the last prompt token (the position that starts the
    answer), with convergence early stop. None for a model without a reasoner."""
    ids, _ = tok.encode_chat([{"role": "user", "content": prompt}], task=REASONING_TASK,
                             add_generation_prompt=True)
    X = torch.tensor([ids[-(model.cfg.max_seq_len):]], device=device)
    tid = torch.tensor([C.TASKS.index(REASONING_TASK)], device=device)
    if isinstance(model, KCINReasoningLM):
        st = model(X, task_ids=tid, goal_ids=torch.tensor([goal], device=device), budget=budget,
                   early_stop_tol=early_stop_tol)["reason"]
        used = float(st["iters"][0, -1]) if model.lm.reasoner.mode == "act" else float(st["iters_run"])
        return {"iters": min(used, float(st["iters_run"])), "iters_run": st["iters_run"],
                "stop": st["stop_reason"], "deltas": [round(d, 5) for d in st["deltas"]]}
    if getattr(model, "reasoner", None) is None:
        return None
    o = model(X, task_ids=tid)
    return {"iters": o.get("reason_iters_last"), "iters_run": model.reasoner.max_iters, "stop": "budget",
            "deltas": None}


@torch.no_grad()
def choose(model, tok, prompt: str, choices: list[str], device, goal: int = 0, seq: int = 256, budget=None):
    enc = [_encode(tok, prompt, c, seq) for c in choices]
    ok = [i for i, e in enumerate(enc) if sum(e[1]) > 0]
    if not ok:
        return None, None
    s, *_ = score_seqs(model, [enc[i] for i in ok], [goal] * len(ok), tok.pad_id, device, budget)
    return ok[int(s.argmax())], s.cpu()


# ------------------------------------------------------------------------------- external MC benchmarks
RAW_REASONING = C.RAW_DIR / "reasoning"


def _norm_q(s: str) -> str:
    return " ".join(str(s).lower().split())[:80]


def load_mc_benchmark(name: str, n: int = 200, seed: int = 0, root: Path | None = None) -> list[dict]:
    """[{question, choices, answer_index}] from the raw files (dev/test splits where answers exist).
    commonsenseqa: dev_rand_split.jsonl | openbookqa: Main/test.jsonl | strategyqa: strategyqa_train.json
    (its test file has no answers; yes/no choices)."""
    root = Path(root or RAW_REASONING)
    items: list[dict] = []
    if name == "commonsenseqa":
        f = next(root.glob("*commonsenseqa*/dev_rand_split.jsonl"), None)
        rows = [json.loads(l) for l in open(f, encoding="utf-8")] if f else []
        for r in rows:
            ch = r["question"]["choices"]
            labels = [c["label"] for c in ch]
            if r.get("answerKey") in labels:
                items.append({"question": r["question"]["stem"], "choices": [c["text"] for c in ch],
                              "answer_index": labels.index(r["answerKey"])})
    elif name == "openbookqa":
        f = next(root.glob("*openbookqa*/**/Main/test.jsonl"), None)
        rows = [json.loads(l) for l in open(f, encoding="utf-8")] if f else []
        for r in rows:
            ch = r["question"]["choices"]
            labels = [c["label"] for c in ch]
            if r.get("answerKey") in labels:
                items.append({"question": r["question"]["stem"], "choices": [c["text"] for c in ch],
                              "answer_index": labels.index(r["answerKey"])})
    elif name == "strategyqa":
        f = next(root.glob("*strategyqa*/strategyqa_train.json"), None)
        rows = json.load(open(f, encoding="utf-8")) if f else []
        for r in rows:
            if isinstance(r.get("answer"), bool):
                items.append({"question": r["question"], "choices": ["Yes", "No"],
                              "answer_index": 0 if r["answer"] else 1})
    else:
        raise ValueError(name)
    random.Random(seed).shuffle(items)
    return items[:n]


def train_question_index(data_dir: Path | None = None) -> set[str]:
    """Normalised question prefixes of processed TRAIN chat_reasoning records (contamination check)."""
    f = (data_dir or C.PROCESSED_DIR) / "train" / "chat_reasoning.jsonl"
    out: set[str] = set()
    if not f.exists():
        return out
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            try:
                msgs = json.loads(line).get("messages") or []
            except json.JSONDecodeError:
                continue
            for m in msgs:
                if m.get("role") == "user":
                    out.add(_norm_q(m["content"].split("\n")[0]))
    return out


def evaluate_benchmark(model, tok, device, name: str, n: int = 200, seq: int = 256, root: Path | None = None,
                       train_index: set[str] | None = None) -> dict:
    items = load_mc_benchmark(name, n, root=root)
    if not items:
        return {"n": 0, "note": "dataset files not found"}
    idx = train_index if train_index is not None else set()
    correct = clean_n = clean_c = 0
    chance = 0.0
    for it in items:
        opts = "\n".join(f"{chr(65 + i)}) {c}" for i, c in enumerate(it["choices"]))
        prompt = f"{it['question']}\n{opts}" if len(it["choices"]) > 2 else it["question"]
        pick, _ = choose(model, tok, prompt, it["choices"], device, 0, seq)
        ok = pick == it["answer_index"]
        correct += ok
        chance += 1 / len(it["choices"])
        if _norm_q(it["question"]) not in idx:
            clean_n += 1
            clean_c += ok
    return {"n": len(items), "accuracy": round(correct / len(items), 4), "chance": round(chance / len(items), 4),
            "contaminated": len(items) - clean_n,
            "clean_accuracy": round(clean_c / clean_n, 4) if clean_n else None}


# ------------------------------------------------------------------------------- logic evaluation
@torch.no_grad()
def evaluate_reasoning_model(model, tok, device, n_per_family: int = 30, seq: int = 256, seed: int = 0,
                             families=None, budget=None, benchmarks=(), n_bench: int = 200,
                             bench_root: Path | None = None, data_dir: Path | None = None, log=None) -> dict:
    """Model-only accuracy per family on in-distribution (val: seen rule combinations, new instances) and unseen
    rule combinations, split by difficulty (simple = 1, hard = 3), with the iterations used at the answer
    position. Also majority/chance baselines and optional external MC benchmarks."""
    fams = list(families or LT.FAMILIES)
    was = model.training
    model.eval()
    res: dict = {"families": {}, "splits": {}}
    train_uids = {t.uid for t in LT.generate(len(fams) * n_per_family * 4, "train", fams, (1, 2, 3), seed)}
    for split in ("val", "unseen"):
        allt = []
        for diff, tag in ((1, "simple"), (3, "hard")):
            tasks = LT.generate(len(fams) * n_per_family, split, fams, (diff,), seed + diff, exclude=train_uids)
            for t in tasks:
                g = goal_id(t.family) if isinstance(model, KCINReasoningLM) else 0
                pick, _ = choose(model, tok, t.prompt, t.choices, device, g, seq, budget)
                it = prompt_iterations(model, tok, t.prompt, device, g, budget)
                allt.append((t, tag, pick is not None and t.choices[pick] == t.answer, it))
        sp = {"n": len(allt), "accuracy": round(sum(a[2] for a in allt) / max(1, len(allt)), 4),
              "chance": round(sum(1 / len(a[0].choices) for a in allt) / max(1, len(allt)), 4),
              "majority_baseline": LT.majority_baseline([a[0] for a in allt])}
        for tag in ("simple", "hard"):
            sub = [a for a in allt if a[1] == tag]
            its = [a[3]["iters"] for a in sub if a[3] and a[3]["iters"] is not None]
            sp[tag] = {"n": len(sub), "accuracy": round(sum(a[2] for a in sub) / max(1, len(sub)), 4),
                       "avg_iterations": round(sum(its) / len(its), 3) if its else None}
        res["splits"][split] = sp
        for fam in fams:
            sub = [a for a in allt if a[0].family == fam]
            its = [a[3]["iters"] for a in sub if a[3] and a[3]["iters"] is not None]
            res["families"].setdefault(fam, {})[split] = {
                "n": len(sub), "accuracy": round(sum(a[2] for a in sub) / max(1, len(sub)), 4),
                "chance": round(sum(1 / len(a[0].choices) for a in sub) / max(1, len(sub)), 4),
                "avg_iterations": round(sum(its) / len(its), 3) if its else None}
        if log:
            log(f"[kcin-reason] {split}: {sp}")
    if benchmarks:
        idx = train_question_index(data_dir)
        res["benchmarks"] = {b: evaluate_benchmark(model, tok, device, b, n_bench, seq, bench_root, idx)
                             for b in benchmarks}
    res["model_only"] = True
    res["has_reasoner"] = isinstance(model, KCINReasoningLM) or getattr(model, "reasoner", None) is not None
    model.train(was)
    return res


def evaluate_reasoning(size: str = "knb-tiny", checkpoint: Path | None = None, n_per_family: int = 30,
                       benchmarks: tuple = ("commonsenseqa", "openbookqa", "strategyqa"), n_bench: int = 200,
                       seq: int = 256, budget: int | None = None, device: str = "auto", log=print) -> dict:
    """CLI entry: loads checkpoints/<size>_kcin_reason (else reason_act / reason / sft), evaluates model-only,
    writes experiments/kcin/reasoning_eval_<time>.json and returns the dict."""
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = device_of(device)
    ck = resolve_ckpt(size, ("kcin_reason", "reason_act", "reason", "sft"), checkpoint)
    extra = torch.load(ck, map_location="cpu", weights_only=False).get("extra", {})
    if "kcin_reasoning" in extra:
        model, _ = KCINReasoningLM.load(ck, dev)
    else:
        model, _ = FriendLM.load(ck, dev)
    tok = KrishnaTokenizer.load()
    log(f"[kcin-reason] evaluating {ck}")
    t0 = time.time()
    res = evaluate_reasoning_model(model, tok, dev, n_per_family, seq, budget=budget, benchmarks=benchmarks,
                                   n_bench=n_bench, log=log)
    res.update({"checkpoint": str(ck), "seconds": round(time.time() - t0, 1)})
    out = C.ROOT / "experiments" / "kcin"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"reasoning_eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["report"] = str(f)
    return res


# ------------------------------------------------------------------------------- training
def train_reasoning(size: str = "nano", iters: int = 4, mode: str = "fixed", min_iters: int = 1,
                    ponder_weight: float = 0.01, steps: int = 2000, batch: int = 16, accum: int = 2, lr: float = 1e-3,
                    seq: int = 384, device: str = "auto", init: Path | None = None, train_backbone: bool = False,
                    tasks: str | None = None, log=print) -> dict:
    """Delegates to the EXISTING RLRE trainer (`friendlm brain train-reasoning`, krishna.cli.brain_train_reasoning)
    with every argument passed explicitly; nothing is reimplemented. Returns where the checkpoint went."""
    from krishna import cli
    cli.brain_train_reasoning(size=size, iters=iters, mode=mode, min_iters=min_iters, ponder_weight=ponder_weight,
                              steps=steps, batch=batch, accum=accum, lr=lr, seq=seq, device=device, init=init,
                              train_backbone=train_backbone, tasks=tasks)
    out = C.CKPT_DIR / f"{size}_reason{'_act' if mode == 'act' else ''}" / "best.pt"
    return {"delegated_to": "krishna.cli.brain_train_reasoning", "out": str(out), "exists": out.exists()}


def logic_batch_loss(model: KCINReasoningLM, tok, tasks: list, device, seq: int = 256, tau: float = 0.5,
                     lam: float = 1.0, budget: int | None = None):
    """L = LM(answer | prompt) + lam * CE over the task's choices (scores = normalised log-likelihood / tau)
    + ponder cost. Every term is a function of the shared backbone's states."""
    seqs, goals, groups = [], [], []
    for t in tasks:
        order = [t.answer] + [c for c in t.choices if c != t.answer]
        enc = [_encode(tok, t.prompt, c, seq) for c in order]
        if sum(enc[0][1]) == 0:
            continue
        enc = [e for e in enc if sum(e[1]) > 0]
        groups.append((len(seqs), len(seqs) + len(enc)))
        seqs += enc
        goals += [goal_id(t.family)] * len(enc)
    if not groups:
        return None, {}
    s, nll, n, o = score_seqs(model, seqs, goals, tok.pad_id, device, budget)
    pos = torch.tensor([a for a, _ in groups], device=device)
    lm = nll[pos].sum() / n[pos].sum()
    ce, acc = [], 0
    for a, b in groups:
        z = s[a:b] / tau
        ce.append(-F.log_softmax(z, 0)[0])
        acc += int(z.argmax().item() == 0)
    l_choice = torch.stack(ce).mean()
    loss = lm + lam * l_choice
    if o.get("aux_loss") is not None:
        loss = loss + o["aux_loss"]
    st = o["reason"]
    return loss, {"lm": float(lm), "choice": float(l_choice), "acc": acc / len(groups), "ponder": float(o["ponder"]),
                  "iters_run": st["iters_run"], "deltas": [round(d, 4) for d in st["deltas"]]}


def fit_logic_reasoner(model: KCINReasoningLM, tok, device, out_path: Path, init_path: Path | None = None,
                       steps: int = 1000, batch: int = 8, lr: float = 1e-4, seq: int = 256, budget: int | None = None,
                       eval_every: int = 200, eval_per_family: int = 10, min_gain: float = 0.0,
                       max_lm_regress: float = 0.05, n_train: int = 20000, seed: int = 1337,
                       data_dir: Path | None = None, log=print) -> dict:
    """Trains the whole model (backbone + conditioned reasoner + goal embeddings) on logic tasks from the TRAIN
    rule combinations. Gate: saves only when val (seen-combo) accuracy beats the starting accuracy by > min_gain
    and the held-out chat LM loss (if processed data exists) rose at most `max_lm_regress` (relative)."""
    if init_path is not None:
        out_path = safe_out_path(Path(out_path).parent, init_path)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train = LT.generate(n_train, "train", difficulties=(1, 2, 3), seed=seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))

    def quick_eval():
        r = evaluate_reasoning_model(model, tok, device, eval_per_family, seq, seed=seed + 1, budget=budget)
        return {"val": r["splits"]["val"]["accuracy"], "unseen": r["splits"]["unseen"]["accuracy"],
                "val_hard_iters": r["splits"]["val"]["hard"]["avg_iterations"],
                "val_simple_iters": r["splits"]["val"]["simple"]["avg_iterations"],
                "lm_loss": chat_lm_loss(model, tok, device, data_dir=data_dir)}

    base = quick_eval()
    log(f"[kcin-reason] before: {base}")
    if base["lm_loss"] is None:
        log("[kcin-reason] no processed chat val data: LM-regression check skipped")
    best, best_eval, hist, pos = base["val"] + min_gain, None, [], 0
    model.train()
    for step in range(1, steps + 1):
        if pos + batch > len(train):
            rng.shuffle(train)
            pos = 0
        loss, st = logic_batch_loss(model, tok, train[pos:pos + batch], device, seq, budget=budget)
        pos += batch
        if loss is None or not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            log(f"[kcin-reason] step {step}/{steps} loss {float(loss):.4f} lm {st['lm']:.3f} choice {st['choice']:.3f} "
                f"acc {st['acc']:.2f} ponder {st['ponder']:.2f} gate {model.reasoner.gate():.4f} gnorm {gn:.2f}")
        if step % eval_every == 0 or step == steps:
            ev = quick_eval()
            lm_ok = (ev["lm_loss"] is None or base["lm_loss"] is None
                     or ev["lm_loss"] <= base["lm_loss"] * (1 + max_lm_regress))
            hist.append({"step": step, **ev, "lm_ok": lm_ok})
            log(f"[kcin-reason] eval step {step}: {ev} lm_ok={lm_ok}")
            if lm_ok and ev["val"] > best:
                best, best_eval = ev["val"], ev
                model.save(out_path, extra={"stage": "kcin_reason", "step": step, "init": str(init_path),
                                            "eval_before": base, "eval": ev})
                log(f"[kcin-reason] saved {out_path}")
    res = {"before": base, "best": best_eval, "history": hist, "accepted": best_eval is not None,
           "out": str(out_path) if best_eval else None}
    if best_eval is None:
        log("[kcin-reason] REJECTED: val accuracy did not improve within the LM-loss limit; nothing saved.")
    return res


def train_logic_reasoning(size: str = "knb-tiny", steps: int = 1000, batch: int = 8, lr: float = 1e-4,
                          seq: int = 256, cell: str = "block", reason_iters: int = 4, budget: int | None = None,
                          eval_every: int = 200, eval_per_family: int = 10, max_lm_regress: float = 0.05,
                          init: Path | None = None, device: str = "auto", log=print) -> dict:
    """CLI entry: init from checkpoints/<size>_sft/best.pt (or `init`), save checkpoints/<size>_kcin_reason/best.pt
    only if the gate passes; the init checkpoint is never overwritten."""
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = device_of(device)
    ck = resolve_ckpt(size, ("sft",), init)
    model, extra = KCINReasoningLM.load(ck, dev, reason_iters=reason_iters, cell=cell)
    tok = KrishnaTokenizer.load()
    fp = extra.get("tokenizer_fp")
    if fp and tok.fingerprint and fp != tok.fingerprint:
        raise ValueError(f"{ck} was trained with a different tokenizer")
    out_dir = C.CKPT_DIR / f"{size}_kcin_reason"
    res = fit_logic_reasoner(model, tok, dev, safe_out_path(out_dir, ck), ck, steps, batch, lr, seq, budget,
                             eval_every, eval_per_family, max_lm_regress=max_lm_regress, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kcin_reason_report.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res
