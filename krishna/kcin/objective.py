"""KCIN unified multi-task objective with gradient-conflict monitoring (KCIN spec sections 21 and 23).

    L = L_language + sum_i lambda_i * L_i ,   i in {semantic, concept, contrastive, reasoning, math, emotion,
                                                   memory, planning, verification, routing, compute}

Design
  * Loss functions are CALLABLES registered by name, so the other KCIN packages plug their own terms in
    without this file knowing about them:      fn(model, batch, ctx) -> Tensor | (Tensor, mask) | None
    `ctx` is a per-step dict shared by all terms, so several terms can reuse ONE forward pass
    (see `lm_forward`, `make_ccrl_losses`).
  * Every auxiliary lambda is 0 by default; only the language loss is on. A term with lambda 0 is not computed.
  * Supervision masks: a term may return a per-sample loss vector; samples without labels are excluded by a
    mask (returned with the loss, or given in batch["label_masks"][name]). A term with no supervised sample in
    the batch is skipped and logged with n=0 instead of contributing a fake zero.
  * Gradient monitoring on the SHARED parameters (backbone): per-term gradient norm (of lambda_i * L_i),
    pairwise cosine similarity, and a list of conflicting pairs (cosine < threshold, default 0).
  * Optional PCGrad (Yu et al., 2020, "Gradient Surgery for Multi-Task Learning"): on the shared parameters,
    each term's gradient is projected off the normal plane of every other term's gradient it conflicts with
    before summation. Non-shared parameters (heads) receive their ordinary gradients.

Status: IMPLEMENTED and unit-tested on tiny CPU models (tests/test_kcin_objective_eval.py): every term's gradient
reaches backbone.blocks[0]; conflict detection and PCGrad are checked on constructed conflicting losses.
`train_multitask` (language + CCRL contrastive [+ routing/compute when the checkpoint has those modules]) is
implemented and gate-tested on a tiny model; it has NOT been trained on a real checkpoint here (no GPU was used),
so no accuracy claims are made for it.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

AUX_TASKS = ("semantic", "concept", "contrastive", "reasoning", "math", "emotion", "memory", "planning",
             "verification", "routing", "compute")
ALL_TASKS = ("language",) + AUX_TASKS
DEFAULT_LAMBDAS = {"language": 1.0, **{k: 0.0 for k in AUX_TASKS}}

LossFn = Callable[[torch.nn.Module, dict, dict], "torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None"]


def shared_parameters(model) -> list[torch.nn.Parameter]:
    """Parameters every term shares: the Transformer backbone (embeddings, blocks, final norm, LM head)."""
    return [p for p in model.backbone.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------------------------- built-in terms
def lm_forward(model, batch: dict, ctx: dict) -> dict:
    """One shared forward pass, cached in ctx["lm_out"] (with hidden states) for every term that needs it."""
    if "lm_out" not in ctx:
        ctx["lm_out"] = model(batch["input_ids"], targets=batch.get("targets"), loss_mask=batch.get("loss_mask"),
                              task_ids=batch.get("task_ids"), mem_state=batch.get("mem_state"), return_hidden=True)
    return ctx["lm_out"]


def language_loss(model, batch: dict, ctx: dict):
    """Masked next-token cross-entropy (the model's own `loss`)."""
    return lm_forward(model, batch, ctx)["loss"]


def routing_loss(model, batch: dict, ctx: dict):
    """ANCF load-balance + cost losses from the same forward (None when the model has no ANCF router)."""
    o = lm_forward(model, batch, ctx)
    if "ancf_balance_loss" not in o:
        return None
    return o["ancf_balance_loss"] + o["ancf_cost_loss"]


def compute_loss(model, batch: dict, ctx: dict):
    """ACT ponder cost of the recurrent reasoner (None when the model has no adaptive reasoner)."""
    o = lm_forward(model, batch, ctx)
    return o.get("ponder")


def head_loss(head: str, label_key: str | None = None) -> LossFn:
    """Cross-entropy of one existing CognitiveHeads head (krishna/brain/modules.py), read at the reply boundary.
    batch[label_key]: (B,) class indices, -1 = no label (masked). batch["boundary"]: (B,) positions.
    Examples: head_loss("emotion") for the 8-way emotion head (labels from brain/labels.py), head_loss("act")
    as the planning term."""
    key = label_key or head

    def fn(model, batch, ctx):
        if getattr(model, "brain", None) is None or key not in batch or "boundary" not in batch:
            return None
        h = lm_forward(model, batch, ctx)["hidden"]
        bnd = batch["boundary"].clamp(max=h.shape[1] - 1)
        h_c = h[torch.arange(h.shape[0], device=h.device), bnd]
        logits = model.brain.heads(h_c)[head].float()
        y = batch[key]
        mask = y >= 0
        per = F.cross_entropy(logits, y.clamp(min=0), reduction="none")
        return per, mask
    return fn


def ccrl_terms(model, tok, items: list[dict], k: int, seq: int, tau: float, device, rng: random.Random):
    """Separate (L_LM on the true reply, L_InfoNCE over candidates) from ONE scoring forward, built from the
    CCRL primitives (krishna/training/ccrl.py); ccrl.ccrl_batch_loss returns only their weighted sum."""
    from krishna.training import ccrl as C
    seqs, tids, groups = [], [], []
    for i, it in enumerate(items):
        start = len(seqs)
        for j, c in enumerate(C.candidates_for(items, i, k, rng)):
            ids, mask = C.encode_candidate(tok, it, c, seq)
            if sum(mask) == 0:
                if j == 0:
                    break
                continue
            seqs.append((ids, mask))
            tids.append(C._task_id(it["task"]))
        if len(seqs) - start >= 2:
            groups.append((start, len(seqs)))
        else:
            del seqs[start:], tids[start:]
    if not groups:
        return None, None, {}
    s, nll, n = C.score_sequences(model, seqs, tids, tok.pad_id, device)
    pos = torch.tensor([a for a, _ in groups], device=s.device)
    lm = nll[pos].sum() / n[pos].sum()
    nce = torch.stack([-F.log_softmax(s[a:b] / tau, 0)[0] for a, b in groups]).mean()
    acc = sum(int(torch.argmax(s[a:b]).item() == 0) for a, b in groups) / len(groups)
    return lm, nce, {"rank1": acc, "groups": len(groups)}


def make_ccrl_losses(tok, k: int = 4, seq: int = 256, tau: float = 0.1, seed: int = 0) -> dict[str, LossFn]:
    """{"language", "contrastive"} terms that share one CCRL scoring pass; batch = {"items": [ccrl pair dicts]}."""
    rng = random.Random(seed)

    def _pack(model, batch, ctx):
        if "ccrl" not in ctx:
            dev = next(model.parameters()).device
            ctx["ccrl"] = ccrl_terms(model, tok, batch["items"], k, seq, tau, dev, rng)
        return ctx["ccrl"]

    return {"language": lambda m, b, c: _pack(m, b, c)[0], "contrastive": lambda m, b, c: _pack(m, b, c)[1]}


# ---------------------------------------------------------------------------------------------- objective
class MultiTaskObjective:
    def __init__(self, loss_fns: dict[str, LossFn] | None = None, lambdas: dict[str, float] | None = None,
                 conflict_threshold: float = 0.0, pcgrad: bool = False, seed: int = 0):
        fns = {"language": language_loss, **(loss_fns or {})}
        bad = [n for n in list(fns) + list(lambdas or {}) if n not in ALL_TASKS]
        if bad:
            raise ValueError(f"unknown objective terms {bad}; allowed: {ALL_TASKS}")
        self.loss_fns = fns
        self.lambdas = {**DEFAULT_LAMBDAS, **(lambdas or {})}
        missing = [n for n, v in self.lambdas.items() if v != 0 and n not in fns]
        if missing:
            raise ValueError(f"lambda > 0 but no loss function registered for {missing}")
        self.conflict_threshold, self.pcgrad = conflict_threshold, pcgrad
        self._rng = random.Random(seed)
        self.history: list[dict] = []

    def active(self) -> list[str]:
        return [n for n in ALL_TASKS if self.lambdas[n] != 0 and n in self.loss_fns]

    @staticmethod
    def _reduce(name: str, r, batch: dict):
        """-> (scalar loss or None, number of supervised samples or None for scalar terms)."""
        if r is None:
            return None, 0
        mask = None
        if isinstance(r, tuple):
            r, mask = r
        elif isinstance(batch.get("label_masks"), dict) and name in batch["label_masks"]:
            mask = batch["label_masks"][name]
        if r.dim() == 0:
            if mask is not None and not bool(mask.any()):
                return None, 0
            return r, (int(mask.sum()) if mask is not None else None)
        r = r.reshape(-1)
        if mask is None:
            return r.mean(), r.numel()
        m = mask.reshape(-1).to(r.dtype)
        n = int(m.sum())
        if n == 0:
            return None, 0
        return (r * m).sum() / m.sum(), n

    def compute(self, model, batch: dict) -> tuple[torch.Tensor | None, dict]:
        """Weighted total and the raw per-term tensors (in info["terms"], for gradient diagnostics)."""
        ctx: dict = {}
        terms, logs, sup = {}, {}, {}
        for name in self.active():
            val, n = self._reduce(name, self.loss_fns[name](model, batch, ctx), batch)
            sup[name] = n
            if val is None or not torch.isfinite(val):
                logs[name] = None
                continue
            terms[name] = val
            logs[name] = float(val.detach())
        total = None
        for name, v in terms.items():
            w = self.lambdas[name] * v
            total = w if total is None else total + w
        info = {"total": float(total.detach()) if total is not None else None, "losses": logs, "supervised": sup,
                "weighted": {n: self.lambdas[n] * v for n, v in logs.items() if v is not None},
                "terms": terms, "ctx": ctx}
        return total, info

    # ------------------------------------------------------------ gradients
    def _term_grads(self, terms: dict, params: list) -> dict[str, torch.Tensor]:
        names = list(terms)
        out = {}
        for i, n in enumerate(names):
            gs = torch.autograd.grad(self.lambdas[n] * terms[n], params, retain_graph=True, allow_unused=True)
            out[n] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).float()
                                for g, p in zip(gs, params)])
        return out

    def diagnostics_from_grads(self, grads: dict[str, torch.Tensor]) -> dict:
        names = list(grads)
        norms = {n: float(g.norm()) for n, g in grads.items()}
        cos, conflicts = {}, []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = grads[names[i]], grads[names[j]]
                c = float(F.cosine_similarity(a, b, dim=0, eps=1e-12)) if norms[names[i]] and norms[names[j]] else 0.0
                cos[f"{names[i]}|{names[j]}"] = round(c, 4)
                if c < self.conflict_threshold:
                    conflicts.append({"a": names[i], "b": names[j], "cosine": round(c, 4)})
        return {"grad_norm": {n: round(v, 6) for n, v in norms.items()},
                "raw_grad_norm": {n: round(v / abs(self.lambdas[n]), 6) for n, v in norms.items() if self.lambdas[n]},
                "cosine": cos, "conflicts": conflicts}

    def gradient_diagnostics(self, model, info: dict, params: list | None = None) -> dict:
        """Per-term gradient norm on the shared parameters, pairwise cosine and conflicting pairs.
        Must be called before backward() frees the graph (or with a fresh compute())."""
        params = params or shared_parameters(model)
        return self.diagnostics_from_grads(self._term_grads(info["terms"], params))

    def pcgrad_combine(self, grads: dict[str, torch.Tensor]) -> torch.Tensor:
        names = list(grads)
        projected = []
        for n in names:
            g = grads[n].clone()
            others = [m for m in names if m != n]
            self._rng.shuffle(others)
            for m in others:
                h = grads[m]
                dot = torch.dot(g, h)
                if dot < 0:
                    g = g - dot / h.dot(h).clamp(min=1e-20) * h
            projected.append(g)
        return torch.stack(projected).sum(0)

    def backward(self, model, total: torch.Tensor, info: dict, monitor: bool = False,
                 params: list | None = None) -> dict | None:
        """total.backward(); with pcgrad (and >=2 terms) the shared-parameter gradient is replaced by the PCGrad
        combination. Returns gradient diagnostics when monitored or when PCGrad ran."""
        params = params or shared_parameters(model)
        diag = None
        terms = info["terms"]
        if (self.pcgrad and len(terms) >= 2) or monitor:
            grads = self._term_grads(terms, params)
            diag = self.diagnostics_from_grads(grads)
        total.backward()
        if self.pcgrad and len(terms) >= 2:
            flat = self.pcgrad_combine(grads)
            off = 0
            for p in params:
                k = p.numel()
                p.grad = flat[off:off + k].view_as(p).to(p.dtype)
                off += k
            diag["pcgrad"] = True
        if diag is not None:
            self.history.append({k: v for k, v in diag.items() if k != "cosine"} | {"cosine": diag["cosine"]})
        return diag


# ---------------------------------------------------------------------------------------------- training entry
def train_multitask(size: str = "knb-tiny", steps: int = 1000, lambdas: dict | None = None, batch: int = 8,
                    k: int = 4, seq: int = 256, lr: float = 5e-5, tau: float = 0.1, pcgrad: bool = False,
                    monitor_every: int = 25, eval_every: int = 250, eval_n: int = 150, max_lm_regress: float = 0.05,
                    tasks=("friendly", "information"), device: str = "auto", init: Path | None = None,
                    out_dir: Path | None = None, data_dir: Path | None = None, tok=None, seed: int = 1337,
                    log=print) -> dict:
    """Joint KCIN objective on an SFT checkpoint: language + lambda_contrastive * CCRL (+ routing / compute when the
    checkpoint has ANCF / an ACT reasoner and their lambdas are set), with gradient-conflict logging and optional
    PCGrad. Init: checkpoints/<size>_sft/best.pt. Saves checkpoints/<size>_kcin_mt/best.pt ONLY when held-out
    context rank@1 improves over the init AND held-out LM loss rises at most `max_lm_regress`; never writes the
    init checkpoint."""
    from krishna.config import CKPT_DIR
    from krishna.model.friendlm import FriendLM
    from krishna.training import ccrl as C
    from krishna.training.trainer import pick_device
    dev = pick_device(device)
    random.seed(seed)
    torch.manual_seed(seed)
    init = Path(init or CKPT_DIR / f"{size}_sft" / "best.pt")
    out_dir = Path(out_dir or CKPT_DIR / f"{size}_kcin_mt")
    if not init.exists():
        raise FileNotFoundError(f"{init} not found (train sft first)")
    if (out_dir / "best.pt").resolve() == init.resolve():
        raise ValueError("output checkpoint would overwrite the init checkpoint")
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    lambdas = {"contrastive": 1.0, **(lambdas or {})}
    model, extra = FriendLM.load(init, dev)
    model.train()
    fns = make_ccrl_losses(tok, k, seq, tau, seed)
    # routing / compute terms need the standard LM forward; build it from the true replies of the same items
    if lambdas.get("routing") or lambdas.get("compute"):
        def _lm_batch(m, b, ctx):
            if "lm_batch" not in ctx:
                enc = [C.encode_candidate(tok, it, it["reply"], seq) for it in b["items"]]
                L = max(len(i) for i, _ in enc)
                X = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
                M = torch.zeros((len(enc), L))
                for r, (ids, mk) in enumerate(enc):
                    X[r, :len(ids)], M[r, :len(mk)] = torch.tensor(ids), torch.tensor(mk, dtype=torch.float)
                ctx["lm_batch"] = {"input_ids": X[:, :-1].to(dev), "targets": X[:, 1:].to(dev),
                                   "loss_mask": M[:, 1:].to(dev),
                                   "task_ids": torch.tensor([C._task_id(it["task"]) for it in b["items"]], device=dev)}
            return ctx["lm_batch"]
        fns["routing"] = lambda m, b, ctx: routing_loss(m, _lm_batch(m, b, ctx), ctx)
        fns["compute"] = lambda m, b, ctx: compute_loss(m, _lm_batch(m, b, ctx), ctx)
    obj = MultiTaskObjective(fns, lambdas, pcgrad=pcgrad, seed=seed)
    train = C.load_pairs("train", tasks, seed=seed, data_dir=data_dir)
    if len(train) < batch * 2:
        raise RuntimeError(f"only {len(train)} training pairs")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    ev_kw = dict(n=eval_n, seq=seq, tasks=tasks, data_dir=data_dir)
    base = C.evaluate_context_sensitivity(model, tok, dev, **ev_kw)
    log(f"[kcin-mt] before: {base}  lambdas={obj.lambdas}  pcgrad={pcgrad}")
    rng = random.Random(seed)
    pos, best, best_eval, hist, grad_log = 0, -1.0, None, [], []
    for step in range(1, steps + 1):
        if pos + batch > len(train):
            rng.shuffle(train)
            pos = 0
        b = {"items": train[pos:pos + batch]}
        pos += batch
        total, info = obj.compute(model, b)
        if total is None or not torch.isfinite(total):
            log(f"[kcin-mt] step {step}: skipped (no usable terms)")
            continue
        opt.zero_grad(set_to_none=True)
        mon = monitor_every > 0 and (step % monitor_every == 0 or step == 1)
        diag = obj.backward(model, total, info, monitor=mon)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        sched.step()
        if diag is not None and mon:
            grad_log.append({"step": step, **diag})
            log(f"[kcin-mt] step {step} losses {info['losses']} grad_norm {diag['grad_norm']} "
                f"cos {diag['cosine']} conflicts {len(diag['conflicts'])} clip-gnorm {gn:.2f}")
        if step % eval_every == 0 or step == steps:
            ev = C.evaluate_context_sensitivity(model, tok, dev, **ev_kw)
            lm_ok = ev.get("lm_loss_true_reply", 9e9) <= base.get("lm_loss_true_reply", 9e9) * (1 + max_lm_regress)
            hist.append({"step": step, **ev, "lm_ok": lm_ok})
            log(f"[kcin-mt] eval step {step}: {ev} lm_ok={lm_ok}")
            if lm_ok and ev.get("rank1", -1) > max(best, base.get("rank1", 1.0)):
                best, best_eval = ev["rank1"], ev
                model.save(out_dir / "best.pt", extra={**{a: v for a, v in extra.items() if a != "tokenizer_fp"},
                                                       "stage": "kcin_mt", "step": step, "init": str(init),
                                                       "lambdas": obj.lambdas, "pcgrad": pcgrad,
                                                       "eval_before": base, "eval": ev})
    res = {"init": str(init), "before": base, "best": best_eval, "history": hist, "grad_log": grad_log,
           "lambdas": obj.lambdas, "pcgrad": pcgrad, "accepted": best_eval is not None,
           "out": str(out_dir / "best.pt") if best_eval else None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kcin_mt_report.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    if best_eval is None:
        log("[kcin-mt] REJECTED: held-out rank@1 did not improve within the LM-loss budget; nothing saved.")
    return res
