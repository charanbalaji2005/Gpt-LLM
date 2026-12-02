"""Training stage for the Krishna Neural Brain modules on a validated language model.

Two passes per batch (spec: understand -> plan -> generate):
  pass 1  understand: backbone state h_c at the reply boundary -> cognitive head logits
  plan    planner + workspace from h_c (teacher forcing with the gold weak labels with probability tf,
          annealed from 1.0 to tf_min so the decoder learns to use the planner's OWN predictions)
  pass 2  language loss on the reply, conditioned on plan + workspace, with ANCF routing in the stream

L_total = L_lm + aux(ANCF balance + cost [+ ponder]) + w_head * sum L_head + w_route * L_route
          + w_ver * L_verifier + w_emo * L_emotion                      (every component logged separately)

Validation each eval: LM loss of the reply WITH cond (predicted plan, as at inference) vs WITHOUT cond (B0),
head accuracies, verifier in-batch accuracy, GoEmotions dev accuracy. best.pt = lowest conditioned val loss.
Backbone frozen by default; per-module gradient norms are logged to detect dead or exploding modules.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna import tracking
from krishna.brain import labels as L
from krishna.config import TASK_TO_TOKEN, TrainConfig
from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX, ChatDataset
from krishna.training.trainer import amp_dtype, lr_at

HEAD_KEYS = ("intent", "act", "length", "follow_up", "clarify", "complexity")
# weak routing supervision: which module a task should prefer (None = let the router decide)
ROUTE_TARGET = {"reasoning": "reasoner", "math": "reasoner", "dsa": "reasoner"}
GROUPS = ("brain.heads", "brain.planner", "brain.workspace", "brain.ancf", "brain.verifier", "brain.u_proj",
          "reasoner", "memory", "backbone")


class BrainBatcher:
    def __init__(self, ds: ChatDataset, tok, weights: list[float], batch: int, reply_len: int = 64, seed: int = 0):
        self.ds, self.tok, self.batch, self.reply_len = ds, tok, batch, reply_len
        self.g = torch.Generator().manual_seed(seed)
        self.w = torch.as_tensor(weights, dtype=torch.double)
        S = tok.special
        self.assistant = S["<ASSISTANT>"]
        self.task_ids = {S[t] for t in TASK_TO_TOKEN.values()}

    def next(self) -> dict:
        idx = torch.multinomial(self.w, self.batch, True, generator=self.g).tolist()
        return self.make([self.ds.item_with_record(i) for i in idx])

    def make(self, items) -> dict:
        xs, rs = zip(*items)
        out = {k: torch.stack([x[k] for x in xs]) for k in ("input_ids", "targets", "loss_mask")}
        tids = [x["task_id"] for x in xs]
        out["task_ids"] = None if any(t < 0 for t in tids) else torch.tensor(tids)
        labs = [L.record_labels(r) for r in rs]
        out["labels"] = {k: torch.tensor([l[k] for l in labs]) for k in labs[0]}
        out["route_target"] = [ROUTE_TARGET.get(r.get("task")) for r in rs]
        rep = []
        for r in rs:
            reply = r["messages"][-1]["content"] if r["messages"][-1]["role"] == "assistant" else ""
            ids = [self.tok.bos_id] + self.tok.encode(reply)[: self.reply_len - 1]
            rep.append(ids + [self.tok.pad_id] * (self.reply_len - len(ids)))
        out["reply_ids"] = torch.tensor(rep)
        return out


def emotion_batch(tok, data: list[tuple[str, int]], n: int, rng: random.Random, seq: int = 128):
    pick = [data[rng.randrange(len(data))] for _ in range(n)]
    rows, bnd = [], []
    for text, _ in pick:
        ids, _ = tok.encode_chat([{"role": "user", "content": text}], task="friendly", system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        ids = ids[-seq:]
        bnd.append(len(ids) - 1)
        rows.append(ids + [tok.pad_id] * (seq - len(ids)))
    return torch.tensor(rows), torch.tensor(bnd), torch.tensor([e for _, e in pick])


def _head_losses(logits, labels, device):
    out = {}
    for k in HEAD_KEYS:
        y = labels[k].to(device)
        if (y >= 0).any():
            out[k] = F.cross_entropy(logits[k].float(), y, ignore_index=-100)
    return out


def _route_loss(model, out, b, device):
    names = model.brain.ancf.names
    tgt = [names.index(t) if t in names else -100 for t in b["route_target"]]
    if all(t < 0 for t in tgt) or "ancf_probs" not in out:
        return None
    m = b["loss_mask"].to(device).float().unsqueeze(-1)
    p = (out["ancf_probs"] * m).sum(1) / m.sum(1).clamp(min=1.0)             # mean route over reply tokens
    return F.nll_loss(torch.log(p.clamp(min=1e-9)), torch.tensor(tgt, device=device), ignore_index=-100)


def group_grad_norms(model) -> dict[str, float]:
    acc = {g: 0.0 for g in GROUPS}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = next((g for g in GROUPS if n.startswith(g)), "backbone")
        acc[g] += float(p.grad.float().pow(2).sum())
    return {g: math.sqrt(v) for g, v in acc.items() if v > 0}


@torch.no_grad()
def validate(model, tok, batcher_val: BrainBatcher, emo_dev, device, n_batches: int = 8) -> dict:
    model.eval()
    dtype = amp_dtype(device)
    tot = {"lm_cond": 0.0, "lm_plain": 0.0}
    correct = {k: 0 for k in ("intent", "act", "length")}
    counted = {k: 0 for k in correct}
    ver_acc = []
    for _ in range(n_batches):
        b = batcher_val.next()
        x, y, m = b["input_ids"].to(device), b["targets"].to(device), b["loss_mask"].to(device)
        tid = b["task_ids"].to(device) if b["task_ids"] is not None else None
        bnd = model.reply_boundary(x, batcher_val.assistant, batcher_val.task_ids)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            h_c, logits, _ = model.understand(x, bnd, tid)
            cond = model.make_cond(h_c, logits, bnd)                         # predicted plan: inference setting
            tot["lm_cond"] += float(model(x, targets=y, loss_mask=m, task_ids=tid, cond=cond)["loss"])
            tot["lm_plain"] += float(model(x, targets=y, loss_mask=m, task_ids=tid)["loss"])
            r = model.reply_representation(b["reply_ids"].to(device), tok.pad_id)
        _, acc = model.brain.verifier.infonce(h_c, r)
        ver_acc.append(float(acc))
        for k in correct:
            lab = b["labels"][k].to(device)
            ok = lab >= 0
            correct[k] += int((logits[k].argmax(-1)[ok] == lab[ok]).sum())
            counted[k] += int(ok.sum())
    res = {k: v / n_batches for k, v in tot.items()}
    res["cond_gain"] = res["lm_plain"] - res["lm_cond"]
    res.update({f"acc_{k}": correct[k] / max(1, counted[k]) for k in correct})
    res["verifier_acc"] = sum(ver_acc) / len(ver_acc)
    if emo_dev:
        x, bnd, e = emotion_batch(tok, emo_dev, 256, random.Random(0))
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            _, lg, _ = model.understand(x.to(device), bnd.to(device))
        res["acc_emotion"] = float((lg["emotion"].argmax(-1).cpu() == e).float().mean())
    model.train()
    return res


def train_brain(model, tok, tc: TrainConfig, device, out_dir: Path, log=print, train_backbone: bool = False,
                train_memory: bool = True, w_head: float = 0.2, w_route: float = 0.05, w_ver: float = 0.2,
                w_emo: float = 0.2, emotion_every: int = 2, tf_min: float = 0.3, tasks: list[str] | None = None) -> dict:
    assert model.brain is not None, "model was built with brain=False"
    for n, p in model.named_parameters():
        trainable = n.startswith(("brain.", "reasoner.")) or (train_memory and n.startswith("memory.")) or train_backbone
        p.requires_grad_(trainable)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc.lr, betas=(0.9, 0.95), weight_decay=0.0)
    log(f"brain stage: trainable {sum(p.numel() for p in params) / 1e6:.2f}M of {model.num_params() / 1e6:.2f}M "
        f"({'joint' if train_backbone else 'language backbone frozen'})")
    tr = ChatDataset(tok, "train", tc.seq_len, tasks=tasks)
    va = ChatDataset(tok, "val", tc.seq_len, tasks=tasks)
    bt = BrainBatcher(tr, tok, tr.token_balanced_weights(), tc.batch_size, seed=tc.seed)
    bv = BrainBatcher(va, tok, va.token_balanced_weights(), tc.batch_size, seed=tc.seed + 1)
    emo_tr, emo_dev = L.goemotions("train"), L.goemotions("dev")
    log(f"data: {len(tr):,} chat records, {len(emo_tr):,} GoEmotions train / {len(emo_dev):,} dev")
    run = tracking.start_run("brain", model.cfg.name, {"model": model.cfg.to_dict(), "train": asdict(tc),
                                                       "weights": dict(head=w_head, route=w_route, ver=w_ver, emo=w_emo)})
    rng = random.Random(tc.seed)
    dtype = amp_dtype(device)
    best, step, t0 = float("inf"), 0, time.time()
    model.train()
    status = "finished"
    try:
        while step < tc.max_steps:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc)
            tf = max(tf_min, 1.0 - step / max(1, int(0.6 * tc.max_steps)))
            opt.zero_grad(set_to_none=True)
            comps: dict[str, float] = {}
            for _ in range(tc.grad_accum):
                b = bt.next()
                x, y, m = b["input_ids"].to(device), b["targets"].to(device), b["loss_mask"].to(device)
                tid = b["task_ids"].to(device) if b["task_ids"] is not None else None
                bnd = model.reply_boundary(x, bt.assistant, bt.task_ids)
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    h_c, logits, _ = model.understand(x, bnd, tid)
                    gold = {k: v.to(device) for k, v in b["labels"].items()} if rng.random() < tf else None
                    cond = model.make_cond(h_c, logits, bnd, gold=gold)
                    out = model(x, targets=y, loss_mask=m, task_ids=tid, cond=cond)
                    r = model.reply_representation(b["reply_ids"].to(device), tok.pad_id)
                heads = _head_losses(logits, b["labels"], device)
                route = _route_loss(model, out, b, device)
                ver, ver_acc = model.brain.verifier.infonce(h_c, r.detach() if not train_backbone else r)
                loss = out["loss"] + (out["aux_loss"] if out["aux_loss"] is not None else 0)
                loss = loss + w_head * sum(heads.values()) + w_ver * ver
                if route is not None:
                    loss = loss + w_route * route
                if emotion_every and step % emotion_every == 0:
                    ex, eb, ey = emotion_batch(tok, emo_tr, tc.batch_size, rng)
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        _, lg, _ = model.understand(ex.to(device), eb.to(device))
                    emo = F.cross_entropy(lg["emotion"].float(), ey.to(device))
                    loss = loss + w_emo * emo
                    comps["emotion"] = comps.get("emotion", 0) + float(emo) / tc.grad_accum
                (loss / tc.grad_accum).backward()
                for k, v in [("lm", out["loss"]), ("verifier", ver), ("verifier_acc", ver_acc),
                             ("ancf_balance", out.get("ancf_balance_loss")), ("ancf_cost", out.get("ancf_cost_loss")),
                             ("route", route), ("ponder", out.get("ponder"))] + [(f"head_{k}", v) for k, v in heads.items()]:
                    if v is not None:
                        comps[k] = comps.get(k, 0) + float(v) / tc.grad_accum
            gn = group_grad_norms(model)
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            opt.step()
            step += 1
            if step % 10 == 0:
                tracking.log_metrics(run, step, **comps, **{f"gn_{k}": v for k, v in gn.items()}, teacher_forcing=tf)
                if "ancf" in out:
                    tracking.log_metrics(run, step, **{f"route_{n}": a for n, a in zip(out["ancf"]["names"],
                                                                                         out["ancf"]["alpha_mean"])})
            if step % 50 == 0:
                log(f"brain step {step}/{tc.max_steps}  lm {comps['lm']:.3f}  heads "
                    f"{sum(v for k, v in comps.items() if k.startswith('head_')):.3f}  ver acc {comps['verifier_acc']:.2f}"
                    f"  tf {tf:.2f}  {(time.time() - t0) / step:.2f}s/step")
            if step % tc.eval_every == 0 or step == tc.max_steps:
                v = validate(model, tok, bv, emo_dev, device)
                tracking.log_metrics(run, step, **{f"val_{k}": x for k, x in v.items()})
                log(f"  val: {', '.join(f'{k} {x:.3f}' for k, x in v.items())}")
                if v["lm_cond"] < best:
                    best = v["lm_cond"]
                    model.save(out_dir / "best.pt", {"stage": "brain", "step": step, "val": v})
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        tracking.finish_run(run, status)
        model.save(out_dir / "last.pt", {"stage": "brain", "step": step})
    return {"best_val_lm_cond": best, "steps": step}
