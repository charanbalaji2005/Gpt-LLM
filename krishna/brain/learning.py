"""Learning cortex: controlled continual learning from explicit, APPROVED user feedback (KNB H, HCCE 13).

Weights are NEVER changed during a conversation. The cycle is:
  1. feedback   /good, /bad, /correct <better reply> in chat  -> feedback table, status 'pending'
  2. review     friendlm brain feedback list / approve <id> / reject <id>      (a human decides)
  3. learn      friendlm brain learn: fine-tune a COPY of the current checkpoint on approved items
                  corrections + good replies  -> supervised (assistant-only loss)
                  bad replies                 -> unlikelihood loss  -log(1 - p(token))  (preference signal)
                  replay                      -> random held-in SFT records, `replay_ratio` per feedback item,
                                                 against catastrophic forgetting
                  optional EWC                -> lambda/2 * sum_i F_i (theta_i - theta*_i)^2, Fisher F estimated
                                                 on replay batches before learning
  4. validate   held-out SFT loss per task before/after; accept only if no task regresses more than `max_regress`
  5. commit     accepted -> new best.pt (old one kept as best.prev.pt: rollback = `brain rollback`);
                rejected -> learn_rejected.pt, feedback stays approved for a later attempt
"""
from __future__ import annotations

import json
import random
import shutil
import sqlite3
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna.config import STATE_DB

SCHEMA = """CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, t REAL, user TEXT, session TEXT,
    query TEXT, reply TEXT, rating INTEGER, correction TEXT, status TEXT, used_in TEXT)"""


class FeedbackStore:
    def __init__(self, db: Path | None = None):
        self.db = Path(db or STATE_DB)
        with self._c() as c:
            c.execute(SCHEMA)

    def _c(self):
        con = sqlite3.connect(self.db, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def add(self, query: str, reply: str, rating: int, correction: str = "", user: str = "default",
            session: str = "") -> int:
        with self._c() as c:
            cur = c.execute("INSERT INTO feedback(t,user,session,query,reply,rating,correction,status,used_in) "
                            "VALUES(?,?,?,?,?,?,?,?,?)",
                            (time.time(), user, session, query, reply, int(rating), correction, "pending", ""))
            return int(cur.lastrowid)

    def list(self, status: str | None = None) -> list[dict]:
        with self._c() as c:
            q = "SELECT * FROM feedback" + (" WHERE status=?" if status else "") + " ORDER BY id"
            return [dict(r) for r in c.execute(q, (status,) if status else ())]

    def set_status(self, fid: int, status: str) -> bool:
        assert status in ("pending", "approved", "rejected", "used")
        with self._c() as c:
            return c.execute("UPDATE feedback SET status=? WHERE id=?", (status, fid)).rowcount > 0

    def mark_used(self, ids: list[int], tag: str):
        with self._c() as c:
            c.executemany("UPDATE feedback SET status='used', used_in=? WHERE id=?", [(tag, i) for i in ids])


def feedback_examples(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """-> (positive chat records, negative chat records)."""
    pos, neg = [], []
    for f in items:
        u = {"role": "user", "content": f["query"]}
        if f["correction"]:
            pos.append({"task": "friendly", "messages": [u, {"role": "assistant", "content": f["correction"]}]})
            if f["reply"]:
                neg.append({"task": "friendly", "messages": [u, {"role": "assistant", "content": f["reply"]}]})
        elif f["rating"] > 0:
            pos.append({"task": "friendly", "messages": [u, {"role": "assistant", "content": f["reply"]}]})
        elif f["rating"] < 0 and f["reply"]:
            neg.append({"task": "friendly", "messages": [u, {"role": "assistant", "content": f["reply"]}]})
    return pos, neg


def _encode(tok, recs: list[dict], seq: int):
    from krishna.training.data import fit_chat
    rows = []
    for r in recs:
        ids, mask = fit_chat(tok, r["messages"], r.get("task", "friendly"), r.get("context"), seq)
        if sum(mask[1:]) == 0:
            continue
        pad = seq + 1 - len(ids)
        ids, mask = ids + [tok.pad_id] * pad, mask + [0] * pad
        rows.append((ids, mask))
    if not rows:
        return None
    t = torch.tensor([r[0] for r in rows])
    m = torch.tensor([r[1] for r in rows])
    return t[:, :-1], t[:, 1:], m[:, 1:]


def fisher_diagonal(model, batches, device) -> dict[str, torch.Tensor]:
    """Diagonal empirical Fisher of the LM loss over replay batches (EWC baseline)."""
    fis = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.train()
    for x, y, m in batches:
        model.zero_grad(set_to_none=True)
        model(x.to(device), targets=y.to(device), loss_mask=m.to(device))["loss"].backward()
        for n, p in model.named_parameters():
            if p.grad is not None and n in fis:
                fis[n] += p.grad.detach().float().pow(2) / len(batches)
    model.zero_grad(set_to_none=True)
    return fis


def learn_from_feedback(ckpt: Path, tok, device, log=print, steps: int = 60, lr: float = 5e-5, batch: int = 8,
                        seq: int = 256, replay_ratio: int = 8, ewc_lambda: float = 0.0, unlikelihood_w: float = 0.5,
                        max_regress: float = 0.02, store: FeedbackStore | None = None, seed: int = 0) -> dict:
    from krishna.evaluation.diagnostics import sft_val_loss
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import ChatDataset
    store = store or FeedbackStore()
    items = store.list("approved")
    if not items:
        return {"status": "nothing_to_learn", "message": "no APPROVED feedback (use `friendlm brain feedback approve`)"}
    pos, neg = feedback_examples(items)
    rnd = random.Random(seed)
    torch.manual_seed(seed)
    model, extra = FriendLM.load(ckpt, device)
    before = sft_val_loss(model, tok, max_batches=10)
    log(f"held-out loss before: {before}")
    ds = ChatDataset(tok, "train", seq)
    n_replay = max(batch, replay_ratio * len(pos))
    replay = [ds.read(i) for i in rnd.sample(range(len(ds)), min(n_replay, len(ds)))]
    P = _encode(tok, pos, seq)
    N = _encode(tok, neg, seq) if neg else None
    R = _encode(tok, replay, seq)
    params = [p for p in model.parameters() if p.requires_grad]
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()} if ewc_lambda > 0 else None
    fisher = None
    if ewc_lambda > 0:
        rb = [tuple(t[i:i + batch] for t in R) for i in range(0, min(len(R[0]), 8 * batch), batch)]
        fisher = fisher_diagonal(model, rb, device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    hist = []
    for step in range(steps):
        bi = [rnd.randrange(len(P[0])) for _ in range(max(1, batch // (1 + replay_ratio // 2)))] if P else []
        ri = [rnd.randrange(len(R[0])) for _ in range(batch - len(bi))]
        x = torch.cat([P[0][bi], R[0][ri]]) if bi else R[0][ri]
        y = torch.cat([P[1][bi], R[1][ri]]) if bi else R[1][ri]
        m = torch.cat([P[2][bi], R[2][ri]]) if bi else R[2][ri]
        loss = model(x.to(device), targets=y.to(device), loss_mask=m.to(device))["loss"]
        comp = {"sft": float(loss)}
        if N is not None and unlikelihood_w > 0:
            ni = [rnd.randrange(len(N[0])) for _ in range(min(4, len(N[0])))]
            nx, ny, nm = (t[ni].to(device) for t in N)
            logp = torch.log_softmax(model(nx)["logits"].float(), -1).gather(-1, ny.unsqueeze(-1)).squeeze(-1)
            ul = -(torch.log((1 - logp.exp()).clamp(min=1e-6)) * nm).sum() / nm.sum().clamp(min=1)
            loss = loss + unlikelihood_w * ul
            comp["unlikelihood"] = float(ul)
        if fisher is not None:
            ewc = sum((fisher[n] * (p - anchor[n]).pow(2)).sum() for n, p in model.named_parameters() if n in fisher)
            loss = loss + 0.5 * ewc_lambda * ewc
            comp["ewc"] = float(ewc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(comp)
    model.eval()
    after = sft_val_loss(model, tok, max_batches=10)
    regress = {k: round(after[k] - before[k], 4) for k in before if k in after and before[k] > 0}
    worst = max((regress[k] / before[k] for k in regress if k != "mean"), default=0.0)
    accepted = worst <= max_regress
    tag = time.strftime("learn_%Y%m%d_%H%M%S")
    res = {"status": "accepted" if accepted else "rejected", "feedback_items": len(items), "positives": len(pos),
           "negatives": len(neg), "replay": len(replay), "before": before, "after": after, "delta": regress,
           "worst_relative_regression": round(worst, 4), "max_regress": max_regress, "last_losses": hist[-1]}
    ckpt = Path(ckpt)
    if accepted:
        shutil.copy2(ckpt, ckpt.with_name("best.prev.pt"))
        model.save(ckpt, {**extra, "stage": extra.get("stage"), "learned": tag, "learn_result": res})
        store.mark_used([f["id"] for f in items], tag)
    else:
        model.save(ckpt.with_name("learn_rejected.pt"), {**extra, "learn_result": res})
    (ckpt.parent / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def rollback(ckpt: Path) -> bool:
    prev = Path(ckpt).with_name("best.prev.pt")
    if not prev.exists():
        return False
    shutil.copy2(Path(ckpt), Path(ckpt).with_name("best.rolledback.pt"))
    shutil.copy2(prev, Path(ckpt))
    return True
