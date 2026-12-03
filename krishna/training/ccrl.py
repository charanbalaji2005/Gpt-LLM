"""CCRL: Context-aware Contrastive Response Learning.

Problem it targets (knb-tiny gate, 2026-12-03): the SFT model writes fluent replies that barely depend on the
user's message ("My cat died" -> "That's great!"). Plain next-token loss rewards replies that are likely
ANYWHERE; CCRL additionally rewards replies that are likely HERE.

Score of a candidate reply y for context x = the language model's own length-normalised log-likelihood

    s(x, y) = (1/|y|) * sum_t log p(y_t | x, y_<t)            (normalisation removes length bias)

so the gradient reaches the shared Transformer and the GENERATOR itself learns to prefer appropriate replies
(no separate classifier; the HCCE RelevanceVerifier stays an independent second opinion).

For each context x_i with true reply y_i+ and negatives y_ij- (other conversations' replies in the batch,
preferably the same task, plus generic stock replies):

    L_CCRL = -log  exp(s(x,y+)/tau) / ( exp(s(x,y+)/tau) + sum_j exp(s(x,y_j-)/tau) )      (InfoNCE)
    L      = L_LM(y+) + lambda * L_CCRL

False negatives: a negative whose words overlap the true reply (Jaccard >= 0.5) or are identical is dropped,
so alternative valid replies are not pushed down. The language-modelling term keeps the model fluent; the
validation gate rejects a checkpoint whose held-out LM loss rises more than `max_lm_regress`.

Context sensitivity (evaluation, no generation):
    rank@1      true reply ranked first among k candidates (chance 1/k)
    ctx_gain    mean_i [ s(x_i, y_i) - s(x_shuffled, y_i) ]   > 0 means the message changes what is likely
    generic@1   fraction of items where a generic stock reply outscores the true reply
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna.config import PROCESSED_DIR, TASKS

# Stock replies the knb-tiny SFT model produced for unrelated inputs (gate report 2026-12-03). Used as
# negatives only when they do not overlap the true reply.
GENERIC_REPLIES = [
    "I'm sorry to hear that.", "That's great! I hope you have a good time.", "I bet you are so excited.",
    "I'm sorry, I hate it.", "That is so good to hear! What happened?", "I'm not sure what you mean.",
    "I hope that helps.", "Oh my goodness.", "That's a lot of fun!", "I'm glad you're right.",
]
DEFAULT_TASKS = ("friendly", "information")
_WORD = re.compile(r"[a-z0-9']+")


def _words(s: str) -> set[str]:
    return set(_WORD.findall(s.lower()))


def is_false_negative(pos: str, neg: str, thresh: float = 0.5) -> bool:
    a, b = _words(pos), _words(neg)
    if pos.strip().lower() == neg.strip().lower():
        return True
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= thresh


def load_pairs(split: str, tasks=DEFAULT_TASKS, limit: int | None = None, min_reply_words: int = 3,
               seed: int = 0, data_dir: Path | None = None) -> list[dict]:
    """(context messages, true reply) pairs from processed chat files; the reply is the LAST assistant turn."""
    root = (data_dir or PROCESSED_DIR) / split
    out: list[dict] = []
    for task in tasks:
        f = root / f"chat_{task}.jsonl"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
                    continue
                reply = msgs[-1]["content"].strip()
                if len(reply.split()) < min_reply_words:
                    continue
                out.append({"msgs": msgs[:-1], "reply": reply, "task": task, "ctx": r.get("context")})
    random.Random(seed).shuffle(out)
    return out[:limit] if limit else out


def candidates_for(items: list[dict], i: int, k: int, rng: random.Random, generic: int = 1) -> list[str]:
    """True reply first, then up to k negatives: same-task replies from other items, then generic replies."""
    pos = items[i]["reply"]
    same = [j for j in range(len(items)) if j != i and items[j]["task"] == items[i]["task"]]
    other = [j for j in range(len(items)) if j != i and items[j]["task"] != items[i]["task"]]
    rng.shuffle(same)
    rng.shuffle(other)
    negs: list[str] = []
    for j in same + other:
        if len(negs) >= k - generic:
            break
        if not is_false_negative(pos, items[j]["reply"]):
            negs.append(items[j]["reply"])
    for g in rng.sample(GENERIC_REPLIES, len(GENERIC_REPLIES)):
        if len(negs) >= k:
            break
        if not is_false_negative(pos, g):
            negs.append(g)
    return [pos] + negs


def encode_candidate(tok, item: dict, reply: str, seq: int) -> tuple[list[int], list[int]]:
    """Same template and truncation as SFT (fit_chat); loss mask restricted to the FINAL reply."""
    from krishna.training.data import fit_chat
    msgs = item["msgs"] + [{"role": "assistant", "content": reply}]
    ids, mask = fit_chat(tok, msgs, item["task"], item.get("ctx"), seq)
    a_id = tok.special["<ASSISTANT>"]
    last = max((p for p, t in enumerate(ids) if t == a_id), default=-1)
    mask = [m if p > last else 0 for p, m in enumerate(mask)]
    return ids, mask


def score_sequences(model, seqs: list[tuple[list[int], list[int]]], task_ids: list[int], pad_id: int, device,
                    use_task_ids: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (s: length-normalised log-likelihood per sequence, nll_sum, n_tokens)."""
    L = max(len(ids) for ids, _ in seqs)
    X = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    M = torch.zeros((len(seqs), L), dtype=torch.float)
    for r, (ids, mask) in enumerate(seqs):
        X[r, :len(ids)] = torch.tensor(ids)
        M[r, :len(mask)] = torch.tensor(mask, dtype=torch.float)
    X, M = X.to(device), M.to(device)
    tids = torch.tensor(task_ids, device=device) if use_task_ids else None
    logits = model(X[:, :-1], task_ids=tids)["logits"].float()
    logp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), X[:, 1:].reshape(-1),
                            reduction="none").view(len(seqs), -1)
    m = M[:, 1:]
    n = m.sum(1).clamp(min=1.0)
    tok_lp = (logp * m).sum(1)
    return tok_lp / n, -tok_lp, n


def _task_id(task: str) -> int:
    return TASKS.index(task) if task in TASKS else 0


def ccrl_batch_loss(model, tok, items: list[dict], k: int, seq: int, tau: float, lam: float, device,
                    rng: random.Random) -> tuple[torch.Tensor, dict]:
    seqs, tids, groups = [], [], []
    for i, it in enumerate(items):
        cands = candidates_for(items, i, k, rng)
        start = len(seqs)
        for c in cands:
            ids, mask = encode_candidate(tok, it, c, seq)
            if sum(mask) == 0:
                if c is cands[0]:
                    break          # true reply truncated away: skip this context entirely
                continue
            seqs.append((ids, mask))
            tids.append(_task_id(it["task"]))
        if len(seqs) - start >= 2 and len(seqs) > start:
            groups.append((start, len(seqs)))
        else:
            del seqs[start:]
            del tids[start:]
    if not groups:
        return None, {}
    s, nll, n = score_sequences(model, seqs, tids, tok.pad_id, device)
    pos = torch.tensor([a for a, _ in groups], device=device)
    lm = nll[pos].sum() / n[pos].sum()
    nce, acc = [], 0
    for a, b in groups:
        z = s[a:b] / tau
        nce.append(-F.log_softmax(z, 0)[0])
        acc += int(torch.argmax(z).item() == 0)
    l_ccrl = torch.stack(nce).mean()
    return lm + lam * l_ccrl, {"lm": float(lm), "ccrl": float(l_ccrl), "rank1": acc / len(groups),
                               "groups": len(groups)}


@torch.no_grad()
def evaluate_context_sensitivity(model, tok, device, split: str = "val", n: int = 200, k: int = 10,
                                 seq: int = 256, tasks=DEFAULT_TASKS, seed: int = 1, data_dir: Path | None = None,
                                 batch: int = 4) -> dict:
    """Held-out: rank@1 / MRR among k candidates, shuffled-context gain, generic-reply preference, LM loss."""
    was = model.training
    model.eval()
    items = load_pairs(split, tasks, limit=max(n * 3, 50), seed=seed, data_dir=data_dir)
    rng = random.Random(seed)
    rank1 = mrr = gen1 = 0
    gains: list[float] = []
    nll_tot = tok_tot = 0.0
    used = 0
    for i, it in enumerate(items):
        if used >= n:
            break
        cands = candidates_for(items, i, k - 1, rng, generic=0)
        gen = [g for g in GENERIC_REPLIES if not is_false_negative(it["reply"], g)]
        other = items[(i + 1 + rng.randrange(len(items) - 1)) % len(items)] if len(items) > 1 else it
        enc = [encode_candidate(tok, it, c, seq) for c in cands]
        if sum(enc[0][1]) == 0 or len(cands) < 2:
            continue
        shuf = encode_candidate(tok, {**it, "msgs": other["msgs"], "ctx": other.get("ctx")}, it["reply"], seq)
        g_enc = [encode_candidate(tok, it, g, seq) for g in gen]
        allseq = [e for e in enc + [shuf] + g_enc if sum(e[1]) > 0]
        if len(allseq) != len(enc) + 1 + len(g_enc):
            continue
        tid = _task_id(it["task"])
        scores = []
        for b0 in range(0, len(allseq), max(1, batch * k)):
            s, nll, nt = score_sequences(model, allseq[b0:b0 + batch * k], [tid] * len(allseq[b0:b0 + batch * k]),
                                         tok.pad_id, device)
            scores.append(s.float().cpu())
            if b0 == 0:
                nll_tot += float(nll[0])
                tok_tot += float(nt[0])
        s = torch.cat(scores)
        sc, s_shuf, s_gen = s[:len(enc)], s[len(enc)], s[len(enc) + 1:]
        r = int((sc > sc[0]).sum().item()) + 1
        rank1 += int(r == 1)
        mrr += 1.0 / r
        gains.append(float(sc[0] - s_shuf))
        gen1 += int(len(s_gen) > 0 and float(s_gen.max()) > float(sc[0]))
        used += 1
    model.train(was)
    if not used:
        return {"n": 0}
    return {"n": used, "k": k, "rank1": round(rank1 / used, 4), "mrr": round(mrr / used, 4),
            "chance": round(1 / k, 4), "ctx_gain": round(sum(gains) / used, 4),
            "ctx_gain_pos_frac": round(sum(g > 0 for g in gains) / used, 4),
            "generic_beats_true": round(gen1 / used, 4),
            "lm_loss_true_reply": round(nll_tot / max(tok_tot, 1.0), 4)}


def train_ccrl(init_ckpt: Path, tok, device, out_dir: Path, steps: int = 2000, batch: int = 8, k: int = 4,
               seq: int = 256, lr: float = 5e-5, tau: float = 0.1, lam: float = 1.0, eval_every: int = 250,
               eval_n: int = 150, max_lm_regress: float = 0.05, tasks=DEFAULT_TASKS, n_train: int | None = None,
               seed: int = 1337, log=print, data_dir: Path | None = None) -> dict:
    """Joint LM + InfoNCE fine-tuning of the WHOLE model from an SFT checkpoint. Never overwrites `init_ckpt`:
    saves `out_dir/best.pt` only when held-out rank@1 improves AND held-out LM loss stays within
    `max_lm_regress` (relative) of the starting checkpoint."""
    from krishna.model.friendlm import FriendLM
    random.seed(seed)
    torch.manual_seed(seed)
    model, extra = FriendLM.load(init_ckpt, device)
    model.train()
    train = load_pairs("train", tasks, limit=n_train, seed=seed, data_dir=data_dir)
    if len(train) < batch * 2:
        raise RuntimeError(f"only {len(train)} training pairs found in {data_dir or PROCESSED_DIR}/train")
    use_amp = device == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else (torch.float16 if use_amp else None)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    base = evaluate_context_sensitivity(model, tok, device, n=eval_n, seq=seq, tasks=tasks, data_dir=data_dir)
    log(f"[ccrl] before: {base}")
    best, best_eval, hist = -1.0, None, []
    rng = random.Random(seed)
    pos = 0
    out_dir = Path(out_dir)
    for step in range(1, steps + 1):
        if pos + batch > len(train):
            rng.shuffle(train)
            pos = 0
        items = train[pos:pos + batch]
        pos += batch
        with torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False):
            loss, st = ccrl_batch_loss(model, tok, items, k, seq, tau, lam, device, rng)
        if loss is None or not torch.isfinite(loss):
            log(f"[ccrl] step {step}: skipped ({'no usable contexts' if loss is None else 'non-finite loss'})")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            log(f"[ccrl] step {step}/{steps} loss {float(loss):.4f} lm {st['lm']:.4f} ccrl {st['ccrl']:.4f} "
                f"train-rank1 {st['rank1']:.2f} gnorm {gn:.2f} lr {sched.get_last_lr()[0]:.2e}")
        if step % eval_every == 0 or step == steps:
            ev = evaluate_context_sensitivity(model, tok, device, n=eval_n, seq=seq, tasks=tasks, data_dir=data_dir)
            lm_ok = ev.get("lm_loss_true_reply", 9e9) <= base.get("lm_loss_true_reply", 9e9) * (1 + max_lm_regress)
            hist.append({"step": step, **ev, "lm_ok": lm_ok})
            log(f"[ccrl] eval step {step}: {ev}  lm_ok={lm_ok}")
            if lm_ok and ev.get("rank1", -1) > best and ev.get("rank1", -1) > base.get("rank1", 1.0):
                best, best_eval = ev["rank1"], ev
                model.save(out_dir / "best.pt", extra={**{k_: v for k_, v in extra.items() if k_ != "tokenizer_fp"},
                                                       "stage": "ccrl", "step": step, "init": str(init_ckpt),
                                                       "ccrl": {"tau": tau, "lambda": lam, "k": k, "lr": lr},
                                                       "eval_before": base, "eval": ev})
                log(f"[ccrl] saved {out_dir / 'best.pt'}")
    res = {"before": base, "best": best_eval, "history": hist, "accepted": best_eval is not None,
           "out": str(out_dir / "best.pt") if best_eval else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ccrl_report.json").write_text(json.dumps(res, indent=2))
    if best_eval is None:
        log("[ccrl] REJECTED: no checkpoint improved held-out rank@1 without raising LM loss; nothing saved.")
    return res
