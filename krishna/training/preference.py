"""Preference optimisation (DPO, spec 32) and RL with verifiable rewards (RLVR, GRPO-style, spec 33).

DPO   L = -log sigma( beta * [ (log pi(c) - log ref(c)) - (log pi(r) - log ref(r)) ] )
      pi = trained policy, ref = FROZEN copy of the starting checkpoint. Pairs come from human-approved
      feedback (/correct -> chosen = correction, rejected = model reply) or a JSONL of approved pairs.
      Monitored: preference accuracy, reward margin, length bias (chosen-rejected length gap vs. margin),
      held-out SFT loss before/after; accepted only if no task regresses more than `max_regress` (else rollback).
RLVR  for each prompt, G sampled completions; reward from a DETERMINISTIC verifier (krishna.training.selfplay);
      group-relative advantage A = (r - mean_g r) / (std_g r + eps) (GRPO); loss = -A * log pi(y)/|y|
      + kl_coef * KL(pi || ref) (k3 estimator per token). Monitored: mean reward, entropy, KL, response length,
      reward-hacking signals (rewards rising while format collapses to one string, or length collapsing).
Neither ever uses an external model as a judge.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def _encode_pair(tok, prompt_msgs: list[dict], response: str, seq: int, task: str = "friendly"):
    from krishna.training.data import fit_chat
    ids, mask = fit_chat(tok, prompt_msgs + [{"role": "assistant", "content": response}], task, None, seq)
    return ids, mask


def batch_logp(model, tok, items: list[tuple[list[dict], str]], seq: int, device, task: str = "friendly",
               with_entropy: bool = False):
    """Sum of log-probs of each response (assistant tokens only) under `model`. Returns (logp[B], ntok[B][, ent])."""
    enc = [_encode_pair(tok, p, r, seq, task) for p, r in items]
    L = max(len(i) for i, _ in enc)
    ids = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
    msk = torch.zeros((len(enc), L))
    for b, (i, m) in enumerate(enc):
        ids[b, :len(i)] = torch.tensor(i)
        msk[b, :len(m)] = torch.tensor(m, dtype=torch.float)
    ids, msk = ids.to(device), msk.to(device)
    logits = model(ids[:, :-1])["logits"].float()
    lp = torch.log_softmax(logits, -1)
    tok_lp = lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    m = msk[:, 1:]
    out = (tok_lp * m).sum(-1), m.sum(-1)
    if with_entropy:
        ent = -(lp.exp() * lp).sum(-1)
        out = out + ((ent * m).sum(-1) / m.sum(-1).clamp(min=1),)
    return out


def dpo_loss(pc, pr, rc, rr, beta: float):
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), margin.detach()


def load_pairs(path: Path | None = None, store=None) -> list[dict]:
    """Approved preference pairs: {"prompt": [...messages] or str, "chosen": str, "rejected": str}."""
    pairs = []
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                p = r["prompt"] if isinstance(r["prompt"], list) else [{"role": "user", "content": r["prompt"]}]
                if r.get("chosen") and r.get("rejected") and r["chosen"] != r["rejected"]:
                    pairs.append({"prompt": p, "chosen": r["chosen"], "rejected": r["rejected"]})
    if store is not None:
        for f in store.list("approved"):
            if f["correction"] and f["reply"] and f["correction"] != f["reply"]:
                pairs.append({"prompt": [{"role": "user", "content": f["query"]}], "chosen": f["correction"],
                              "rejected": f["reply"], "feedback_id": f["id"]})
    return pairs


def train_dpo(ckpt: Path, tok, device, pairs: list[dict], beta: float = 0.1, lr: float = 5e-6, steps: int = 100,
              batch: int = 4, seq: int = 256, val_frac: float = 0.2, max_regress: float = 0.02, log=print,
              seed: int = 0, out_name: str = "dpo") -> dict:
    from krishna.evaluation.diagnostics import sft_val_loss
    from krishna.model.friendlm import FriendLM
    if len(pairs) < 2:
        return {"status": "nothing_to_learn", "message": "need at least 2 approved preference pairs"}
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pairs = pairs[:]
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_frac))
    val, train = pairs[:n_val], pairs[n_val:] or pairs[:1]
    policy, extra = FriendLM.load(ckpt, device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def pref_acc(model, ps):
        model.eval()
        c, _ = batch_logp(model, tok, [(p["prompt"], p["chosen"]) for p in ps], seq, device)
        r, _ = batch_logp(model, tok, [(p["prompt"], p["rejected"]) for p in ps], seq, device)
        rc, _ = batch_logp(ref, tok, [(p["prompt"], p["chosen"]) for p in ps], seq, device)
        rr, _ = batch_logp(ref, tok, [(p["prompt"], p["rejected"]) for p in ps], seq, device)
        return float(((c - rc) > (r - rr)).float().mean()), float((c - r).mean())

    before = sft_val_loss(policy, tok, max_batches=10)
    acc0 = pref_acc(policy, val)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    hist = []
    policy.train()
    for step in range(steps):
        b = [train[rng.randrange(len(train))] for _ in range(batch)]
        pc, nc = batch_logp(policy, tok, [(p["prompt"], p["chosen"]) for p in b], seq, device)
        pr, nr = batch_logp(policy, tok, [(p["prompt"], p["rejected"]) for p in b], seq, device)
        with torch.no_grad():
            rc, _ = batch_logp(ref, tok, [(p["prompt"], p["chosen"]) for p in b], seq, device)
            rr, _ = batch_logp(ref, tok, [(p["prompt"], p["rejected"]) for p in b], seq, device)
        loss, margin = dpo_loss(pc, pr, rc, rr, beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        hist.append({"loss": float(loss), "margin": float(margin.mean()), "acc": float((margin > 0).float().mean()),
                     "len_gap": float((nc - nr).mean())})
    policy.eval()
    acc1 = pref_acc(policy, val)
    after = sft_val_loss(policy, tok, max_batches=10)
    worst = max(((after[k] - before[k]) / before[k] for k in before if k != "mean" and k in after and before[k] > 0),
                default=0.0)
    margins = torch.tensor([h["margin"] for h in hist])
    gaps = torch.tensor([h["len_gap"] for h in hist])
    length_corr = float(torch.corrcoef(torch.stack([margins, gaps]))[0, 1]) if len(hist) > 2 and gaps.std() > 0 else 0.0
    res = {"status": "accepted" if (worst <= max_regress and acc1[0] >= acc0[0]) else "rejected",
           "pairs_train": len(train), "pairs_val": len(val), "val_pref_acc_before": acc0[0], "val_pref_acc_after": acc1[0],
           "val_logp_gap_after": acc1[1], "sft_val_before": before, "sft_val_after": after,
           "worst_relative_regression": round(worst, 4), "length_bias_corr": round(length_corr, 3),
           "last": hist[-1], "beta": beta}
    ckpt = Path(ckpt)
    out = ckpt.parent.parent / f"{ckpt.parent.name.split('_')[0]}_{out_name}"
    if res["status"] == "accepted":
        policy.save(out / "best.pt", {**extra, "stage": out_name, "result": res})
    else:
        policy.save(out / "rejected.pt", {**extra, "stage": out_name, "result": res})
    res["saved"] = str(out)
    return res


# ---------------------------------------------------------------- RLVR (GRPO-style)
@torch.no_grad()
def _sample(model, tok, prompt: str, g, task="reasoning"):
    from krishna.inference.generate import generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    ids, _ = tok.encode_chat([{"role": "user", "content": prompt}], task=task, system=SYSTEM_PROMPT,
                             add_generation_prompt=True)
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    new, _ = generate(model, ids, {tok.end_turn_id, tok.eos_id}, g, TASK_INDEX.get(task), None, None, banned)
    return tok.decode(new).strip()


def train_rlvr(ckpt: Path, tok, device, steps: int = 100, group: int = 4, prompts_per_step: int = 4,
               difficulty: int = 1, domains: list[str] | None = None, lr: float = 2e-6, kl_coef: float = 0.05,
               temperature: float = 0.9, max_new_tokens: int = 48, seq: int = 256, eval_n: int = 64,
               max_regress: float = 0.03, log=print, seed: int = 0) -> dict:
    from krishna.evaluation.diagnostics import sft_val_loss
    from krishna.inference.generate import GenConfig
    from krishna.model.friendlm import FriendLM
    from krishna.training.selfplay import task_batch, verify
    torch.manual_seed(seed)
    policy, extra = FriendLM.load(ckpt, device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    def eval_acc(model, n, s):
        model.eval()
        ts = task_batch(n, difficulty, domains, seed=s)
        g0 = GenConfig(max_new_tokens=max_new_tokens, temperature=0.0)
        return sum(verify(t, _sample(model, tok, t.prompt, g0))[0] for t in ts) / max(1, n)

    held_seed = 10_000 + seed                        # held-out tasks: different generator seed than training
    acc0 = eval_acc(policy, eval_n, held_seed)
    before = sft_val_loss(policy, tok, max_batches=8)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for step in range(steps):
        tasks = task_batch(prompts_per_step, difficulty, domains, seed=seed * 7919 + step)
        items, adv, rewards, texts = [], [], [], []
        for t in tasks:
            g = GenConfig(max_new_tokens=max_new_tokens, temperature=temperature, seed=step * 131 + len(items))
            outs = [_sample(policy, tok, t.prompt, GenConfig(**{**g.__dict__, "seed": g.seed + k})) for k in range(group)]
            rs = torch.tensor([verify(t, o)[0] for o in outs])
            a = (rs - rs.mean()) / (rs.std(unbiased=False) + 1e-6)
            for o, ai in zip(outs, a.tolist()):
                items.append(([{"role": "user", "content": t.prompt}], o or "."))
                adv.append(ai)
            rewards += rs.tolist()
            texts += outs
        policy.train()
        lp, n, ent = batch_logp(policy, tok, items, seq, device, task="reasoning", with_entropy=True)
        with torch.no_grad():
            rlp, _ = batch_logp(ref, tok, items, seq, device, task="reasoning")
        A = torch.tensor(adv, device=device)
        pg = -(A * lp / n.clamp(min=1)).mean()
        log_ratio = (rlp - lp) / n.clamp(min=1)                 # per-token mean
        kl = (log_ratio.exp() - 1 - log_ratio).mean()           # k3 estimator, >= 0
        loss = pg + kl_coef * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        uniq = len(set(texts)) / max(1, len(texts))
        h = {"reward": sum(rewards) / len(rewards), "kl": float(kl), "entropy": float(ent.mean()),
             "len": float(n.float().mean()), "unique_frac": uniq}
        hist.append(h)
        if (step + 1) % 10 == 0:
            log(f"rlvr {step + 1}/{steps} reward {h['reward']:.3f} kl {h['kl']:.4f} entropy {h['entropy']:.2f} "
                f"len {h['len']:.1f} unique {uniq:.2f} ({(time.time() - t0) / (step + 1):.1f}s/step)")
    acc1 = eval_acc(policy, eval_n, held_seed)
    after = sft_val_loss(policy, tok, max_batches=8)
    worst = max(((after[k] - before[k]) / before[k] for k in before if k != "mean" and k in after and before[k] > 0),
                default=0.0)
    first, last = hist[: max(1, len(hist) // 5)], hist[-max(1, len(hist) // 5):]
    hacking = []
    if sum(h["unique_frac"] for h in last) / len(last) < 0.3:
        hacking.append("completions collapsed to few distinct strings")
    if sum(h["len"] for h in last) / len(last) < 0.5 * sum(h["len"] for h in first) / len(first):
        hacking.append("response length collapsed")
    if acc1 < acc0 and sum(h["reward"] for h in last) > sum(h["reward"] for h in first):
        hacking.append("training reward rose while held-out accuracy fell")
    res = {"status": "accepted" if (acc1 >= acc0 and worst <= max_regress and not hacking) else "rejected",
           "heldout_acc_before": acc0, "heldout_acc_after": acc1, "sft_val_before": before, "sft_val_after": after,
           "worst_relative_regression": round(worst, 4), "reward_hacking_signals": hacking,
           "last": hist[-1] if hist else {}, "domains": domains, "difficulty": difficulty}
    ckpt = Path(ckpt)
    out = ckpt.parent.parent / f"{ckpt.parent.name.split('_')[0]}_rlvr"
    policy.save(out / ("best.pt" if res["status"] == "accepted" else "rejected.pt"), {**extra, "stage": "rlvr", "result": res})
    res["saved"] = str(out)
    return res
