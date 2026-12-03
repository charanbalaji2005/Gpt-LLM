"""KCIN reinforcement learning with VERIFIABLE rewards (spec 17-19), extending krishna/training/preference.py.

What already existed (preference.train_rlvr): GRPO group-relative advantages, k3 KL to a frozen reference, entropy
logging, G rollouts per prompt, grad clipping, three reward-hacking signals. This module adds what was missing and
REUSES the rest (preference._sample for rollouts, preference._encode_pair for the chat template,
selfplay.task_batch / selfplay.verify for deterministic rewards - arithmetic, logic, causal and abstract envs):

  algo='reinforce'  REINFORCE with an EMA baseline:            A_i = r_i - b,   b <- m*b + (1-m)*mean(r)
  algo='grpo'       group-relative advantage (per prompt):     A_ig = (r_ig - mean_g r) / (std_g r + eps)
  algo='ppo'        GRPO advantages + PPO-clip surrogate over `ppo_epochs` passes on the same rollouts:
                    L = -mean_t min(rho_t A, clip(rho_t, 1-eps, 1+eps) A),  rho_t = pi(y_t) / pi_old(y_t)
  KL               per-token k3 estimator to a FROZEN copy of the init checkpoint (always >= 0)
  reward_norm      'running' (Welford running mean/std over all rewards seen) | 'none'; GRPO/PPO are already
                   group-normalised, the running statistics then only feed REINFORCE and the logs
  entropy          token entropy of the policy on its own samples, logged every step (optional bonus coef)
  hacking monitor  `RewardHackingMonitor`: completion collapse, length collapse/explosion, length-distribution
                   shift (> 3 pooled std), truncation surge, entropy collapse, training reward up while held-out
                   VERIFIED accuracy falls, and a large train-reward vs held-out-accuracy gap.

Rewards come only from deterministic program checkers; no LLM judge, no SymPy, no RAG, no web.

Status: IMPLEMENTED and unit-tested on tiny CPU models (a GRPO/PPO step changes weights, KL is computed, the gate
never overwrites the init checkpoint). NOT yet trained on a real checkpoint; no accuracy numbers are claimed.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

ALGOS = ("reinforce", "grpo", "ppo")


@dataclass
class RLConfig:
    algo: str = "grpo"
    group: int = 4                    # rollouts per prompt
    prompts_per_step: int = 4
    ppo_epochs: int = 2               # used only by algo='ppo'
    clip_eps: float = 0.2
    kl_coef: float = 0.05
    entropy_coef: float = 0.0         # 0 = monitor only
    reward_norm: str = "running"      # 'running' | 'none'
    baseline_momentum: float = 0.9    # REINFORCE EMA baseline
    max_grad_norm: float = 1.0
    temperature: float = 0.9
    max_new_tokens: int = 48
    seq: int = 256
    task: str = "reasoning"

    def __post_init__(self):
        if self.algo not in ALGOS:
            raise ValueError(f"algo must be one of {ALGOS}, got {self.algo!r}")
        if self.reward_norm not in ("running", "none"):
            raise ValueError("reward_norm must be 'running' or 'none'")


class RunningStats:
    """Welford running mean / std of rewards (reward normalisation across steps)."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, xs):
        for x in xs:
            self.n += 1
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.n) if self.n > 1 else 1.0

    def normalize(self, r: torch.Tensor) -> torch.Tensor:
        return (r - self.mean) / (self.std + 1e-6) if self.n > 1 else r - r.mean()


@dataclass
class RLState:
    stats: RunningStats = field(default_factory=RunningStats)
    baseline: float | None = None


def compute_advantages(R: torch.Tensor, cfg: RLConfig, state: RLState) -> torch.Tensor:
    """R: [prompts, group] raw rewards -> flat advantages [prompts*group]. Updates running stats / baseline."""
    R = R.float()
    if cfg.algo in ("grpo", "ppo"):
        A = (R - R.mean(1, keepdim=True)) / (R.std(1, unbiased=False, keepdim=True) + 1e-6)
        state.stats.update(R.flatten().tolist())
        return A.flatten()
    Rn = state.stats.normalize(R) if cfg.reward_norm == "running" else R
    m = float(Rn.mean())
    b = m if state.baseline is None else state.baseline
    A = (Rn - b).flatten()
    state.baseline = cfg.baseline_momentum * b + (1 - cfg.baseline_momentum) * m
    state.stats.update(R.flatten().tolist())
    return A


def token_logps(model, tok, items: list[tuple[list[dict], str]], seq: int, device, task: str = "reasoning",
                with_entropy: bool = False):
    """Per-token log-probs of each response under `model` (same template as preference.batch_logp, but with the
    task id the sampler used, and per-token so PPO can clip each token's ratio).
    Returns (logp [B,T], mask [B,T][, entropy [B] = mean token entropy over the response])."""
    from krishna.training.data import TASK_INDEX
    from krishna.training.preference import _encode_pair
    enc = [_encode_pair(tok, p, r, seq, task) for p, r in items]
    L = max(len(i) for i, _ in enc)
    ids = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
    msk = torch.zeros((len(enc), L))
    for b, (i, m) in enumerate(enc):
        ids[b, :len(i)] = torch.tensor(i)
        msk[b, :len(m)] = torch.tensor(m, dtype=torch.float)
    ids, msk = ids.to(device), msk.to(device)
    tid = torch.full((len(enc),), TASK_INDEX[task], device=device) if task in TASK_INDEX else None
    logits = model(ids[:, :-1], task_ids=tid)["logits"].float()
    lp = torch.log_softmax(logits, -1)
    tok_lp = lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    m = msk[:, 1:]
    if not with_entropy:
        return tok_lp, m
    ent = -(lp.exp() * lp).sum(-1)
    return tok_lp, m, (ent * m).sum(-1) / m.sum(-1).clamp(min=1)


def kl_k3(lp: torch.Tensor, ref_lp: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimator of KL(pi || ref), averaged over response tokens. Always >= 0."""
    r = ref_lp - lp
    return ((r.exp() - 1 - r) * m).sum() / m.sum().clamp(min=1)


def policy_loss(lp, old_lp, m, A, cfg: RLConfig) -> torch.Tensor:
    """REINFORCE/GRPO: -A * mean_t log pi;  PPO: clipped surrogate per token (old_lp detached)."""
    n = m.sum(1).clamp(min=1)
    if cfg.algo == "ppo":
        ratio = (lp - old_lp).exp()
        surr = torch.minimum(ratio * A[:, None], ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * A[:, None])
        return -((surr * m).sum(1) / n).mean()
    return -(A * (lp * m).sum(1) / n).mean()


def rollout(policy, tok, tasks, cfg: RLConfig, step: int):
    """cfg.group samples per task, rewarded by the deterministic verifier. Returns items, rewards [P,G], meta."""
    from krishna.inference.generate import GenConfig
    from krishna.training.preference import _sample
    from krishna.training.selfplay import verify
    items, R, texts, fmt, lens, trunc = [], [], [], [], [], []
    for pi, t in enumerate(tasks):
        row = []
        for g in range(cfg.group):
            gc = GenConfig(max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                           seed=step * 7919 + pi * 131 + g)
            o = _sample(policy, tok, t.prompt, gc, task=cfg.task)
            r, det = verify(t, o)
            row.append(r)
            items.append(([{"role": "user", "content": t.prompt}], o or "."))
            texts.append(o)
            fmt.append(float(det.get("format", det.get("parsed", True)) is not False))
            n = len(tok.encode(o)) if o else 0
            lens.append(n)
            trunc.append(float(n >= cfg.max_new_tokens - 1))
        R.append(row)
    return items, torch.tensor(R, dtype=torch.float), {"texts": texts, "format": fmt, "lens": lens, "trunc": trunc}


def rl_step(policy, ref, opt, tok, tasks, cfg: RLConfig, state: RLState, device, step: int = 0) -> dict:
    """One RL update on fresh rollouts. Returns monitoring stats (reward, kl, entropy, lengths, grad norm, ...)."""
    items, R, meta = rollout(policy, tok, tasks, cfg, step)
    A = compute_advantages(R, cfg, state).to(device)
    policy.eval()                                    # dropout off: old/new log-probs comparable; grads still flow
    with torch.no_grad():
        ref_lp, _ = token_logps(ref, tok, items, cfg.seq, device, cfg.task)
        old_lp, _ = token_logps(policy, tok, items, cfg.seq, device, cfg.task)
    epochs = cfg.ppo_epochs if cfg.algo == "ppo" else 1
    gn = kl = ent = pg = clipfrac = 0.0
    for _ in range(epochs):
        lp, m, e = token_logps(policy, tok, items, cfg.seq, device, cfg.task, with_entropy=True)
        pl = policy_loss(lp, old_lp, m, A, cfg)
        k = kl_k3(lp, ref_lp, m)
        loss = pl + cfg.kl_coef * k - cfg.entropy_coef * e.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm))
        opt.step()
        with torch.no_grad():
            ratio = (lp - old_lp).exp()
            clipfrac = float((((ratio - 1).abs() > cfg.clip_eps).float() * m).sum() / m.sum().clamp(min=1))
        kl, ent, pg = float(k), float(e.mean()), float(pl)
    texts = meta["texts"]
    return {"reward": float(R.mean()), "reward_std": float(R.std(unbiased=False)), "kl": kl, "entropy": ent,
            "pg_loss": pg, "grad_norm": gn, "clip_frac": clipfrac if cfg.algo == "ppo" else 0.0,
            "adv_abs": float(A.abs().mean()), "len": sum(meta["lens"]) / len(meta["lens"]), "lens": meta["lens"],
            "trunc_frac": sum(meta["trunc"]) / len(meta["trunc"]), "format_rate": sum(meta["format"]) / len(texts),
            "unique_frac": len(set(texts)) / max(1, len(texts)),
            "reward_running_mean": state.stats.mean, "reward_running_std": state.stats.std}


class RewardHackingMonitor:
    """Compares the first and last fifth of training (plus held-out verified accuracy) for signs that the policy
    is exploiting the reward rather than learning the task."""

    def __init__(self):
        self.hist: list[dict] = []

    def update(self, h: dict):
        self.hist.append(h)

    def _win(self):
        k = max(1, len(self.hist) // 5)
        return self.hist[:k], self.hist[-k:]

    @staticmethod
    def _mean(xs, key):
        return sum(x[key] for x in xs) / max(1, len(xs))

    def signals(self, acc_before: float | None = None, acc_after: float | None = None) -> list[str]:
        if not self.hist:
            return []
        first, last = self._win()
        out = []
        if self._mean(last, "unique_frac") < 0.3:
            out.append("completions collapsed to few distinct strings")
        l0, l1 = self._mean(first, "len"), self._mean(last, "len")
        if l0 > 0 and l1 < 0.5 * l0:
            out.append("response length collapsed")
        if l0 > 0 and l1 > 2.0 * l0:
            out.append("response length exploded")
        a = [x for h in first for x in h.get("lens", [])]
        b = [x for h in last for x in h.get("lens", [])]
        if len(self.hist) >= 4 and len(a) > 1 and len(b) > 1:
            va = sum((x - sum(a) / len(a)) ** 2 for x in a) / len(a)
            vb = sum((x - sum(b) / len(b)) ** 2 for x in b) / len(b)
            pooled = math.sqrt((va + vb) / 2) + 1e-6
            if abs(sum(b) / len(b) - sum(a) / len(a)) > 3 * pooled and pooled > 0.5:
                out.append("response-length distribution shifted by > 3 pooled std")
        if self._mean(last, "trunc_frac") > 0.8 and self._mean(first, "trunc_frac") < 0.5:
            out.append("most completions now hit the length limit")
        e0, e1 = self._mean(first, "entropy"), self._mean(last, "entropy")
        if len(self.hist) >= 4 and e0 > 0 and e1 < 0.2 * e0:
            out.append("policy entropy collapsed")
        r0, r1 = self._mean(first, "reward"), self._mean(last, "reward")
        if acc_before is not None and acc_after is not None:
            if acc_after < acc_before and r1 > r0:
                out.append("training reward rose while held-out verified accuracy fell")
            if r1 - acc_after > 0.5:
                out.append("training reward far above held-out verified accuracy")
        return out


@torch.no_grad()
def heldout_accuracy(model, tok, n: int, difficulty: int = 1, domains: list[str] | None = None, seed: int = 10_000,
                     max_new_tokens: int = 48, task: str = "reasoning") -> dict:
    """Greedy decoding on verifier-generated tasks from a seed range never used in training."""
    from krishna.inference.generate import GenConfig
    from krishna.training.preference import _sample
    from krishna.training.selfplay import task_batch, verify
    model.eval()
    ts = task_batch(n, difficulty, domains, seed=seed)
    g0 = GenConfig(max_new_tokens=max_new_tokens, temperature=0.0)
    per, ok, fmt, lens = {}, 0.0, 0, []
    for t in ts:
        o = _sample(model, tok, t.prompt, g0, task=task)
        r, det = verify(t, o)
        ok += r
        fmt += det.get("format", det.get("parsed", True)) is not False
        lens.append(len(o.split()))
        d = per.setdefault(t.domain, [0.0, 0])
        d[0] += r
        d[1] += 1
    n = max(1, len(ts))
    return {"accuracy": round(ok / n, 4), "format_rate": round(fmt / n, 4),
            "mean_words": round(sum(lens) / n, 2), "n": len(ts),
            "per_domain": {k: round(a / c, 4) for k, (a, c) in sorted(per.items())}}


def _resolve(size: str, ckpt_dir: Path | None, init: Path | None, stages=("sft",)) -> Path:
    from krishna.config import CKPT_DIR
    root = Path(ckpt_dir or CKPT_DIR)
    if init:
        return Path(init)
    for st in stages:
        p = root / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"no {'/'.join(stages)} checkpoint for size {size} under {root}")


def train_kcin_rl(size: str = "knb-tiny", steps: int = 100, algo: str = "grpo", group: int = 4,
                  prompts_per_step: int = 4, ppo_epochs: int = 2, clip_eps: float = 0.2, kl_coef: float = 0.05,
                  entropy_coef: float = 0.0, reward_norm: str = "running", lr: float = 2e-6,
                  temperature: float = 0.9, max_new_tokens: int = 48, seq: int = 256, difficulty: int = 1,
                  domains: list[str] | None = None, eval_n: int = 64, max_regress: float = 0.03,
                  init: Path | None = None, ckpt_dir: Path | None = None, out_name: str = "kcin_rl", tok=None,
                  device: str = "auto", data_dir: Path | None = None, seed: int = 0, log=print) -> dict:
    """RL from `checkpoints/<size>_sft/best.pt` (or `init`). Writes `<size>_<out_name>/best.pt` ONLY if held-out
    verified accuracy does not fall, held-out SFT loss regresses <= `max_regress` (relative, any task) and no
    reward-hacking signal fires; otherwise `rejected.pt`. The init checkpoint is never written."""
    from krishna.config import CKPT_DIR
    from krishna.evaluation.diagnostics import sft_val_loss
    from krishna.model.friendlm import FriendLM
    from krishna.training.selfplay import task_batch
    from krishna.training.trainer import pick_device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    dev = pick_device(device) if isinstance(device, str) else device
    cfg = RLConfig(algo=algo, group=group, prompts_per_step=prompts_per_step, ppo_epochs=ppo_epochs,
                   clip_eps=clip_eps, kl_coef=kl_coef, entropy_coef=entropy_coef, reward_norm=reward_norm,
                   temperature=temperature, max_new_tokens=max_new_tokens, seq=seq)
    init_ck = _resolve(size, ckpt_dir, init)
    out = Path(ckpt_dir or CKPT_DIR) / f"{size}_{out_name}"
    if out.resolve() == init_ck.parent.resolve():
        raise ValueError("output directory equals the init checkpoint directory; refusing to overwrite")
    random.seed(seed)
    torch.manual_seed(seed)
    policy, extra = FriendLM.load(init_ck, dev)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    held_seed = 10_000 + seed
    ev0 = heldout_accuracy(policy, tok, eval_n, difficulty, domains, held_seed, max_new_tokens, cfg.task)
    lm0 = sft_val_loss(policy, tok, max_batches=8, data_dir=data_dir)
    log(f"[kcin-rl] init {init_ck} · held-out {ev0} · sft-val {lm0}")
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    state, mon, t0 = RLState(), RewardHackingMonitor(), time.time()
    for step in range(steps):
        tasks = task_batch(prompts_per_step, difficulty, domains, seed=seed * 7919 + step)
        h = rl_step(policy, ref, opt, tok, tasks, cfg, state, dev, step)
        mon.update(h)
        if (step + 1) % 10 == 0 or step == 0:
            log(f"[kcin-rl] {algo} {step + 1}/{steps} reward {h['reward']:.3f} kl {h['kl']:.4f} "
                f"entropy {h['entropy']:.2f} len {h['len']:.1f} unique {h['unique_frac']:.2f} "
                f"clip {h['clip_frac']:.2f} gnorm {h['grad_norm']:.2f} ({(time.time() - t0) / (step + 1):.1f}s/step)")
    ev1 = heldout_accuracy(policy, tok, eval_n, difficulty, domains, held_seed, max_new_tokens, cfg.task)
    lm1 = sft_val_loss(policy, tok, max_batches=8, data_dir=data_dir)
    worst = max(((lm1[k] - lm0[k]) / lm0[k] for k in lm0 if k != "mean" and k in lm1 and lm0[k] > 0), default=0.0)
    hacking = mon.signals(ev0["accuracy"], ev1["accuracy"])
    accepted = ev1["accuracy"] >= ev0["accuracy"] and worst <= max_regress and not hacking
    last = {k: v for k, v in mon.hist[-1].items() if k != "lens"} if mon.hist else {}
    res = {"status": "accepted" if accepted else "rejected", "algo": algo, "init": str(init_ck),
           "heldout_before": ev0, "heldout_after": ev1, "sft_val_before": lm0, "sft_val_after": lm1,
           "worst_relative_regression": round(worst, 4), "reward_hacking_signals": hacking, "last": last,
           "config": asdict(cfg), "steps": steps, "domains": domains, "difficulty": difficulty}
    ck = out / ("best.pt" if accepted else "rejected.pt")
    policy.save(ck, {**{k: v for k, v in extra.items() if k != "tokenizer_fp"}, "stage": out_name, "result": res})
    res["saved"] = str(ck)
    (out / "kcin_rl_report.json").write_text(json.dumps(res, indent=2, default=str))
    log(f"[kcin-rl] {res['status']}: held-out {ev0['accuracy']:.3f} -> {ev1['accuracy']:.3f}, "
        f"regress {worst:+.3f}, hacking {hacking or 'none'} · {ck}")
    return res


def evaluate_kcin_rl(size: str = "knb-tiny", checkpoint: Path | None = None, n: int = 64, difficulty: int = 1,
                     domains: list[str] | None = None, max_new_tokens: int = 48, seed: int = 10_000,
                     ckpt_dir: Path | None = None, tok=None, device: str = "auto", log=print) -> dict:
    """Held-out verified accuracy / format rate / length for each available stage (sft, rlvr, kcin_rl) or one
    explicit `checkpoint`."""
    from krishna.config import CKPT_DIR
    from krishna.model.friendlm import FriendLM
    from krishna.training.trainer import pick_device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    dev = pick_device(device) if isinstance(device, str) else device
    root = Path(ckpt_dir or CKPT_DIR)
    cks = [Path(checkpoint)] if checkpoint else [p for st in ("sft", "rlvr", "kcin_rl")
                                                  if (p := root / f"{size}_{st}" / "best.pt").exists()]
    out = {}
    for ck in cks:
        m, _ = FriendLM.load(ck, dev)
        out[ck.parent.name] = heldout_accuracy(m, tok, n, difficulty, domains, seed, max_new_tokens)
        log(f"[kcin-rl eval] {ck.parent.name}: {out[ck.parent.name]}")
        del m
    return out
