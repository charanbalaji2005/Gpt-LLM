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
    # ---- unified RL extensions (all OFF by default: behaviour above is unchanged)
    process_weight: float = 0.0       # >0: reward = combine(outcome, step-level process score)  (process_reward)
    anchor_weight: float = 0.0        # >0: + assistant-token NLL on real SFT chats (keeps conversation ability)
    anchor_batch: int = 4
    align_weight: float = 0.0         # >0: + multilingual InfoNCE on parallel pairs (training/multilingual)
    align_batch: int = 16
    grad_combine: str = "sum"         # 'sum' | 'pcgrad' | 'cagrad'  (training/grad_conflict)

    def __post_init__(self):
        if self.algo not in ALGOS:
            raise ValueError(f"algo must be one of {ALGOS}, got {self.algo!r}")
        if self.reward_norm not in ("running", "none"):
            raise ValueError("reward_norm must be 'running' or 'none'")
        if self.grad_combine not in ("sum", "pcgrad", "cagrad"):
            raise ValueError("grad_combine must be 'sum', 'pcgrad' or 'cagrad'")


STEP_HINT = " Show each calculation as an equation on its own line."


def task_prompt(t, cfg: "RLConfig") -> str:
    """The prompt the policy sees; with process supervision on, step domains ask for written equations."""
    from krishna.training.process_reward import STEP_DOMAINS
    return t.prompt + (STEP_HINT if cfg.process_weight > 0 and t.domain in STEP_DOMAINS else "")


class ChatSampler:
    """Random (prompt messages, assistant reply) pairs from processed SFT chats, read by random byte seek so the
    multi-hundred-MB files are never loaded. Used as the language ANCHOR objective during RL."""

    def __init__(self, tasks=("friendly", "information"), split: str = "train", data_dir: Path | None = None,
                 seed: int = 0):
        from krishna.config import ROOT
        d = Path(data_dir or ROOT / "datasets" / "processed") / split
        self.files = [d / f"chat_{t}.jsonl" for t in tasks if (d / f"chat_{t}.jsonl").exists()]
        self.rng = random.Random(seed)

    def __bool__(self):
        return bool(self.files)

    def sample(self, n: int) -> list[tuple[list[dict], str]]:
        import os
        out, tries = [], 0
        while self.files and len(out) < n and tries < n * 20:
            tries += 1
            f = self.rng.choice(self.files)
            with open(f, "rb") as fh:
                off = self.rng.randrange(max(1, os.path.getsize(f)))
                fh.seek(off)
                if off:
                    fh.readline()                    # skip the partial line
                line = fh.readline()
            try:
                msgs = json.loads(line).get("messages") or []
            except ValueError:
                continue
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant" and msgs[-1].get("content"):
                out.append((msgs[:-1], msgs[-1]["content"]))
        return out


def response_nll(model, tok, items, seq: int, device, task: str = "friendly") -> torch.Tensor:
    """Mean assistant-token NLL of `items` (prompt messages, reply)."""
    lp, m = token_logps(model, tok, items, seq, device, task)
    return -(lp * m).sum() / m.sum().clamp(min=1)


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
    from krishna.training import process_reward as PR
    from krishna.training.selfplay import verify
    items, R, texts, fmt, lens, trunc, outcome, proc = [], [], [], [], [], [], [], []
    for pi, t in enumerate(tasks):
        row = []
        prompt = task_prompt(t, cfg)
        for g in range(cfg.group):
            gc = GenConfig(max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                           seed=step * 7919 + pi * 131 + g)
            o = _sample(policy, tok, prompt, gc, task=cfg.task)
            r, det = verify(t, o)
            outcome.append(r)
            if cfg.process_weight > 0:
                ps = PR.score(t, o)
                if ps.score is not None:
                    proc.append(ps.score)
                r = PR.combine(r, ps, cfg.process_weight)
            row.append(r)
            items.append(([{"role": "user", "content": prompt}], o or "."))
            texts.append(o)
            fmt.append(float(det.get("format", det.get("parsed", True)) is not False))
            n = len(tok.encode(o)) if o else 0
            lens.append(n)
            trunc.append(float(n >= cfg.max_new_tokens - 1))
        R.append(row)
    return items, torch.tensor(R, dtype=torch.float), {"texts": texts, "format": fmt, "lens": lens, "trunc": trunc,
                                                       "outcome": outcome, "process": proc}


def _apply(policy, opt, losses: dict, cfg: RLConfig, monitor=None, rng=None) -> tuple[float, dict]:
    """Backward + step. One objective (or grad_combine='sum'): plain backward. Several objectives with
    pcgrad/cagrad: per-objective gradients on the trainable parameters are combined (gradient-conflict
    mitigation); pairwise cosines are returned either way when there are >= 2 objectives."""
    from krishna.training import grad_conflict as GC
    params = [p for p in policy.parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    cos = {}
    if len(losses) == 1 or (cfg.grad_combine == "sum" and monitor is None):
        sum(losses.values()).backward()
    else:
        names = list(losses)
        grads = {k: GC.flat_grads(losses[k], params, retain_graph=i < len(names) - 1) for i, k in enumerate(names)}
        cos = monitor.record(grads) if monitor is not None else GC.cosine_matrix(grads)
        GC.assign(params, GC.combine(grads, cfg.grad_combine, rng))
    gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
    opt.step()
    return gn, cos


def rl_step(policy, ref, opt, tok, tasks, cfg: RLConfig, state: RLState, device, step: int = 0,
            aux=None, monitor=None, rng=None) -> dict:
    """One RL update on fresh rollouts. Returns monitoring stats (reward, kl, entropy, lengths, grad norm, ...).
    `aux()` -> {name: weighted loss} adds extra objectives (language anchor, multilingual alignment) that are
    combined with the RL loss according to cfg.grad_combine."""
    items, R, meta = rollout(policy, tok, tasks, cfg, step)
    A = compute_advantages(R, cfg, state).to(device)
    policy.eval()                                    # dropout off: old/new log-probs comparable; grads still flow
    with torch.no_grad():
        ref_lp, _ = token_logps(ref, tok, items, cfg.seq, device, cfg.task)
        old_lp, _ = token_logps(policy, tok, items, cfg.seq, device, cfg.task)
    epochs = cfg.ppo_epochs if cfg.algo == "ppo" else 1
    gn = kl = ent = pg = clipfrac = 0.0
    cos, aux_vals = {}, {}
    for _ in range(epochs):
        lp, m, e = token_logps(policy, tok, items, cfg.seq, device, cfg.task, with_entropy=True)
        pl = policy_loss(lp, old_lp, m, A, cfg)
        k = kl_k3(lp, ref_lp, m)
        losses = {"rl": pl + cfg.kl_coef * k - cfg.entropy_coef * e.mean()}
        if aux is not None:
            losses.update(aux())
        aux_vals = {f"loss_{n}": float(v) for n, v in losses.items() if n != "rl"}
        gn, cos = _apply(policy, opt, losses, cfg, monitor, rng)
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
            "reward_running_mean": state.stats.mean, "reward_running_std": state.stats.std,
            "outcome": sum(meta["outcome"]) / max(1, len(meta["outcome"])),
            "outcomes": meta["outcome"],
            "process": (sum(meta["process"]) / len(meta["process"])) if meta["process"] else None,
            "grad_cos": cos, **aux_vals}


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
                     max_new_tokens: int = 48, task: str = "reasoning", process: bool = False) -> dict:
    """Greedy decoding on verifier-generated tasks from a seed range never used in training. `process=True` uses
    the step-format prompt (as in training with process supervision) and also reports step correctness."""
    from krishna.inference.generate import GenConfig
    from krishna.training import process_reward as PR
    from krishna.training.preference import _sample
    from krishna.training.selfplay import task_batch, verify
    model.eval()
    ts = task_batch(n, difficulty, domains, seed=seed)
    g0 = GenConfig(max_new_tokens=max_new_tokens, temperature=0.0)
    per, ok, fmt, lens, steps = {}, 0.0, 0, [], []
    for t in ts:
        prompt = t.prompt + (STEP_HINT if process and t.domain in PR.STEP_DOMAINS else "")
        o = _sample(model, tok, prompt, g0, task=task)
        r, det = verify(t, o)
        if process:
            ps = PR.score(t, o)
            if ps.score is not None:
                steps.append(ps.score)
        ok += r
        fmt += det.get("format", det.get("parsed", True)) is not False
        lens.append(len(o.split()))
        d = per.setdefault(t.domain, [0.0, 0])
        d[0] += r
        d[1] += 1
    n = max(1, len(ts))
    out = {"accuracy": round(ok / n, 4), "format_rate": round(fmt / n, 4),
           "mean_words": round(sum(lens) / n, 2), "n": len(ts),
           "per_domain": {k: round(a / c, 4) for k, (a, c) in sorted(per.items())}}
    if process:
        out["step_correctness"] = round(sum(steps) / len(steps), 4) if steps else None
        out["step_scored"] = len(steps)
    return out


def heldout_levels(model, tok, n: int, levels, domains, seed: int, max_new_tokens: int, task: str,
                   process: bool) -> dict:
    """Held-out accuracy at several difficulty levels (curriculum runs); 'accuracy' = mean over levels."""
    per = {lv: heldout_accuracy(model, tok, max(1, n // len(levels)), lv, domains, seed + lv, max_new_tokens, task,
                                process) for lv in levels}
    sc = [v["step_correctness"] for v in per.values() if v.get("step_correctness") is not None]
    return {"accuracy": round(sum(v["accuracy"] for v in per.values()) / len(per), 4),
            "step_correctness": round(sum(sc) / len(sc), 4) if sc else None,
            "per_level": per}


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
                  device: str = "auto", data_dir: Path | None = None, seed: int = 0, log=print,
                  curriculum: bool = False, max_level: int = 5, process_weight: float = 0.0,
                  anchor_weight: float = 0.0, anchor_batch: int = 4, align_weight: float = 0.0,
                  align_batch: int = 16, grad_combine: str = "sum", warmup_steps: int = 0) -> dict:
    """RL from `checkpoints/<size>_sft/best.pt` (or `init`). Writes `<size>_<out_name>/best.pt` ONLY if held-out
    verified accuracy does not fall, held-out SFT loss regresses <= `max_regress` (relative, any task) and no
    reward-hacking signal fires; otherwise `rejected.pt`. The init checkpoint is never written.

    Unified-RL options (all off by default):
      curriculum     adaptive difficulty + learning-progress domain sampling (training/curriculum), starting at
                     `difficulty`; held-out accuracy is then measured at levels 1..3 (mean)
      process_weight step-level verified rewards (training/process_reward)
      warmup_steps   supervised steps on programmatic step-by-step solutions before RL (step format)
      anchor_weight  language anchor: NLL on real SFT chats, so RL does not erode conversation
      align_weight   multilingual InfoNCE on datasets/multilingual/parallel.jsonl
      grad_combine   'pcgrad' / 'cagrad' resolve conflicting gradients between these objectives ('sum' = off)"""
    from krishna.config import CKPT_DIR
    from krishna.evaluation.diagnostics import sft_val_loss
    from krishna.model.friendlm import FriendLM
    from krishna.training import grad_conflict as GC
    from krishna.training import multilingual as ML
    from krishna.training import process_reward as PR
    from krishna.training.curriculum import CurriculumScheduler
    from krishna.training.selfplay import DOMAINS, make_task, task_batch
    from krishna.training.trainer import pick_device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    dev = pick_device(device) if isinstance(device, str) else device
    cfg = RLConfig(algo=algo, group=group, prompts_per_step=prompts_per_step, ppo_epochs=ppo_epochs,
                   clip_eps=clip_eps, kl_coef=kl_coef, entropy_coef=entropy_coef, reward_norm=reward_norm,
                   temperature=temperature, max_new_tokens=max_new_tokens, seq=seq, process_weight=process_weight,
                   anchor_weight=anchor_weight, anchor_batch=anchor_batch, align_weight=align_weight,
                   align_batch=align_batch, grad_combine=grad_combine)
    process = process_weight > 0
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
    doms = list(domains or DOMAINS)

    def held(model):
        if curriculum:
            return heldout_levels(model, tok, eval_n, (1, 2, 3), domains, held_seed, max_new_tokens, cfg.task, process)
        return heldout_accuracy(model, tok, eval_n, difficulty, domains, held_seed, max_new_tokens, cfg.task, process)

    ev0 = held(policy)
    lm0 = sft_val_loss(policy, tok, max_batches=8, data_dir=data_dir)
    chats = ChatSampler(data_dir=data_dir, seed=seed) if anchor_weight > 0 else None
    if anchor_weight > 0 and not chats:
        log("[kcin-rl] anchor_weight > 0 but no processed chat files: anchor off")
    pairs = ML.load_pairs() if align_weight > 0 else []
    if align_weight > 0 and not pairs:
        log("[kcin-rl] align_weight > 0 but no parallel pairs (friendlm train multilingual-pairs): alignment off")
    held_pairs, train_pairs = pairs[-512:], pairs[:-512] or pairs
    al0 = ML.retrieval_acc(policy, tok, held_pairs) if held_pairs else None
    log(f"[kcin-rl] init {init_ck} · held-out {ev0} · sft-val {lm0}")
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    state, mon, t0 = RLState(), RewardHackingMonitor(), time.time()
    cmon, grng, arng = GC.ConflictMonitor(), random.Random(seed), random.Random(seed + 2)
    cur = CurriculumScheduler(doms, start_level=difficulty, max_level=max_level, seed=seed) if curriculum else None

    def aux():
        out = {}
        if chats:
            out["anchor"] = anchor_weight * response_nll(policy, tok, chats.sample(anchor_batch), seq, dev, "friendly")
        if pairs and align_weight > 0:
            out["align"] = align_weight * ML.alignment_loss(policy, tok,
                                                            arng.sample(train_pairs, min(align_batch, len(train_pairs))))
        return out

    # supervised warm-up: programmatic step-by-step solutions teach the format that process supervision scores
    step_doms = [d for d in doms if d in PR.STEP_DOMAINS]
    wrng = random.Random(seed + 1)
    for w in range(warmup_steps if step_doms else 0):
        policy.train()
        items = []
        for _ in range(8):
            t = make_task(wrng.choice(step_doms), wrng.randint(1, 3), wrng)
            ref_text = PR.reference_steps(t)
            if ref_text:
                items.append(([{"role": "user", "content": t.prompt + STEP_HINT}], ref_text))
        losses = {"warmup": response_nll(policy, tok, items, seq, dev, cfg.task), **aux()}
        _apply(policy, opt, losses, cfg, None, grng)
        if (w + 1) % 25 == 0:
            log(f"[kcin-rl] warm-up {w + 1}/{warmup_steps} nll {float(losses['warmup']):.3f}")

    for step in range(steps):
        if cur is not None:
            rng = random.Random(seed * 7919 + step)
            picks = cur.sample(prompts_per_step)
            tasks = [make_task(d, lv, rng) for d, lv in picks]
        else:
            tasks = task_batch(prompts_per_step, difficulty, domains, seed=seed * 7919 + step)
        use_aux = chats or (pairs and align_weight > 0)
        h = rl_step(policy, ref, opt, tok, tasks, cfg, state, dev, step, aux=aux if use_aux else None,
                    monitor=cmon if use_aux else None, rng=grng)
        if cur is not None:
            outs = h["outcomes"]
            for i, t in enumerate(tasks):
                for r in outs[i * cfg.group:(i + 1) * cfg.group]:
                    cur.update(t.domain, t.difficulty, r)
            h["levels"] = dict(cur.level)
        mon.update(h)
        if (step + 1) % 10 == 0 or step == 0:
            extra_log = ""
            if cur is not None:
                extra_log += f" levels {h['levels']}"
            if h.get("process") is not None:
                extra_log += f" steps {h['process']:.2f}"
            if h.get("grad_cos"):
                extra_log += f" cos {({k: round(v, 2) for k, v in h['grad_cos'].items()})}"
            log(f"[kcin-rl] {algo} {step + 1}/{steps} reward {h['reward']:.3f} kl {h['kl']:.4f} "
                f"entropy {h['entropy']:.2f} len {h['len']:.1f} unique {h['unique_frac']:.2f} "
                f"clip {h['clip_frac']:.2f} gnorm {h['grad_norm']:.2f}{extra_log} "
                f"({(time.time() - t0) / (step + 1):.1f}s/step)")
    ev1 = held(policy)
    lm1 = sft_val_loss(policy, tok, max_batches=8, data_dir=data_dir)
    al1 = ML.retrieval_acc(policy, tok, held_pairs) if held_pairs else None
    worst = max(((lm1[k] - lm0[k]) / lm0[k] for k in lm0 if k != "mean" and k in lm1 and lm0[k] > 0), default=0.0)
    hacking = mon.signals(ev0["accuracy"], ev1["accuracy"])
    s0, s1 = ev0.get("step_correctness"), ev1.get("step_correctness")
    if s0 is not None and s1 is not None and ev1["accuracy"] > ev0["accuracy"] and s1 < s0 - 0.1:
        hacking.append("final-answer accuracy rose while step correctness fell")
    accepted = ev1["accuracy"] >= ev0["accuracy"] and worst <= max_regress and not hacking
    last = {k: v for k, v in mon.hist[-1].items() if k not in ("lens", "outcomes")} if mon.hist else {}
    res = {"status": "accepted" if accepted else "rejected", "algo": algo, "init": str(init_ck),
           "heldout_before": ev0, "heldout_after": ev1, "sft_val_before": lm0, "sft_val_after": lm1,
           "worst_relative_regression": round(worst, 4), "reward_hacking_signals": hacking, "last": last,
           "config": asdict(cfg), "steps": steps, "domains": domains, "difficulty": difficulty,
           "curriculum": cur.state() if cur is not None else None, "warmup_steps": warmup_steps,
           "gradient_conflict": cmon.summary(), "align_retrieval_before": al0, "align_retrieval_after": al1}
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
