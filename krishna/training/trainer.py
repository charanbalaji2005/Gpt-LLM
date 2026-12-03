"""Training engine shared by all stages.

Features: automatic device/dtype selection, mixed precision (bf16 if the GPU
supports it, else fp16 + GradScaler), gradient accumulation, gradient
clipping, warmup + cosine LR, gradient checkpointing, OOM recovery that
re-runs the SAME batch with smaller micro-batches (no silently skipped data),
checkpoint + exact resume, live Rich display, SQLite metric logging.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from krishna import tracking
from krishna.config import CKPT_DIR, ModelConfig, TrainConfig
from krishna.model.friendlm import FriendLM
from krishna.training.data import TASK_INDEX, SYSTEM_PROMPT, collate


# ---------------------------------------------------------------- device helpers
def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(device: torch.device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None  # CPU: plain fp32 (bf16 autocast on CPU is slow on many laptops)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_at(step: int, tc: TrainConfig) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    p = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * p))


def make_optimizer(model, tc: TrainConfig, device):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 and "emb" not in n else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": tc.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=tc.lr, betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda")


def sampler_seed(seed: int, start_step: int) -> int:
    return seed if start_step == 0 else (seed * 1_000_003 + start_step) % (2**63 - 1)


class InfiniteWeightedSampler(Sampler):
    """Endless weighted sampling with replacement, drawn in chunks of 4096 indices
    (torch's WeightedRandomSampler would pre-allocate all num_samples at once)."""

    def __init__(self, weights, chunk: int = 4096, seed: int = 0):
        self.w = torch.as_tensor(weights, dtype=torch.double)
        self.chunk = chunk
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.w, self.chunk, True, generator=self.g).tolist()

    def __len__(self):
        return 2**31 - 1


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, model, opt, scaler, step, tc: TrainConfig, stage: str, best: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    from krishna.tokenizer.bpe import tokenizer_fingerprint
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler else None, "step": step, "train_config": asdict(tc),
                "stage": stage, "best_val": best, "rng": {"py": random.getstate(), "np": np.random.get_state(),
                                                         "torch": torch.get_rng_state()},
                "extra": {"stage": stage, "step": step, "tokenizer_fp": tokenizer_fingerprint()}}, tmp)
    tmp.replace(path)  # atomic write: a crash mid-save never corrupts the last good checkpoint


def load_or_init(model_cfg: ModelConfig, init_from: Path | None, device) -> FriendLM:
    if init_from and Path(init_from).exists():
        model, extra = FriendLM.load(init_from, device)
        from krishna.tokenizer.bpe import tokenizer_fingerprint
        fp, cur = extra.get("tokenizer_fp"), tokenizer_fingerprint()
        if fp and cur and fp != cur:
            raise ValueError(f"{init_from} was trained with a different tokenizer (fingerprint {fp}, current "
                             f"{cur}); same vocab size does not mean same token ids. Retrain the previous stage.")
        if model.cfg.vocab_size != model_cfg.vocab_size:
            # would crash on the GPU with "srcIndex < srcSelectDimSize" (token id past the embedding table)
            raise ValueError(f"{init_from} has a {model.cfg.vocab_size}-token vocabulary but the current tokenizer "
                             f"has {model_cfg.vocab_size}. It was trained with an older tokenizer: run the "
                             f"previous stage again (e.g. `friendlm train pretrain`) until it saves best.pt.")
        return model
    if init_from:
        raise FileNotFoundError(f"{init_from} not found - run the previous training stage first.")
    return FriendLM(model_cfg).to(device)


# ---------------------------------------------------------------- main loop
class Trainer:
    def __init__(self, model: FriendLM, tc: TrainConfig, stage: str, device, out_dir: Path | None = None):
        self.model, self.tc, self.stage, self.device = model, tc, stage, device
        self.out_dir = out_dir or CKPT_DIR / f"{model.cfg.name}_{stage}"
        self.dtype = amp_dtype(device)
        self.scaler = torch.amp.GradScaler("cuda") if self.dtype == torch.float16 else None
        opt_name, layer_decay = tc.extra.get("optimizer", "adamw"), tc.extra.get("layer_decay", 1.0)
        if opt_name == "adamw" and layer_decay == 1.0:
            self.opt = make_optimizer(model, tc, device)          # unchanged default path
        else:
            from krishna.training.optim import build_optimizer
            self.opt = build_optimizer(model, opt_name, tc.lr, tc.weight_decay, device, layer_decay)
        self.ema = None
        if tc.extra.get("ema"):
            from krishna.training.optim import EMA
            self.ema = EMA(model, float(tc.extra["ema"]))
        self.micro_bs = tc.batch_size
        self.step, self.best_val = 0, float("inf")
        model.backbone.grad_checkpointing = tc.grad_checkpointing

    def resume(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        if self.scaler and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self.step, self.best_val = ck["step"], ck.get("best_val", float("inf"))
        r = ck.get("rng")
        if r:
            random.setstate(r["py"]); np.random.set_state(r["np"]); torch.set_rng_state(r["torch"])

    def _autocast(self):
        if self.dtype is None:
            return torch.autocast("cpu", enabled=False)
        return torch.autocast("cuda", dtype=self.dtype)

    def _forward_loss(self, b, train: bool = False) -> torch.Tensor:
        d = self.device
        nb = self.device.type == "cuda"
        with self._autocast():
            out = self.model(b["input_ids"].to(d, non_blocking=nb), targets=b["targets"].to(d, non_blocking=nb),
                             loss_mask=b["loss_mask"].to(d, non_blocking=nb),
                             task_ids=b["task_ids"].to(d) if b["task_ids"] is not None else None)
        if "ponder" in out:
            self.last_ponder = float(out["ponder"])
        extra = {}
        if "mtp_loss" in out:
            extra["mtp_loss"] = float(out["mtp_loss"])
        if "moe" in out:
            extra.update(moe_balance=out["moe"]["balance"], moe_zloss=out["moe"]["z_loss"],
                         moe_entropy_min=min(out["moe"]["entropy"]), moe_dropped=max(out["moe"]["dropped_frac"]),
                         moe_collapsed=float(out["moe"]["collapsed"]))
        self.last_extra = extra
        if train and out.get("aux_loss") is not None:      # thinking has a cost; validation stays pure LM loss
            return out["loss"] + out["aux_loss"]
        return out["loss"]

    def _accumulate(self, batches) -> float:
        """Forward/backward over all accumulation batches. On CUDA OOM: zero grads,
        halve the micro-batch and replay the SAME batches (no data is skipped)."""
        while True:
            try:
                self.opt.zero_grad(set_to_none=True)
                total = 0.0
                for batch in batches:
                    n = batch["input_ids"].shape[0]
                    for s in range(0, n, self.micro_bs):
                        mb = {k: (v[s:s + self.micro_bs] if v is not None else None) for k, v in batch.items()}
                        loss = self._forward_loss(mb, train=True) * (mb["input_ids"].shape[0] / n) / len(batches)
                        (self.scaler.scale(loss) if self.scaler else loss).backward()
                        total += loss.item()
                return total
            except torch.OutOfMemoryError:
                if self.micro_bs == 1:
                    raise
                self.opt.zero_grad(set_to_none=True)
                self.micro_bs = max(1, self.micro_bs // 2)
                torch.cuda.empty_cache()
                print(f"[OOM] replaying the same batches with micro-batch {self.micro_bs}")

    @torch.no_grad()
    def evaluate(self, val_loader) -> float:
        self.model.eval()
        losses = []
        for i, b in enumerate(val_loader):
            if i >= self.tc.eval_batches:
                break
            losses.append(self._forward_loss(b).item())
        self.model.train()
        return float(np.mean(losses)) if losses else float("nan")

    def fit(self, train_ds, val_ds=None, sample_weights=None, log=print):
        from rich.live import Live
        from rich.table import Table

        tc = self.tc
        # Seeded by (seed, start step): a fresh run is reproducible, and a resumed run continues with a new
        # deterministic stream instead of replaying the draws the first run already trained on.
        sampler = InfiniteWeightedSampler(sample_weights, seed=sampler_seed(tc.seed, self.step)) \
            if sample_weights else None
        dl = DataLoader(train_ds, batch_size=tc.batch_size, sampler=sampler, shuffle=False,
                        collate_fn=collate, num_workers=0, pin_memory=self.device.type == "cuda")
        vl = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, collate_fn=collate) if val_ds else None
        run = tracking.start_run(self.stage, self.model.cfg.name, {"model": self.model.cfg.to_dict(), "train": asdict(tc)})
        self.model.train()
        it = iter(dl)
        t0, tokens_seen, hist = time.time(), 0, []
        nonpad_seen, task_tokens, group_tokens, grad_norm = 0, {}, {}, float("nan")
        from krishna.config import TASKS
        from krishna.training.data import SFT_GROUPS
        pad_id = getattr(train_ds, "tok", None).pad_id if hasattr(train_ds, "tok") else None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        status = "finished"

        def table():
            t = Table(title=f"FriendLM · {self.stage} · {self.model.cfg.name} · {self.device}", expand=False)
            for c in ("step", "loss", "val", "ppl", "lr", "tok/s", "VRAM GB", "trend"):
                t.add_column(c)
            el = max(1e-6, time.time() - t0)
            vram = torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0
            spark = "".join("▁▂▃▄▅▆▇█"[min(7, int(8 * (v - min(hist)) / (max(hist) - min(hist) + 1e-9)))]
                            for v in hist[-30:]) if hist else ""
            val = self.best_val if self.best_val < float("inf") else float("nan")
            t.add_row(f"{self.step}/{tc.max_steps}", f"{hist[-1]:.4f}" if hist else "-", f"{val:.4f}",
                      f"{math.exp(min(20, val)):.1f}" if val == val else "-", f"{lr_at(self.step, tc):.2e}",
                      f"{tokens_seen / el:,.0f}", f"{vram:.2f}", spark)
            return t

        try:
            with Live(table(), refresh_per_second=2, transient=False) as live:
                while self.step < tc.max_steps:
                    for g in self.opt.param_groups:
                        g["lr"] = lr_at(self.step, tc) * g.get("lr_scale", 1.0)
                    batches = []
                    while len(batches) < tc.grad_accum:          # finite datasets: start a new epoch
                        try:
                            batches.append(next(it))
                        except StopIteration:
                            it = iter(dl)
                    step_loss = self._accumulate(batches)
                    for b in batches:                     # actual consumption, not steps x batch x seq
                        tokens_seen += int(b["loss_mask"].sum())
                        nonpad_seen += int((b["input_ids"] != pad_id).sum()) if pad_id is not None \
                            else b["input_ids"].numel()
                        if b["task_ids"] is not None:
                            per = b["loss_mask"].sum(1)
                            for tid, n in zip(b["task_ids"].tolist(), per.tolist()):
                                task_tokens[TASKS[tid]] = task_tokens.get(TASKS[tid], 0) + int(n)
                        if b.get("group_ids") is not None:     # consumed assistant-target tokens per group
                            per = b["loss_mask"].sum(1)
                            for gid, n in zip(b["group_ids"].tolist(), per.tolist()):
                                group_tokens[SFT_GROUPS[gid]] = group_tokens.get(SFT_GROUPS[gid], 0) + int(n)
                    if self.scaler:
                        self.scaler.unscale_(self.opt)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip))
                    if self.scaler:
                        self.scaler.step(self.opt); self.scaler.update()
                    else:
                        self.opt.step()
                    self.opt.zero_grad(set_to_none=True)
                    if self.ema is not None:
                        self.ema.update(self.model)
                    self.step += 1
                    hist.append(step_loss)
                    if self.step % 10 == 0:
                        vram = torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0.0
                        if getattr(self, "last_ponder", None) is not None:
                            tracking.log_metrics(run, self.step, ponder=self.last_ponder)
                        if getattr(self, "last_extra", None):
                            tracking.log_metrics(run, self.step, **self.last_extra)
                        tracking.log_metrics(run, self.step, train_loss=step_loss, lr=lr_at(self.step, tc),
                                             tok_per_s=tokens_seen / (time.time() - t0), grad_norm=grad_norm,
                                             sup_tokens=tokens_seen, nonpad_tokens=nonpad_seen, peak_vram_gb=vram)
                    if vl and (self.step % tc.eval_every == 0 or self.step == tc.max_steps):
                        v = self.evaluate(vl)
                        tracking.log_metrics(run, self.step, val_loss=v, val_ppl=math.exp(min(20, v)))
                        if v < self.best_val:
                            self.best_val = v
                            self.model.save(self.out_dir / "best.pt", {"stage": self.stage, "step": self.step, "val": v})
                        if self.ema is not None:                     # EMA weights evaluated and kept separately
                            live_model, self.model = self.model, self.ema.shadow
                            ve = self.evaluate(vl)
                            self.model = live_model
                            self.model.train()
                            tracking.log_metrics(run, self.step, val_loss_ema=ve)
                            if ve < getattr(self, "best_val_ema", float("inf")):
                                self.best_val_ema = ve
                                self.ema.shadow.save(self.out_dir / "ema_best.pt",
                                                     {"stage": self.stage, "step": self.step, "val": ve, "ema": True})
                    if self.step % tc.save_every == 0 or self.step == tc.max_steps:
                        save_checkpoint(self.out_dir / "last.pt", self.model, self.opt, self.scaler, self.step,
                                        tc, self.stage, self.best_val)
                    live.update(table())
        except KeyboardInterrupt:
            status = "interrupted"
            save_checkpoint(self.out_dir / "last.pt", self.model, self.opt, self.scaler, self.step, tc,
                            self.stage, self.best_val)
            log("[yellow]Interrupted: checkpoint saved. Resume with --resume.[/yellow]")
        except Exception:
            status = "failed"
            raise
        finally:
            summary = {"sup_tokens": tokens_seen, "nonpad_tokens": nonpad_seen, "steps": self.step,
                       "seconds": round(time.time() - t0, 1), "best_val": self.best_val,
                       "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                       if self.device.type == "cuda" else 0.0, "task_sup_tokens": task_tokens,
                       "group_sup_tokens": group_tokens,
                       "group_token_share": {g: round(n / max(1, sum(group_tokens.values())), 4)
                                             for g, n in group_tokens.items()}}
            if getattr(train_ds, "replaced", None) is not None:
                summary["replaced_empty_samples"] = train_ds.replaced
            tracking.log_metrics(run, self.step, **{k: v for k, v in summary.items()
                                                    if isinstance(v, (int, float))})
            for t, n in task_tokens.items():
                tracking.log_metrics(run, self.step, **{f"sup_tokens_{t}": n})
            for g, n in group_tokens.items():
                tracking.log_metrics(run, self.step, **{f"sup_tokens_group_{g}": n})
            log(f"run summary: {summary}")
            self.summary = summary
            tracking.finish_run(run, status)
        if not (self.out_dir / "best.pt").exists():
            self.model.save(self.out_dir / "best.pt", {"stage": self.stage, "step": self.step})
        return run


# ---------------------------------------------------------------- memory stage (Transformer + LSTM, TBPTT)
def _conv_turns(tok, conv: dict, seq_len: int):
    """Yield (ids, mask) per user->assistant exchange; each turn is fitted so its reply survives."""
    from krishna.training.data import fit_chat
    msgs = conv["messages"]
    task = conv.get("task", "friendly")
    last_user = max((k for k, m in enumerate(msgs) if m["role"] == "user"), default=-1)
    for i in range(0, len(msgs) - 1):
        if msgs[i]["role"] != "user" or msgs[i + 1]["role"] != "assistant":
            continue
        ctx = conv.get("context") if i == last_user else None
        yield fit_chat(tok, [msgs[i], msgs[i + 1]], task, ctx, seq_len)


@torch.no_grad()
def memory_validation(model, tok, convs: list[dict], seq_len: int, device) -> dict:
    """Held-out multi-turn loss on turns >= 2 WITH the carried LSTM state vs with a reset state.
    memory_gain > 0 means the memory helps; the stage only saves best.pt if it does not hurt."""
    model.eval()
    dtype = amp_dtype(device)
    tot_with = tot_reset = 0.0
    n_tok = 0
    for conv in convs:
        state = model.memory.init_state(1, device)
        tid = torch.tensor([TASK_INDEX.get(conv.get("task", "friendly"), 0)], device=device)
        for k, (ids, mask) in enumerate(_conv_turns(tok, conv, seq_len)):
            m_sum = sum(mask[1:])
            x = torch.tensor(ids[:-1], device=device)[None]
            y = torch.tensor(ids[1:], device=device)[None]
            m = torch.tensor(mask[1:], device=device)[None]
            with (torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False)):
                out = model(x, targets=y, loss_mask=m, task_ids=tid, mem_state=state, return_hidden=True)
                if k >= 1 and m_sum:
                    zero = model.memory.init_state(1, device)
                    ref = model(x, targets=y, loss_mask=m, task_ids=tid, mem_state=zero)["loss"].item()
                    tot_with += out["loss"].item() * m_sum
                    tot_reset += ref * m_sum
                    n_tok += m_sum
            state = model.memory.update(out["hidden"].float(), torch.ones_like(x, dtype=torch.bool), state)
    model.train()
    if not n_tok:
        return {"tokens": 0}
    w, r = tot_with / n_tok, tot_reset / n_tok
    return {"tokens": n_tok, "loss_with_memory": round(w, 4), "loss_reset_memory": round(r, 4),
            "memory_gain": round(r - w, 4)}


def train_memory(model: FriendLM, tok, conversations, tc: TrainConfig, device, out_dir: Path, log=print,
                 replay=None, val_conversations=None) -> int:
    """Joint training on multi-turn chats. For each conversation:
    turn k is encoded with the memory state from turns < k; loss on the reply;
    then the LSTM is updated from that turn's hidden states. Gradients flow
    through up to `tbptt` turns (truncated back-propagation through time).

    Audit 2026-12-02:
      * backbone FROZEN by default (backbone_lr_mult=0): the LSTM learns to help the fixed language
        model instead of the language model drifting toward the few multi-turn chats;
      * every turn is fitted with fit_chat (long user turns used to cut the reply off -> loss exactly 0.0);
        turns without supervised tokens are skipped and counted, never back-propagated;
      * the logged loss is the mean over the last 10 conversations (it used to be ONE conversation's);
      * a held-out memory_validation decides whether best.pt is written."""
    assert model.memory is not None, "model was built with use_lstm_memory=False"
    tbptt = tc.extra.get("tbptt", 4)
    mult = tc.extra.get("backbone_lr_mult", 0.0)
    replay_ratio = tc.extra.get("replay_ratio", 0.0 if mult == 0 else 0.5) if replay else 0.0
    replay = list(replay or [])
    for n, p in model.named_parameters():
        if not n.startswith("memory."):
            p.requires_grad_(mult > 0)
    mem_p = [p for n, p in model.named_parameters() if n.startswith("memory.")]
    groups = [{"params": mem_p, "mult": 1.0, "weight_decay": 0.0}]
    if mult > 0:
        groups.append({"params": [p for n, p in model.named_parameters() if not n.startswith("memory.")],
                       "mult": mult, "weight_decay": tc.weight_decay})
    all_p = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=tc.lr, betas=(0.9, 0.95), eps=1e-8)
    trainable = sum(p.numel() for p in all_p)
    bb = "FROZEN" if mult == 0 else "lr x" + str(mult)
    log(f"memory stage: backbone {bb}, trainable params {trainable:,}, "
        f"replay ratio {replay_ratio:.2f} over {len(replay)} records")
    dtype = amp_dtype(device)
    convs = list(conversations)
    if not convs:
        raise ValueError("No multi-turn conversations found for memory training")
    val = list(val_conversations or [])[:200]
    before = memory_validation(model, tok, val, tc.seq_len, device) if val else {}
    if before:
        log(f"memory validation before: {before}")
    run = tracking.start_run("memory", model.cfg.name, {"train": asdict(tc), "trainable_params": trainable})
    model.train()
    step, t0 = 0, time.time()
    window: list[float] = []
    skipped_turns = used_turns = sup_tokens = 0
    empty_in_a_row = 0
    status = "finished"
    try:
        while step < tc.max_steps:
            if empty_in_a_row >= 1000:
                raise ValueError("1000 conversations in a row had no supervised tokens after fitting to "
                                 f"seq_len={tc.seq_len}: raise --seq or check the data/system prompt length")
            conv = random.choice(replay) if replay and random.random() < replay_ratio else random.choice(convs)
            state = model.memory.init_state(1, device)
            opt.zero_grad(set_to_none=True)
            acc, n_turns, pending = 0.0, 0, False
            tid = torch.tensor([TASK_INDEX.get(conv.get("task", "friendly"), 0)], device=device)
            for ids, mask in _conv_turns(tok, conv, tc.seq_len):
                x = torch.tensor(ids[:-1], device=device)[None]
                y = torch.tensor(ids[1:], device=device)[None]
                m = torch.tensor(mask[1:], device=device)[None]
                m_sum = int(m.sum())
                with (torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False)):
                    out = model(x, targets=y, loss_mask=m, task_ids=tid, mem_state=state, return_hidden=True)
                if m_sum:
                    (out["loss"] / tbptt).backward(retain_graph=True)
                    acc += out["loss"].item()
                    n_turns += 1
                    used_turns += 1
                    sup_tokens += m_sum
                    pending = True
                else:
                    skipped_turns += 1
                state = model.memory.update(out["hidden"].float(), torch.ones_like(x, dtype=torch.bool), state)
                if pending and n_turns % tbptt == 0:            # truncate the graph
                    torch.nn.utils.clip_grad_norm_(all_p, tc.grad_clip)
                    for g in opt.param_groups:
                        g["lr"] = lr_at(step, tc) * g.get("mult", 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = False
                    state = (state[0].detach(), state[1].detach())
            if pending:
                torch.nn.utils.clip_grad_norm_(all_p, tc.grad_clip)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, tc) * g.get("mult", 1.0)
                opt.step()
            if not n_turns:
                empty_in_a_row += 1
                continue                                  # no supervised turn: not a training step
            empty_in_a_row = 0
            step += 1
            window.append(acc / n_turns)
            window = window[-10:]
            if step % 10 == 0:
                avg = sum(window) / len(window)
                tracking.log_metrics(run, step, memory_loss=avg, sup_tokens=sup_tokens, skipped_turns=skipped_turns)
                log(f"memory step {step}/{tc.max_steps}  loss/turn(avg10) {avg:.4f}  "
                    f"turns used {used_turns} skipped {skipped_turns}  {(time.time() - t0) / step:.2f}s/conv")
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        after = memory_validation(model, tok, val, tc.seq_len, device) if val else {}
        if after:
            log(f"memory validation after: {after}")
            tracking.log_metrics(run, step, **{"val_" + k: v for k, v in after.items() if k != "tokens"})
        gain_ok = (not after) or after.get("memory_gain", 0) >= 0
        extra = {"stage": "memory", "step": step, "val_before": before, "val_after": after,
                 "skipped_turns": skipped_turns, "used_turns": used_turns, "sup_tokens": sup_tokens,
                 "backbone_frozen": mult == 0}
        if gain_ok:
            model.save(out_dir / "best.pt", extra)
        else:
            model.save(out_dir / "rejected.pt", extra)
            log("[red]memory made held-out multi-turn loss WORSE: saved as rejected.pt, not best.pt[/red]")
            status = "rejected"
        tracking.finish_run(run, status)
    return run
