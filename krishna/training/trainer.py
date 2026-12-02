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
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler else None, "step": step, "train_config": asdict(tc),
                "stage": stage, "best_val": best, "rng": {"py": random.getstate(), "np": np.random.get_state(),
                                                         "torch": torch.get_rng_state()},
                "extra": {"stage": stage, "step": step}}, tmp)
    tmp.replace(path)  # atomic write: a crash mid-save never corrupts the last good checkpoint


def load_or_init(model_cfg: ModelConfig, init_from: Path | None, device) -> FriendLM:
    if init_from and Path(init_from).exists():
        model, _ = FriendLM.load(init_from, device)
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
        self.opt = make_optimizer(model, tc, device)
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

    def _forward_loss(self, b) -> torch.Tensor:
        d = self.device
        nb = self.device.type == "cuda"
        with self._autocast():
            out = self.model(b["input_ids"].to(d, non_blocking=nb), targets=b["targets"].to(d, non_blocking=nb),
                             loss_mask=b["loss_mask"].to(d, non_blocking=nb),
                             task_ids=b["task_ids"].to(d) if b["task_ids"] is not None else None)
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
                        loss = self._forward_loss(mb) * (mb["input_ids"].shape[0] / n) / len(batches)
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
        sampler = InfiniteWeightedSampler(sample_weights, seed=tc.seed) if sample_weights else None
        dl = DataLoader(train_ds, batch_size=tc.batch_size, sampler=sampler, shuffle=False,
                        collate_fn=collate, num_workers=0, pin_memory=self.device.type == "cuda")
        vl = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, collate_fn=collate) if val_ds else None
        run = tracking.start_run(self.stage, self.model.cfg.name, {"model": self.model.cfg.to_dict(), "train": asdict(tc)})
        self.model.train()
        it = iter(dl)
        t0, tokens_seen, hist = time.time(), 0, []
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
                        g["lr"] = lr_at(self.step, tc)
                    batches = [next(it) for _ in range(tc.grad_accum)]
                    step_loss = self._accumulate(batches)
                    tokens_seen += sum(int(b["loss_mask"].sum()) for b in batches)
                    if self.scaler:
                        self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
                    if self.scaler:
                        self.scaler.step(self.opt); self.scaler.update()
                    else:
                        self.opt.step()
                    self.opt.zero_grad(set_to_none=True)
                    self.step += 1
                    hist.append(step_loss)
                    if self.step % 10 == 0:
                        tracking.log_metrics(run, self.step, train_loss=step_loss, lr=lr_at(self.step, tc),
                                             tok_per_s=tokens_seen / (time.time() - t0))
                    if vl and (self.step % tc.eval_every == 0 or self.step == tc.max_steps):
                        v = self.evaluate(vl)
                        tracking.log_metrics(run, self.step, val_loss=v, val_ppl=math.exp(min(20, v)))
                        if v < self.best_val:
                            self.best_val = v
                            self.model.save(self.out_dir / "best.pt", {"stage": self.stage, "step": self.step, "val": v})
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
            tracking.finish_run(run, status)
        if not (self.out_dir / "best.pt").exists():
            self.model.save(self.out_dir / "best.pt", {"stage": self.stage, "step": self.step})
        return run


# ---------------------------------------------------------------- memory stage (Transformer + LSTM, TBPTT)
def train_memory(model: FriendLM, tok, conversations, tc: TrainConfig, device, out_dir: Path, log=print,
                 replay=None) -> int:
    """Joint training on multi-turn chats. For each conversation:
    turn k is encoded with the memory state from turns < k; loss on the reply;
    then the LSTM is updated from that turn's hidden states. Gradients flow
    through up to `tbptt` turns (truncated back-propagation through time)."""
    assert model.memory is not None, "model was built with use_lstm_memory=False"
    tbptt = tc.extra.get("tbptt", 4)
    # Anti-forgetting (audit finding): this stage used to fine-tune EVERY weight at full LR on the few
    # multi-turn chats only, so the whole model collapsed onto them ("Nice, what did you build?").
    # Now: backbone LR is scaled down, and single-turn SFT replay is mixed in.
    mult = tc.extra.get("backbone_lr_mult", 0.1)
    replay_ratio = tc.extra.get("replay_ratio", 0.5) if replay else 0.0
    replay = list(replay or [])
    mem_p = [p for n, p in model.named_parameters() if n.startswith("memory.") and p.requires_grad]
    bb_p = [p for n, p in model.named_parameters() if not n.startswith("memory.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": mem_p, "mult": 1.0, "weight_decay": 0.0},
                             {"params": bb_p, "mult": mult, "weight_decay": tc.weight_decay}],
                            lr=tc.lr, betas=(0.9, 0.95), eps=1e-8)
    log(f"memory stage: backbone lr x{mult}, replay ratio {replay_ratio:.2f} over {len(replay)} SFT records")
    dtype = amp_dtype(device)
    run = tracking.start_run("memory", model.cfg.name, {"train": asdict(tc)})
    model.train()
    step, t0 = 0, time.time()
    convs = list(conversations)
    if not convs:
        raise ValueError("No multi-turn conversations found for memory training")
    try:
        while step < tc.max_steps:
            conv = random.choice(replay) if replay and random.random() < replay_ratio else random.choice(convs)
            msgs = conv["messages"]
            state = model.memory.init_state(1, device)
            opt.zero_grad(set_to_none=True)
            acc, n_turns = 0.0, 0
            for i in range(0, len(msgs) - 1, 2):
                user, reply = msgs[i], msgs[i + 1]
                ids, mask = tok.encode_chat([user, reply], task=conv.get("task"), system=SYSTEM_PROMPT)
                ids, mask = ids[: tc.seq_len + 1], mask[: tc.seq_len + 1]
                x = torch.tensor(ids[:-1], device=device)[None]
                y = torch.tensor(ids[1:], device=device)[None]
                m = torch.tensor(mask[1:], device=device)[None]
                tid = torch.tensor([TASK_INDEX.get(conv.get("task", "friendly"), 0)], device=device)
                with (torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False)):
                    out = model(x, targets=y, loss_mask=m, task_ids=tid, mem_state=state, return_hidden=True)
                (out["loss"] / tbptt).backward(retain_graph=True)
                acc += out["loss"].item()
                n_turns += 1
                turn_mask = (x != tok.pad_id)
                state = model.memory.update(out["hidden"].float(), turn_mask, state)
                if n_turns % tbptt == 0:            # truncate the graph
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                    for g in opt.param_groups:
                        g["lr"] = lr_at(step, tc) * g.get("mult", 1.0)
                    opt.step(); opt.zero_grad(set_to_none=True)
                    state = (state[0].detach(), state[1].detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc) * g.get("mult", 1.0)
            opt.step()
            step += 1
            if step % 10 == 0:
                tracking.log_metrics(run, step, memory_loss=acc / max(1, n_turns))
                log(f"memory step {step}/{tc.max_steps}  loss/turn {acc / max(1, n_turns):.4f}  "
                    f"{(time.time() - t0) / step:.2f}s/conv")
    finally:
        tracking.finish_run(run)
        model.save(out_dir / "best.pt", {"stage": "memory", "step": step})
    return run
