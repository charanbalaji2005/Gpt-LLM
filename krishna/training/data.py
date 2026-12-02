"""Datasets for the training stages.

Pretraining: all text is tokenized once into a flat uint16 memmap file
(train.bin). Training samples random windows -> uses almost no RAM, which
matters with 16 GB.

Chat / multitask: records stay as JSONL; we store byte offsets so any line
can be read on demand. Loss is masked so the model only learns to produce
assistant replies, not to imitate users.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from krishna.config import PROCESSED_DIR, TASKS
from krishna.tokenizer.bpe import KrishnaTokenizer

TASK_INDEX = {t: i for i, t in enumerate(TASKS)}
# Single source of truth for training AND inference (see krishna/identity.py). Checkpoints trained
# before this change used "You are FriendLM, a friendly AI..." - re-run SFT so formats match.
from krishna.identity import load_identity  # noqa: E402

SYSTEM_PROMPT = load_identity().system_prompt()


def _bin_sources(split: str, data_dir: Path | None = None) -> dict:
    """Fingerprint of everything pretrain.bin is built from (files + tokenizer)."""
    from krishna.config import TOKENIZER_PATH
    d = (data_dir or PROCESSED_DIR) / split
    files = [d / "pretrain.jsonl"] + sorted(d.glob("chat_*.jsonl"))
    fp = {f.name: [f.stat().st_size, int(f.stat().st_mtime)] for f in files if f.exists()}
    if TOKENIZER_PATH.exists():
        fp["tokenizer.json"] = [TOKENIZER_PATH.stat().st_size, int(TOKENIZER_PATH.stat().st_mtime)]
    return fp


def pretrain_bin_is_stale(split: str, data_dir: Path | None = None) -> tuple[bool, list[str]]:
    """The bin is a CACHE of the processed JSONL. Audit finding: it used to be rebuilt only when missing,
    so re-running `dataset prepare` (e.g. after the _comma_ fix) silently kept training on old text."""
    d = (data_dir or PROCESSED_DIR) / split
    meta_p = d / "pretrain.meta.json"
    if not (d / "pretrain.bin").exists() or not meta_p.exists():
        return True, ["missing"]
    meta = json.loads(meta_p.read_text())
    old = meta.get("sources")
    if old is None:
        return True, ["built by an old version without a source fingerprint"]
    new = _bin_sources(split, data_dir)
    why = [f"{k} changed" for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
    return bool(why), why


# Pretraining is for GENERAL language. Flattened chats are useful, but code chats alone were larger than
# all pretraining text together (38.8M vs 22.0M est. tokens), so the base model learned "continue with
# Python" as its default. Each chat task may add at most this fraction of the plain-text token count.
CHAT_CAP_FRAC = {"code": 0.15, "dsa": 0.15, "information": 0.25, "math": 0.15, "friendly": 0.35, "reasoning": 0.1}


def build_pretrain_bin(tok: KrishnaTokenizer, split: str, log=print, chat_cap_frac: dict | None = None,
                       seed: int = 0) -> Path:
    from krishna.data.cleaning import fix_placeholders
    caps = {**CHAT_CAP_FRAC, **(chat_cap_frac or {})}
    src = PROCESSED_DIR / split / "pretrain.jsonl"
    out = PROCESSED_DIR / split / "pretrain.bin"
    dtype = np.uint16 if tok.vocab_size < 65536 else np.uint32
    n_text, composition = 0, {}
    tmp = out.with_suffix(".bin.tmp")
    with open(tmp, "wb") as fo:
        if src.exists():
            with open(src, encoding="utf-8") as fi:
                buf: list[int] = []
                for line in fi:
                    buf.extend(tok.encode(fix_placeholders(json.loads(line)["text"])) + [tok.eos_id])
                    if len(buf) > 1_000_000:
                        np.asarray(buf, dtype=dtype).tofile(fo)
                        n_text += len(buf)
                        buf = []
                np.asarray(buf, dtype=dtype).tofile(fo)
                n_text += len(buf)
        composition["text"] = n_text
        # chat data also teaches language: append flattened chats, capped per task, randomly subsampled
        rnd = random.Random(seed)
        for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
            task = f.stem.replace("chat_", "")
            cap = int(caps.get(task, 0.2) * n_text) if n_text else None
            with open(f, encoding="utf-8") as fi:
                lines = fi.readlines()
            rnd.shuffle(lines)
            buf, used = [], 0
            for line in lines:
                r = json.loads(line)
                t = fix_placeholders("\n".join(m["content"] for m in r["messages"]))
                ids = tok.encode(t) + [tok.eos_id]
                if cap is not None and used + len(ids) > cap:
                    break
                buf.extend(ids)
                used += len(ids)
            np.asarray(buf, dtype=dtype).tofile(fo)
            composition[f.stem] = used
    tmp.replace(out)
    n = sum(composition.values())
    (out.with_suffix(".meta.json")).write_text(json.dumps(
        {"tokens": n, "dtype": np.dtype(dtype).name, "composition": composition,
         "sources": _bin_sources(split)}, indent=1))
    log(f"  {split}: {n:,} tokens -> {out}  composition: " +
        ", ".join(f"{k} {v / max(1, n):.0%}" for k, v in composition.items()))
    return out


class PretrainDataset(Dataset):
    def __init__(self, split: str, seq_len: int, samples_per_epoch: int = 10**9):
        meta = json.loads((PROCESSED_DIR / split / "pretrain.meta.json").read_text())
        self.data = np.memmap(PROCESSED_DIR / split / "pretrain.bin", dtype=meta["dtype"], mode="r")
        self.seq_len = seq_len
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{split} pretrain set has only {len(self.data)} tokens (< seq_len)")
        self.n = samples_per_epoch

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        j = random.randint(0, len(self.data) - self.seq_len - 2)
        chunk = torch.from_numpy(self.data[j:j + self.seq_len + 1].astype(np.int64))
        x, y = chunk[:-1], chunk[1:]
        return {"input_ids": x, "targets": y, "loss_mask": torch.ones_like(y), "task_id": -1}


class ChatDataset(Dataset):
    """Multitask chat SFT with task-balanced sampling weights (temperature alpha)."""

    def __init__(self, tok: KrishnaTokenizer, split: str, seq_len: int,
                 tasks: list[str] | None = None, use_task_tokens: bool = True, data_dir: Path | None = None):
        self.tok, self.seq_len, self.use_task_tokens = tok, seq_len, use_task_tokens
        self.index: list[tuple[Path, int, str]] = []
        for f in sorted(((data_dir or PROCESSED_DIR) / split).glob("chat_*.jsonl")):
            task = f.stem.replace("chat_", "")
            if tasks and task not in tasks:
                continue
            with open(f, "rb") as fh:
                off = 0
                for line in fh:
                    self.index.append((f, off, task))
                    off += len(line)
        if not self.index:
            raise ValueError(f"No chat data in {PROCESSED_DIR / split}. Run `friendlm dataset prepare`.")
        self._fh: dict[Path, object] = {}

    def sample_weights(self, alpha: float = 0.5, task_weights: dict[str, float] | None = None) -> list[float]:
        """p(task) ∝ w_task · n_task^alpha. alpha=1 natural mix, alpha=0 uniform over tasks.
        Stops huge datasets (e.g. code) from drowning small ones (e.g. empathy); `task_weights`
        lets you deliberately up-weight conversation for a chat model."""
        counts = Counter(t for _, _, t in self.index)
        tw = task_weights or {}
        return [tw.get(t, 1.0) * counts[t] ** alpha / counts[t] for _, _, t in self.index]

    def task_shares(self, alpha: float = 0.5, task_weights: dict[str, float] | None = None) -> dict[str, float]:
        counts = Counter(t for _, _, t in self.index)
        tw = task_weights or {}
        raw = {t: tw.get(t, 1.0) * n ** alpha for t, n in counts.items()}
        z = sum(raw.values()) or 1.0
        return {t: round(v / z, 3) for t, v in sorted(raw.items())}

    def task_counts(self) -> dict:
        return dict(Counter(t for _, _, t in self.index))

    def __len__(self):
        return len(self.index)

    def read(self, i) -> dict:
        f, off, _ = self.index[i]
        fh = self._fh.get(f) or open(f, "rb")
        self._fh[f] = fh
        fh.seek(off)
        return json.loads(fh.readline())

    def encode_fit(self, r: dict) -> tuple[list[int], list[int]]:
        """Encode a record so the assistant reply survives truncation.
        Audit finding: QA records carry a retrieval passage of up to 6000 chars; with seq_len 384 the
        reply was cut off completely, so those samples trained on NOTHING (zero loss mask) - or, when
        partly cut, taught the model replies that never reach <END_TURN>. The passage is now trimmed
        (by tokens) to the budget that leaves room for the reply."""
        task = r.get("task", "friendly")
        t = task if self.use_task_tokens else None
        ctx = r.get("context")
        ids, mask = self.tok.encode_chat(r["messages"], task=t, context=ctx, system=SYSTEM_PROMPT)
        if ctx and sum(mask[: self.seq_len + 1]) < sum(mask):
            base, base_mask = self.tok.encode_chat(r["messages"], task=t, system=SYSTEM_PROMPT)
            budget = self.seq_len + 1 - len(base) - 3          # <TOOL_RESULT><DOC> ... <END_TURN>
            if budget >= 32:
                ctx = self.tok.decode(self.tok.encode(ctx)[:budget])
                ids, mask = self.tok.encode_chat(r["messages"], task=t, context=ctx, system=SYSTEM_PROMPT)
            else:
                ids, mask = base, base_mask
        return ids[: self.seq_len + 1], mask[: self.seq_len + 1]

    def __getitem__(self, i):
        r = self.read(i)
        task = r.get("task", "friendly")
        ids, mask = self.encode_fit(r)
        pad = self.seq_len + 1 - len(ids)
        ids = ids + [self.tok.pad_id] * pad
        mask = mask + [0] * pad
        t = torch.tensor(ids)
        m = torch.tensor(mask[1:])
        return {"input_ids": t[:-1], "targets": t[1:], "loss_mask": m,
                "task_id": TASK_INDEX.get(task, -1) if self.use_task_tokens else -1}


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("input_ids", "targets", "loss_mask")}
    tids = [b["task_id"] for b in batch]
    out["task_ids"] = None if any(t < 0 for t in tids) else torch.tensor(tids)
    return out


def iter_conversations(split: str, min_assistant_turns: int = 2, limit: int | None = None):
    """Multi-turn conversations for joint Transformer+LSTM memory training."""
    n = 0
    for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if sum(m["role"] == "assistant" for m in r["messages"]) >= min_assistant_turns:
                    yield r
                    n += 1
                    if limit and n >= limit:
                        return
