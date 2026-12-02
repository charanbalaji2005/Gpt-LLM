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


def _encode_many(tok: KrishnaTokenizer, texts: list[str]) -> list[list[int]]:
    """Batched encode: the Rust tokenizer parallelises encode_batch across all CPU cores
    (per-line encode was single-threaded and took tens of minutes on ~1 GB of text)."""
    return [e.ids for e in tok.tok.encode_batch(texts, add_special_tokens=False)]


def build_pretrain_bin(tok: KrishnaTokenizer, split: str, log=print, chat_cap_frac: dict | None = None,
                       seed: int = 0, batch_lines: int = 2000) -> Path:
    import time
    from krishna.data.cleaning import fix_placeholders
    caps = {**CHAT_CAP_FRAC, **(chat_cap_frac or {})}
    src = PROCESSED_DIR / split / "pretrain.jsonl"
    out = PROCESSED_DIR / split / "pretrain.bin"
    dtype = np.uint16 if tok.vocab_size < 65536 else np.uint32
    n_text, composition = 0, {}
    tmp = out.with_suffix(".bin.tmp")
    t0, last_log = time.time(), time.time()
    with open(tmp, "wb") as fo:
        if src.exists():
            total_bytes = max(1, src.stat().st_size)
            with open(src, encoding="utf-8") as fi:
                batch: list[str] = []

                def flush():
                    nonlocal n_text
                    ids = [i for seq in _encode_many(tok, batch) for i in (*seq, tok.eos_id)]
                    np.asarray(ids, dtype=dtype).tofile(fo)
                    n_text += len(ids)
                    batch.clear()

                for line in fi:
                    batch.append(fix_placeholders(json.loads(line)["text"]))
                    if len(batch) >= batch_lines:
                        flush()
                        if time.time() - last_log > 30:
                            last_log = time.time()
                            log(f"    {split} text: {fi.buffer.tell() / total_bytes:.0%} read, {n_text:,} tokens, "
                                f"{time.time() - t0:.0f}s")
                if batch:
                    flush()
        composition["text"] = n_text
        # chat data also teaches language: append flattened chats, capped per task, randomly subsampled
        rnd = random.Random(seed)
        for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
            task = f.stem.replace("chat_", "")
            cap = int(caps.get(task, 0.2) * n_text) if n_text else None
            with open(f, encoding="utf-8") as fi:
                lines = fi.readlines()
            rnd.shuffle(lines)
            used, full = 0, False
            for s in range(0, len(lines), batch_lines):
                texts = []
                for line in lines[s:s + batch_lines]:
                    r = json.loads(line)
                    texts.append(fix_placeholders("\n".join(m["content"] for m in r["messages"])))
                buf: list[int] = []
                for seq in _encode_many(tok, texts):
                    n = len(seq) + 1
                    if cap is not None and used + n > cap:
                        full = True
                        break
                    buf.extend(seq)
                    buf.append(tok.eos_id)
                    used += n
                np.asarray(buf, dtype=dtype).tofile(fo)
                if full:
                    break
            composition[f.stem] = used
    tmp.replace(out)
    n = sum(composition.values())
    (out.with_suffix(".meta.json")).write_text(json.dumps(
        {"tokens": n, "dtype": np.dtype(dtype).name, "composition": composition,
         "sources": _bin_sources(split)}, indent=1))
    log(f"  {split}: {n:,} tokens -> {out} in {time.time() - t0:.0f}s  composition: " +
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


# Instruction-tuning mix measured in SUPERVISED TOKENS, not records (spec §8). Tasks missing from the data
# have their share redistributed; `dsa` shares the coding budget.
TASK_TOKEN_TARGETS = {"friendly": 0.25, "information": 0.25, "code": 0.20, "math": 0.15, "reasoning": 0.15}
TASK_GROUP = {"dsa": "code"}
MAX_SHORT_FRAC = 0.15        # at most this share of a task's draws may be <=2-word replies


def _reply_words(r: dict) -> int:
    asst = [m["content"] for m in r.get("messages", []) if m.get("role") == "assistant"]
    return len(asst[-1].split()) if asst else 0


def fit_chat(tok: KrishnaTokenizer, msgs: list[dict], task: str | None, ctx: str | None,
             seq_len: int) -> tuple[list[int], list[int]]:
    """Encode a conversation so the LAST assistant reply survives truncation to seq_len+1 tokens.

    Audit findings: QA records carry a passage of up to 6000 chars, so with seq_len 384 the reply was
    cut off completely (35-38% of information samples trained on nothing), and long multi-turn chats or
    long user turns did the same in the memory stage (logged loss exactly 0.0).
      1. multi-turn: drop the oldest exchanges until it fits;
      2. passage: keep a token window, centred on the answer when the answer occurs in the passage;
      3. otherwise truncate. Callers must still check that the mask is non-empty."""
    t = task
    L = seq_len + 1
    ids, mask = tok.encode_chat(msgs, task=t, context=ctx, system=SYSTEM_PROMPT)
    if len(ids) <= L:
        return ids, mask
    while len(msgs) > 2 and len(tok.encode_chat(msgs, task=t, system=SYSTEM_PROMPT)[0]) > L:
        cut = next((k for k in range(2, len(msgs)) if msgs[k]["role"] == "user"), None)
        if cut is None:
            break
        msgs = msgs[cut:]
    base, base_mask = tok.encode_chat(msgs, task=t, system=SYSTEM_PROMPT)
    if ctx:
        budget = L - len(base) - 3                       # <TOOL_RESULT><DOC> ... <END_TURN>
        if budget >= 32:
            ctx_ids = tok.encode(ctx)
            start = 0
            answer = msgs[-1]["content"].strip() if msgs and msgs[-1]["role"] == "assistant" else ""
            pos = ctx.find(answer) if answer else -1
            if pos >= 0 and len(ctx_ids) > budget:
                ans_tok = len(tok.encode(ctx[:pos]))
                start = max(0, min(ans_tok - budget // 2, len(ctx_ids) - budget))
            ctx = tok.decode(ctx_ids[start:start + budget])
            ids, mask = tok.encode_chat(msgs, task=t, context=ctx, system=SYSTEM_PROMPT)
        else:
            ids, mask = base, base_mask
    else:
        ids, mask = base, base_mask
    if sum(mask[:L]) == 0 and len(base) > L:
        # the reply itself is longer than the window or the user turn is huge: keep the reply's start
        # by trimming the user turn from the left
        user = msgs[-2]["content"] if len(msgs) >= 2 else ""
        reply_len = len(tok.encode(msgs[-1]["content"]))
        keep = max(16, L - reply_len - 64)
        user_ids = tok.encode(user)
        if len(user_ids) > keep:
            short = [*msgs[:-2], {"role": "user", "content": tok.decode(user_ids[-keep:])}, msgs[-1]]
            ids, mask = tok.encode_chat(short, task=t, system=SYSTEM_PROMPT)
    return ids[:L], mask[:L]


class ChatDataset(Dataset):
    """Multitask chat SFT.

    Index time (audit 2026-12-02): records with unresolved placeholders are skipped; short (<=2 word)
    replies are KEPT (valid answers such as 'Paris') but capped at MAX_SHORT_FRAC of each task's draws,
    because extractive / True-False data made the model answer everything with fragments.
    Item time: `encode_fit` guarantees supervised tokens; a record that still has none is replaced by
    another record of the same task (counted in `self.replaced`)."""

    def __init__(self, tok: KrishnaTokenizer, split: str, seq_len: int,
                 tasks: list[str] | None = None, use_task_tokens: bool = True, data_dir: Path | None = None,
                 filter_records: bool = True):
        from krishna.data.cleaning import has_placeholder
        self.tok, self.seq_len, self.use_task_tokens = tok, seq_len, use_task_tokens
        self.index: list[tuple[Path, int, str]] = []
        self.short: list[bool] = []
        self.skipped: Counter = Counter()
        for f in sorted(((data_dir or PROCESSED_DIR) / split).glob("chat_*.jsonl")):
            task = f.stem.replace("chat_", "")
            if tasks and task not in tasks:
                continue
            with open(f, "rb") as fh:
                off = 0
                for line in fh:
                    start, off = off, off + len(line)
                    if filter_records:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            self.skipped["malformed_json"] += 1
                            continue
                        if any(has_placeholder(m.get("content", "")) for m in r.get("messages", [])):
                            self.skipped["placeholder"] += 1
                            continue
                        n = _reply_words(r)
                        if n == 0:
                            self.skipped["no_reply"] += 1
                            continue
                        self.short.append(n <= 2)
                    else:
                        self.short.append(False)
                    self.index.append((f, start, task))
        if not self.index:
            raise ValueError(f"No chat data in {PROCESSED_DIR / split}. Run `friendlm dataset prepare`.")
        self._fh: dict[Path, object] = {}
        self._by_task: dict[str, list[int]] = {}
        for i, (_, _, t) in enumerate(self.index):
            self._by_task.setdefault(t, []).append(i)
        self.replaced = 0
        self._mean_tokens: dict[str, float] | None = None

    # ------------------------------------------------------------ sampling
    def _within_task_weights(self, task: str) -> dict[int, float]:
        """Uniform within a task, except short replies are down-weighted to <= MAX_SHORT_FRAC of draws."""
        idx = self._by_task[task]
        n_short = sum(self.short[i] for i in idx)
        n_long = len(idx) - n_short
        if n_short == 0 or n_long == 0 or n_short / len(idx) <= MAX_SHORT_FRAC:
            return {i: 1.0 / len(idx) for i in idx}
        w_short = MAX_SHORT_FRAC / n_short
        w_long = (1 - MAX_SHORT_FRAC) / n_long
        return {i: (w_short if self.short[i] else w_long) for i in idx}

    def mean_supervised_tokens(self, per_task: int = 256, seed: int = 0) -> dict[str, float]:
        """Expected supervised (loss-mask) tokens per draw from each task, measured with encode_fit."""
        if self._mean_tokens is None:
            rng = random.Random(seed)
            out = {}
            for t, idx in self._by_task.items():
                w = self._within_task_weights(t)
                pick = rng.sample(idx, min(per_task, len(idx)))
                tot = sum(w[i] for i in pick)
                out[t] = sum(w[i] * sum(self.encode_fit(self.read(i))[1][1:]) for i in pick) / max(tot, 1e-12)
            self._mean_tokens = out
        return self._mean_tokens

    def token_targets(self, targets: dict[str, float] | None = None) -> dict[str, float]:
        targets = dict(targets or TASK_TOKEN_TARGETS)
        present = set(self._by_task)
        out: dict[str, float] = {}
        for group, share in targets.items():
            members = [t for t in present if TASK_GROUP.get(t, t) == group]
            n = sum(len(self._by_task[t]) for t in members)
            for t in members:
                out[t] = share * len(self._by_task[t]) / max(1, n)
        for t in present - set(out):            # a task with no target gets a small default share
            out[t] = 0.05
        z = sum(out.values()) or 1.0
        return {t: v / z for t, v in out.items()}

    def token_balanced_weights(self, targets: dict[str, float] | None = None) -> list[float]:
        """Per-record weights so each task supplies its target share of SUPERVISED TOKENS."""
        tt = self.token_targets(targets)
        mt = self.mean_supervised_tokens()
        w = [0.0] * len(self.index)
        for t, idx in self._by_task.items():
            p_task = tt[t] / max(mt[t], 1e-6)              # draws needed per token
            for i, q in self._within_task_weights(t).items():
                w[i] = p_task * q
        z = sum(w) or 1.0
        return [x / z for x in w]

    def mix_report(self, weights: list[float], draws: int) -> dict[str, dict]:
        """Expected draws, records, epochs over the data and supervised-token share for `draws` samples."""
        mt = self.mean_supervised_tokens()
        rep = {}
        tok_tot = 0.0
        for t, idx in self._by_task.items():
            p = sum(weights[i] for i in idx)
            rep[t] = {"records": len(idx), "short_frac": round(sum(self.short[i] for i in idx) / len(idx), 3),
                      "draw_share": round(p, 4), "expected_epochs": round(p * draws / len(idx), 2),
                      "mean_sup_tokens": round(mt[t], 1)}
            rep[t]["_tok"] = p * mt[t]
            tok_tot += rep[t]["_tok"]
        for t in rep:
            rep[t]["token_share"] = round(rep[t].pop("_tok") / max(tok_tot, 1e-9), 4)
        return rep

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
        return fit_chat(self.tok, r["messages"], r.get("task", "friendly") if self.use_task_tokens else None,
                        r.get("context"), self.seq_len)

    def __getitem__(self, i):
        j = random.randint(0, len(self.data) - self.seq_len - 2)
        chunk = torch.from_numpy(self.data[j:j + self.seq_len + 1].astype(np.int64))
        x, y = chunk[:-1], chunk[1:]
        return {"input_ids": x, "targets": y, "loss_mask": torch.ones_like(y), "task_id": -1}


# Instruction-tuning mix measured in SUPERVISED TOKENS, not records (spec §8). Tasks missing from the data
# have their share redistributed; `dsa` shares the coding budget.
TASK_TOKEN_TARGETS = {"friendly": 0.25, "information": 0.25, "code": 0.20, "math": 0.15, "reasoning": 0.15}
TASK_GROUP = {"dsa": "code"}
MAX_SHORT_FRAC = 0.15        # at most this share of a task's draws may be <=2-word replies


def _reply_words(r: dict) -> int:
    asst = [m["content"] for m in r.get("messages", []) if m.get("role") == "assistant"]
    return len(asst[-1].split()) if asst else 0


class ChatDataset(Dataset):
    """Multitask chat SFT.

    Index time (audit 2026-12-02): records with unresolved placeholders are skipped; short (<=2 word)
    replies are KEPT (valid answers such as 'Paris') but capped at MAX_SHORT_FRAC of each task's draws,
    because extractive / True-False data made the model answer everything with fragments.
    Item time: `encode_fit` guarantees supervised tokens; a record that still has none is replaced by
    another record of the same task (counted in `self.replaced`)."""

    def __init__(self, tok: KrishnaTokenizer, split: str, seq_len: int,
                 tasks: list[str] | None = None, use_task_tokens: bool = True, data_dir: Path | None = None,
                 filter_records: bool = True):
        from krishna.data.cleaning import has_placeholder
        self.tok, self.seq_len, self.use_task_tokens = tok, seq_len, use_task_tokens
        self.index: list[tuple[Path, int, str]] = []
        self.short: list[bool] = []
        self.skipped: Counter = Counter()
        for f in sorted(((data_dir or PROCESSED_DIR) / split).glob("chat_*.jsonl")):
            task = f.stem.replace("chat_", "")
            if tasks and task not in tasks:
                continue
            with open(f, "rb") as fh:
                off = 0
                for line in fh:
                    start, off = off, off + len(line)
                    if filter_records:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            self.skipped["malformed_json"] += 1
                            continue
                        if any(has_placeholder(m.get("content", "")) for m in r.get("messages", [])):
                            self.skipped["placeholder"] += 1
                            continue
                        n = _reply_words(r)
                        if n == 0:
                            self.skipped["no_reply"] += 1
                            continue
                        self.short.append(n <= 2)
                    else:
                        self.short.append(False)
                    self.index.append((f, start, task))
        if not self.index:
            raise ValueError(f"No chat data in {PROCESSED_DIR / split}. Run `friendlm dataset prepare`.")
        self._fh: dict[Path, object] = {}
        self._by_task: dict[str, list[int]] = {}
        for i, (_, _, t) in enumerate(self.index):
            self._by_task.setdefault(t, []).append(i)
        self.replaced = 0
        self._mean_tokens: dict[str, float] | None = None

    # ------------------------------------------------------------ sampling
    def _within_task_weights(self, task: str) -> dict[int, float]:
        """Uniform within a task, except short replies are down-weighted to <= MAX_SHORT_FRAC of draws."""
        idx = self._by_task[task]
        n_short = sum(self.short[i] for i in idx)
        n_long = len(idx) - n_short
        if n_short == 0 or n_long == 0 or n_short / len(idx) <= MAX_SHORT_FRAC:
            return {i: 1.0 / len(idx) for i in idx}
        w_short = MAX_SHORT_FRAC / n_short
        w_long = (1 - MAX_SHORT_FRAC) / n_long
        return {i: (w_short if self.short[i] else w_long) for i in idx}

    def mean_supervised_tokens(self, per_task: int = 256, seed: int = 0) -> dict[str, float]:
        """Expected supervised (loss-mask) tokens per draw from each task, measured with encode_fit."""
        if self._mean_tokens is None:
            rng = random.Random(seed)
            out = {}
            for t, idx in self._by_task.items():
                w = self._within_task_weights(t)
                pick = rng.sample(idx, min(per_task, len(idx)))
                tot = sum(w[i] for i in pick)
                out[t] = sum(w[i] * sum(self.encode_fit(self.read(i))[1][1:]) for i in pick) / max(tot, 1e-12)
            self._mean_tokens = out
        return self._mean_tokens

    def token_targets(self, targets: dict[str, float] | None = None) -> dict[str, float]:
        targets = dict(targets or TASK_TOKEN_TARGETS)
        present = set(self._by_task)
        out: dict[str, float] = {}
        for group, share in targets.items():
            members = [t for t in present if TASK_GROUP.get(t, t) == group]
            n = sum(len(self._by_task[t]) for t in members)
            for t in members:
                out[t] = share * len(self._by_task[t]) / max(1, n)
        for t in present - set(out):            # a task with no target gets a small default share
            out[t] = 0.05
        z = sum(out.values()) or 1.0
        return {t: v / z for t, v in out.items()}

    def token_balanced_weights(self, targets: dict[str, float] | None = None) -> list[float]:
        """Per-record weights so each task supplies its target share of SUPERVISED TOKENS."""
        tt = self.token_targets(targets)
        mt = self.mean_supervised_tokens()
        w = [0.0] * len(self.index)
        for t, idx in self._by_task.items():
            p_task = tt[t] / max(mt[t], 1e-6)              # draws needed per token
            for i, q in self._within_task_weights(t).items():
                w[i] = p_task * q
        z = sum(w) or 1.0
        return [x / z for x in w]

    def mix_report(self, weights: list[float], draws: int) -> dict[str, dict]:
        """Expected draws, records, epochs over the data and supervised-token share for `draws` samples."""
        mt = self.mean_supervised_tokens()
        rep = {}
        tok_tot = 0.0
        for t, idx in self._by_task.items():
            p = sum(weights[i] for i in idx)
            rep[t] = {"records": len(idx), "short_frac": round(sum(self.short[i] for i in idx) / len(idx), 3),
                      "draw_share": round(p, 4), "expected_epochs": round(p * draws / len(idx), 2),
                      "mean_sup_tokens": round(mt[t], 1)}
            rep[t]["_tok"] = p * mt[t]
            tok_tot += rep[t]["_tok"]
        for t in rep:
            rep[t]["token_share"] = round(rep[t].pop("_tok") / max(tok_tot, 1e-9), 4)
        return rep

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
        msgs = r["messages"]
        ctx = r.get("context")
        L = self.seq_len + 1
        ids, mask = self.tok.encode_chat(msgs, task=t, context=ctx, system=SYSTEM_PROMPT)
        if len(ids) <= L:
            return ids, mask
        # 1) multi-turn: drop the oldest exchanges (keep a user-first conversation) until it fits
        while len(msgs) > 2 and len(self.tok.encode_chat(msgs, task=t, system=SYSTEM_PROMPT)[0]) > L:
            cut = next((k for k in range(2, len(msgs)) if msgs[k]["role"] == "user"), None)
            if cut is None:
                break
            msgs = msgs[cut:]
        base, base_mask = self.tok.encode_chat(msgs, task=t, system=SYSTEM_PROMPT)
        if ctx:
            # 2) passage: keep a token window that contains the answer when the answer occurs in it
            budget = L - len(base) - 3                       # <TOOL_RESULT><DOC> ... <END_TURN>
            if budget >= 32:
                ctx_ids = self.tok.encode(ctx)
                start = 0
                answer = msgs[-1]["content"].strip() if msgs and msgs[-1]["role"] == "assistant" else ""
                pos = ctx.find(answer) if answer else -1
                if pos >= 0 and len(ctx_ids) > budget:
                    ans_tok = len(self.tok.encode(ctx[:pos]))
                    start = max(0, min(ans_tok - budget // 2, len(ctx_ids) - budget))
                ctx = self.tok.decode(ctx_ids[start:start + budget])
                ids, mask = self.tok.encode_chat(msgs, task=t, context=ctx, system=SYSTEM_PROMPT)
            else:
                ids, mask = base, base_mask
        else:
            ids, mask = base, base_mask
        return ids[:L], mask[:L]

    def __getitem__(self, i):
        return self.item_with_record(i)[0]

    def item_with_record(self, i) -> tuple[dict, dict]:
        r = self.read(i)
        task = r.get("task", "friendly")
        ids, mask = self.encode_fit(r)
        tries = 0
        while sum(mask[1:]) == 0 and tries < 20:       # never return a sample with no supervised target
            pool = self._by_task.get(self.index[i][2]) or range(len(self.index))
            i = pool[random.randrange(len(pool))]
            r = self.read(i)
            task = r.get("task", "friendly")
            ids, mask = self.encode_fit(r)
            tries += 1
            self.replaced += 1
        pad = self.seq_len + 1 - len(ids)
        ids = ids + [self.tok.pad_id] * pad
        mask = mask + [0] * pad
        t = torch.tensor(ids)
        m = torch.tensor(mask[1:])
        return {"input_ids": t[:-1], "targets": t[1:], "loss_mask": m,
                "task_id": TASK_INDEX.get(task, -1) if self.use_task_tokens else -1}, r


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
