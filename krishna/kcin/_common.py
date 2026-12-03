"""Shared helpers for KCIN training entry points: checkpoint resolution, the held-out chat LM-loss check used
by every validation gate, and the never-overwrite-the-init rule. Reuses krishna.training.ccrl's pair loader and
sequence scorer (no second implementation of chat encoding or scoring)."""
from __future__ import annotations

from pathlib import Path

import torch

from krishna import config as C


def device_of(pref: str | torch.device = "cpu") -> torch.device:
    from krishna.training.trainer import pick_device
    return pref if isinstance(pref, torch.device) else pick_device(pref)


def resolve_ckpt(size: str, stages=("sft",), explicit: Path | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for st in stages:
        p = C.CKPT_DIR / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint for size {size} in stages {stages} under {C.CKPT_DIR}")


def safe_out_path(out_dir: Path, init: Path) -> Path:
    out = Path(out_dir) / "best.pt"
    if out.resolve() == Path(init).resolve():
        raise ValueError(f"refusing to overwrite the init checkpoint {init}")
    return out


@torch.no_grad()
def chat_lm_loss(model, tok, device, n: int = 64, seq: int = 256, split: str = "val",
                 data_dir: Path | None = None) -> float | None:
    """Mean per-token NLL of true replies on held-out chat pairs (processed/<split>/chat_*.jsonl). None when no
    processed data is available (the caller logs that the LM-regression check was skipped). `model` must accept
    model(idx, task_ids=...) and return {'logits': ...} (FriendLM and the KCIN wrappers do)."""
    from krishna.training.ccrl import _task_id, encode_candidate, load_pairs, score_sequences
    items = load_pairs(split, tasks=("friendly", "information", "reasoning"), limit=n, seed=7, data_dir=data_dir)
    if not items:
        return None
    was = model.training
    model.eval()
    nll = tot = 0.0
    for i in range(0, len(items), 8):
        chunk = items[i:i + 8]
        seqs = [encode_candidate(tok, it, it["reply"], seq) for it in chunk]
        keep = [(s, _task_id(it["task"])) for s, it in zip(seqs, chunk) if sum(s[1]) > 0]
        if not keep:
            continue
        _, nl, nt = score_sequences(model, [k[0] for k in keep], [k[1] for k in keep], tok.pad_id, device)
        nll += float(nl.sum())
        tot += float(nt.sum())
    model.train(was)
    return nll / tot if tot else None
