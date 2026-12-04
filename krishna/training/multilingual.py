"""Multilingual alignment: pull the representations of parallel texts together (and apart from non-parallel ones).

Loss (symmetric InfoNCE over a batch of parallel pairs, as in LaBSE / mSimCSE):
    z = normalize(mean_pool(hidden(text)))       hidden = final-layer states of the SAME language model
    L = ( CE(z_src z_tgt^T / tau, I) + CE(z_tgt z_src^T / tau, I) ) / 2
Used as an auxiliary term next to the LM loss (lambda small), so the shared representation of e.g. Devanagari Hindi,
romanised Hindi (Hinglish) and English converges while generation is still trained by the language loss.

Parallel data, JSONL {"src": ..., "tgt": ..., "kind": ...} at datasets/multilingual/parallel.jsonl:
  * script pairs built HERE from data already on disk: Devanagari Hindi sentences and their deterministic
    romanisation (`romanize`), i.e. the same sentence in the two scripts Indian users actually type.
    This aligns SCRIPTS, not languages: it does not teach Hindi<->English meaning.
  * semantic Hindi<->English / Telugu<->English pairs need a translation corpus (e.g. IIT Bombay En-Hi,
    Samanantar). None is on disk; add one with `friendlm dataset download` and write it to the same JSONL.
Evaluation: cross-lingual retrieval accuracy@1 (for each src, is its own tgt the nearest among the batch?).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna.config import ROOT

PARALLEL = ROOT / "datasets" / "multilingual" / "parallel.jsonl"

# ---------------------------------------------------------------- Devanagari -> Latin (simplified ITRANS-like)
_V = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
      "ऋ": "ri", "ऑ": "o", "ॲ": "e"}
_M = {"ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
      "ॉ": "o", "ॅ": "e"}
_C = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
      "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
      "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
      "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "d", "ढ़": "rh", "फ़": "f"}
_SIGN = {"ं": "n", "ँ": "n", "ः": "h", "्": "", "़": "", "।": ".", "॥": "."}
_DIGIT = {chr(0x0966 + i): str(i) for i in range(10)}


def romanize(text: str) -> str:
    """Deterministic Devanagari -> Latin transliteration in the informal style used in Hinglish chat
    (schwa deletion at word end: 'कमल' -> 'kamal'). Non-Devanagari characters pass through unchanged."""
    out, i, s = [], 0, text
    while i < len(s):
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if ch in _C:
            if nxt == "़":                              # decomposed nukta: क + ़ -> क़
                ch, i = ch + nxt, i + 1
                nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(_C.get(ch, _C.get(ch[0], "")))
            if nxt in _M:
                out.append(_M[nxt])
                i += 1
            elif nxt == "्":
                i += 1
            elif nxt and "ऀ" <= nxt <= "ॿ" and nxt not in ("।", "॥"):
                out.append("a")                              # inherent vowel before another Devanagari sign
            # otherwise word-final: inherent 'a' dropped (schwa deletion, 'कमल' -> 'kamal')
        elif ch in _V:
            out.append(_V[ch])
        elif ch in _SIGN:
            out.append(_SIGN[ch])
        elif ch in _DIGIT:
            out.append(_DIGIT[ch])
        elif ch in _M:
            out.append(_M[ch])
        else:
            out.append(ch)
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def build_script_pairs(limit: int = 20000, seed: int = 0, out: Path = PARALLEL) -> int:
    """Devanagari sentences from datasets/raw (multilingual) -> {src: devanagari, tgt: romanised}."""
    rng = random.Random(seed)
    sents = []
    for f in sorted((ROOT / "datasets" / "raw" / "multilingual").rglob("*.txt")):
        for line in f.open(encoding="utf-8", errors="ignore"):
            for s in re.split(r"(?<=[।.!?])\s+", line.strip()):
                dev = sum("ऀ" <= c <= "ॿ" for c in s)
                if 20 <= len(s) <= 200 and dev / max(1, len(s.replace(" ", ""))) > 0.8:
                    sents.append(s)
    sents = list(dict.fromkeys(sents))
    rng.shuffle(sents)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for s in sents[:limit]:
            f.write(json.dumps({"src": s, "tgt": romanize(s), "kind": "script_hi_deva_latn"}, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_pairs(path: Path = PARALLEL, limit: int | None = None) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("src") and r.get("tgt"):
            out.append(r)
            if limit and len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------- loss / eval
def embed(model, tok, texts: list[str], seq: int = 96, device=None) -> torch.Tensor:
    device = device or next(model.parameters()).device
    enc = [tok.encode(t)[:seq] or [tok.pad_id] for t in texts]
    L = max(len(e) for e in enc)
    ids = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
    m = torch.zeros((len(enc), L))
    for b, e in enumerate(enc):
        ids[b, :len(e)] = torch.tensor(e)
        m[b, :len(e)] = 1
    ids, m = ids.to(device), m.to(device)
    h = model(ids, return_hidden=True)["hidden"].float()
    z = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
    return F.normalize(z, dim=-1)


def alignment_loss(model, tok, pairs: list[dict], tau: float = 0.05, seq: int = 96) -> torch.Tensor:
    zs = embed(model, tok, [p["src"] for p in pairs], seq)
    zt = embed(model, tok, [p["tgt"] for p in pairs], seq)
    logits = zs @ zt.T / tau
    y = torch.arange(len(pairs), device=logits.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


@torch.no_grad()
def retrieval_acc(model, tok, pairs: list[dict], batch: int = 64, seq: int = 96) -> float:
    """Cross-lingual retrieval acc@1 inside batches of `batch` candidates (chance = 1/batch)."""
    model.eval()
    hit, n = 0, 0
    for s in range(0, len(pairs) - 1, batch):
        b = pairs[s:s + batch]
        if len(b) < 2:
            break
        zs, zt = embed(model, tok, [p["src"] for p in b], seq), embed(model, tok, [p["tgt"] for p in b], seq)
        hit += int((zs @ zt.T).argmax(1).eq(torch.arange(len(b), device=zs.device)).sum())
        n += len(b)
    return hit / max(1, n)
