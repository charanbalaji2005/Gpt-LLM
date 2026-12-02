"""Dense retrieval encoder trained FROM SCRATCH (no pretrained sentence embeddings).

Architecture: token embedding -> 2-layer bidirectional Transformer encoder ->
mean pooling -> linear -> L2-normalised 256-d vector.

Training (contrastive / InfoNCE): for a batch of (query, positive passage)
pairs, every other passage in the batch is a negative, plus one BM25 "hard
negative" per query (a passage that shares words but is not the answer).
Loss = cross-entropy over similarity scores / temperature.

Training pairs come from (a) QA datasets with a context passage and
(b) the Inverse Cloze Task: a sentence is the query, its surrounding
passage (with that sentence removed) is the positive. (b) needs no labels.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import CKPT_DIR

ENCODER_PATH = CKPT_DIR / "retriever.pt"


class DualEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 2, n_heads: int = 4,
                 out_dim: int = 256, max_len: int = 256, pad_id: int = 0):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                        out_dim=out_dim, max_len=max_len, pad_id=pad_id)
        self.pad_id, self.max_len = pad_id, max_len
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, out_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad = ids == self.pad_id
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        h = self.enc(x, src_key_padding_mask=pad)
        m = (~pad).float().unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.out(pooled), dim=-1)

    def save(self, path: Path = ENCODER_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": self.cfg, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path = ENCODER_PATH, device="cpu") -> "DualEncoder":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = cls(**ck["cfg"])
        m.load_state_dict(ck["state"])
        return m.to(device).eval()


def batch_encode(model: DualEncoder, tok, texts: list[str], device, bs: int = 64) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            outs.append(model(pad_batch([tok.encode(t)[: model.max_len] for t in texts[i:i + bs]],
                                        model.pad_id).to(device)).cpu())
    return torch.cat(outs) if outs else torch.zeros(0, model.cfg["out_dim"])


def pad_batch(seqs: list[list[int]], pad_id: int) -> torch.Tensor:
    L = max(1, max(len(s) for s in seqs))
    return torch.tensor([s + [pad_id] * (L - len(s)) for s in seqs])


def inverse_cloze_pairs(passages: list[str], n: int, rnd: random.Random) -> list[tuple[str, str]]:
    pairs = []
    for _ in range(n * 3):
        p = rnd.choice(passages)
        sents = [s for s in re.split(r"(?<=[.!?।])\s+", p) if len(s.split()) >= 4]
        if len(sents) < 3:
            continue
        i = rnd.randrange(len(sents))
        q = sents[i]
        ctx = " ".join(sents[:i] + sents[i + 1:]) if rnd.random() < 0.9 else p  # mostly remove the sentence
        pairs.append((q, ctx))
        if len(pairs) >= n:
            break
    return pairs


def train_encoder(tok, pairs: list[tuple[str, str]], device, steps: int = 2000, bs: int = 64,
                  lr: float = 3e-4, temperature: float = 0.05, hard_negatives: bool = True, log=print) -> DualEncoder:
    from krishna.rag.bm25 import BM25
    if len({p for _, p in pairs}) < 8:
        raise ValueError("Need at least 8 distinct passages to train the retriever")
    model = DualEncoder(tok.vocab_size, pad_id=tok.pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    passages = list({p for _, p in pairs})
    hard: dict[str, str] = {}
    if hard_negatives:                     # precompute once: top BM25 hit that is NOT the positive
        bm25 = BM25(passages)
        for q, p in pairs:
            hard[q] = next((passages[i] for i, _ in bm25.search(q, 5) if passages[i] != p), "")
    rnd = random.Random(0)
    model.train()
    for step in range(1, steps + 1):
        batch, used = [], set()            # unique positives per batch -> no false negatives
        for q, p in rnd.sample(pairs, min(len(pairs), bs * 3)):
            if p not in used:
                batch.append((q, p)); used.add(p)
            if len(batch) == bs:
                break
        qs = [q for q, _ in batch]
        ps = [p for _, p in batch]
        negs = [hard[q] for q, _ in batch if hard.get(q) and hard[q] not in used]
        enc = lambda xs: model(pad_batch([tok.encode(x)[: model.max_len] for x in xs], tok.pad_id).to(device))  # noqa
        q_emb, p_emb = enc(qs), enc(ps + negs)
        logits = q_emb @ p_emb.T / temperature                  # (bs, bs[+bs])
        labels = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == steps:
            acc = (logits.argmax(-1) == labels).float().mean().item()
            log(f"retriever step {step}/{steps} loss {loss.item():.4f} in-batch acc {acc:.3f}")
    model.eval()
    model.save()
    return model
