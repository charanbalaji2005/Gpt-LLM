"""Contrastive semantic representations (spec 7) on the FriendLM backbone.

SemanticEncoder  sentence embedding = normalised projection of the mean-pooled final hidden states of the text
                 (plain tokens, no chat template); the backbone may be frozen (default) or fine-tuned.
Losses           InfoNCE (in-batch + optional hard negatives), triplet with semi-hard negatives mined inside the
                 batch, supervised contrastive (Khosla et al. 2020) with class labels (e.g. task / intent).
Data             positive pairs from held-in chat records: (user message, assistant reply); class label = task.
Evaluation       retrieval on HELD-OUT pairs (test split): Recall@1/5, MRR; alignment (mean positive distance)
                 and uniformity (log mean exp(-2 d^2)) of Wang & Isola 2020 - independent of text generation.
"""
from __future__ import annotations

import json
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import PROCESSED_DIR


class SemanticEncoder(nn.Module):
    def __init__(self, model, tok, dim: int = 256, max_len: int = 64):
        super().__init__()
        self.model, self.tok, self.max_len = model, tok, max_len
        self.proj = nn.Sequential(nn.Linear(model.cfg.d_model, model.cfg.d_model), nn.GELU(),
                                  nn.Linear(model.cfg.d_model, dim))

    def forward(self, texts: list[str]) -> torch.Tensor:
        dev = next(self.proj.parameters()).device
        rows = [[self.tok.bos_id] + self.tok.encode(t)[: self.max_len - 1] for t in texts]
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), self.tok.pad_id, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
        ids = ids.to(dev)
        h = self.model(ids, return_hidden=True)["hidden"].float()
        m = (ids != self.tok.pad_id).float().unsqueeze(-1)
        return F.normalize(self.proj((h * m).sum(1) / m.sum(1).clamp(min=1)), dim=-1)


def info_nce(q, p, hard_neg=None, tau: float = 0.05):
    cand = p if hard_neg is None else torch.cat([p, hard_neg])
    logits = q @ cand.T / tau
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def triplet_semi_hard(q, p, margin: float = 0.2):
    """For each anchor, the hardest in-batch negative that is still farther than its positive (semi-hard)."""
    sim = q @ p.T
    pos = sim.diag()
    neg = sim.masked_fill(torch.eye(len(q), dtype=torch.bool, device=q.device), float("-inf"))
    semi = neg.masked_fill(neg >= pos[:, None], float("-inf")).max(1).values
    hardest = torch.where(torch.isinf(semi), neg.max(1).values, semi)
    return F.relu(hardest - pos + margin).mean()


def supcon(z, labels, tau: float = 0.1):
    sim = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    has = pos.sum(1) > 0
    return -(logp.masked_fill(~pos, 0).sum(1)[has] / pos.sum(1)[has]).mean()


def load_pairs(split: str, n: int, seed: int = 0, tasks=("information", "friendly", "reasoning", "math", "code")):
    out = []
    for t in tasks:
        p = PROCESSED_DIR / split / f"chat_{t}.jsonl"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                m = r.get("messages", [])
                if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
                    out.append((m[0]["content"][:300], m[1]["content"][:300], t))
    random.Random(seed).shuffle(out)
    return out[:n]


@torch.no_grad()
def evaluate(enc: SemanticEncoder, pairs, k=(1, 5)) -> dict:
    enc.eval()
    q = torch.cat([enc([a for a, _, _ in pairs[i:i + 64]]) for i in range(0, len(pairs), 64)])
    d = torch.cat([enc([b for _, b, _ in pairs[i:i + 64]]) for i in range(0, len(pairs), 64)])
    sim = q @ d.T
    ranks = (sim > sim.diag()[:, None]).sum(1) + 1
    res = {f"recall@{x}": round(float((ranks <= x).float().mean()), 4) for x in k}
    res["mrr"] = round(float((1.0 / ranks.float()).mean()), 4)
    res["alignment"] = round(float((q - d).pow(2).sum(-1).mean()), 4)
    res["uniformity"] = round(float(torch.log(torch.exp(-2 * torch.cdist(q, q).pow(2)).mean())), 4)
    res["n"] = len(pairs)
    return res


def train_contrastive(enc: SemanticEncoder, train_pairs, steps: int = 500, batch: int = 32, lr: float = 1e-3,
                      loss: str = "infonce", train_backbone: bool = False, log=print, seed: int = 0) -> dict:
    rng = random.Random(seed)
    for p in enc.model.parameters():
        p.requires_grad_(train_backbone)
    params = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    labels_map = {}
    enc.train()
    for step in range(steps):
        b = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(batch)]
        q, p = enc([x[0] for x in b]), enc([x[1] for x in b])
        if loss == "infonce":
            l = 0.5 * (info_nce(q, p) + info_nce(p, q))
        elif loss == "triplet":
            l = triplet_semi_hard(q, p)
        elif loss == "supcon":
            lab = torch.tensor([labels_map.setdefault(x[2], len(labels_map)) for x in b], device=q.device)
            l = supcon(torch.cat([q, p]), torch.cat([lab, lab])) + 0.5 * info_nce(q, p)
        else:
            raise ValueError(loss)
        opt.zero_grad()
        l.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            log(f"contrastive {step + 1}/{steps} {loss} {float(l):.4f}")
    return {"final_loss": float(l)}
