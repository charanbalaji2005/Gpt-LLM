"""Conceptual Learning Engine (spec 8).

ConceptModule on top of any text representation h (FriendLM backbone pooled state, or a small encoder in tests):
  * concept classification  multi-label heads for category (hierarchical: fine -> coarse) and attributes
  * concept bottleneck      properties are predicted ONLY from the predicted concept probabilities
                            (Koh et al. 2020), so the decision is explainable in terms of concepts
  * concept embeddings      E_cat, E_attr; composition c(a, k) = MLP([E_attr[a]; E_cat[k]]) aligned with h by a
                            contrastive loss -> concept similarity and composition of unseen pairs
  * hierarchy consistency   P(coarse) must cover P(fine) (is-a), enforced by a hinge penalty
ConceptWorld generates a SYNTHETIC concept dataset with explicit supervision (category tree, colour, size,
habitat, properties derived by rules). HELDOUT_PAIRS (attribute, category) never appear in training: accuracy
on them measures compositional generalisation to unseen combinations of known concepts.
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

TREE = {"animal": ["dog", "cat", "eagle", "salmon", "frog"], "vehicle": ["car", "truck", "boat", "plane", "bicycle"],
        "plant": ["oak", "rose", "cactus", "fern", "tulip"]}
FINE = [f for fs in TREE.values() for f in fs]
COARSE = list(TREE)
PARENT = {f: c for c, fs in TREE.items() for f in fs}
COLOURS = ["red", "green", "blue", "yellow", "black", "white"]
SIZES = ["tiny", "small", "large", "huge"]
HABITATS = ["city", "forest", "sea", "desert", "sky"]
ATTRS = COLOURS + SIZES + HABITATS
PROPS = ["alive", "can_move", "needs_water", "metal", "flies"]
HELDOUT_PAIRS = {("red", "salmon"), ("blue", "truck"), ("green", "eagle"), ("yellow", "fern")}
_RULE = {"alive": lambda f: PARENT[f] in ("animal", "plant"), "can_move": lambda f: PARENT[f] != "plant",
         "needs_water": lambda f: PARENT[f] in ("animal", "plant"), "metal": lambda f: PARENT[f] == "vehicle",
         "flies": lambda f: f in ("eagle", "plane")}


def make_example(r: random.Random, heldout: bool = False) -> dict:
    while True:
        f, col = r.choice(FINE), r.choice(COLOURS)
        if ((col, f) in HELDOUT_PAIRS) == heldout:
            break
    size, hab = r.choice(SIZES), r.choice(HABITATS)
    text = r.choice(["I saw a {s} {c} {f} near the {h}.", "There is a {c} {f} in the {h}, and it is {s}.",
                     "A {s} {f}, {c} in colour, was spotted in the {h}."]).format(s=size, c=col, f=f, h=hab)
    attrs = torch.zeros(len(ATTRS))
    for a in (col, size, hab):
        attrs[ATTRS.index(a)] = 1
    return {"text": text, "fine": FINE.index(f), "coarse": COARSE.index(PARENT[f]), "attrs": attrs,
            "props": torch.tensor([float(_RULE[p](f)) for p in PROPS]), "pair": (col, f)}


class ConceptModule(nn.Module):
    def __init__(self, d: int, d_concept: int = 64):
        super().__init__()
        self.fine = nn.Linear(d, len(FINE))
        self.coarse = nn.Linear(d, len(COARSE))
        self.attr = nn.Linear(d, len(ATTRS))
        n_c = len(FINE) + len(COARSE) + len(ATTRS)
        self.bottleneck_to_props = nn.Sequential(nn.Linear(n_c, 64), nn.ReLU(), nn.Linear(64, len(PROPS)))
        self.E_cat = nn.Embedding(len(FINE), d_concept)
        self.E_attr = nn.Embedding(len(ATTRS), d_concept)
        self.compose = nn.Sequential(nn.Linear(2 * d_concept, d_concept), nn.Tanh(), nn.Linear(d_concept, d_concept))
        self.h_proj = nn.Linear(d, d_concept)

    def forward(self, h):
        fine, coarse, attr = self.fine(h), self.coarse(h), self.attr(h)
        concepts = torch.cat([torch.softmax(fine, -1), torch.softmax(coarse, -1), torch.sigmoid(attr)], -1)
        return {"fine": fine, "coarse": coarse, "attr": attr, "concepts": concepts,
                "props": self.bottleneck_to_props(concepts)}

    def composed(self, attr_idx, cat_idx):
        return self.compose(torch.cat([self.E_attr(attr_idx), self.E_cat(cat_idx)], -1))

    def loss(self, out, batch, h):
        fine_to_coarse = torch.tensor([COARSE.index(PARENT[f]) for f in FINE], device=h.device)
        l_fine = F.cross_entropy(out["fine"], batch["fine"])
        l_coarse = F.cross_entropy(out["coarse"], batch["coarse"])
        l_attr = F.binary_cross_entropy_with_logits(out["attr"], batch["attrs"])
        l_prop = F.binary_cross_entropy_with_logits(out["props"], batch["props"])
        pf, pc = torch.softmax(out["fine"], -1), torch.softmax(out["coarse"], -1)
        implied = torch.zeros_like(pc).index_add(1, fine_to_coarse, pf)
        l_hier = F.relu(implied - pc).sum(-1).mean()            # P(coarse) >= sum P(fine children)
        col = torch.stack([batch["attrs"][:, :len(COLOURS)].argmax(-1)])[0]
        z = F.normalize(self.composed(col, batch["fine"]), dim=-1)
        q = F.normalize(self.h_proj(h), dim=-1)
        logits = q @ z.T / 0.1
        l_comp = F.cross_entropy(logits, torch.arange(len(q), device=h.device))
        return l_fine + l_coarse + l_attr + l_prop + 0.1 * l_hier + 0.5 * l_comp, \
            {"fine": float(l_fine), "attr": float(l_attr), "props": float(l_prop), "hier": float(l_hier),
             "compose": float(l_comp)}


class BagEncoder(nn.Module):
    """Tiny word-bag text encoder (used when no FriendLM backbone is supplied, e.g. in tests)."""

    def __init__(self, vocab: list[str], d: int = 64):
        super().__init__()
        self.idx = {w: i + 1 for i, w in enumerate(vocab)}
        self.emb = nn.EmbeddingBag(len(vocab) + 1, d, mode="mean")

    def forward(self, texts: list[str]):
        ids, offs = [], [0]
        for t in texts:
            w = [self.idx.get(x, 0) for x in t.lower().replace(",", " ").replace(".", " ").split()] or [0]
            ids += w
            offs.append(offs[-1] + len(w))
        return self.emb(torch.tensor(ids), torch.tensor(offs[:-1]))


def collate(exs: list[dict]) -> dict:
    return {"text": [e["text"] for e in exs], "fine": torch.tensor([e["fine"] for e in exs]),
            "coarse": torch.tensor([e["coarse"] for e in exs]), "attrs": torch.stack([e["attrs"] for e in exs]),
            "props": torch.stack([e["props"] for e in exs])}


def train_concepts(encode, d: int, steps: int = 400, batch: int = 32, lr: float = 3e-3, seed: int = 0,
                   extra_params=()):
    """encode(list[str]) -> (B, d) tensor. Returns the trained ConceptModule and its evaluation."""
    torch.manual_seed(seed)
    r = random.Random(seed)
    cm = ConceptModule(d)
    opt = torch.optim.Adam(list(cm.parameters()) + list(extra_params), lr=lr)
    for _ in range(steps):
        b = collate([make_example(r) for _ in range(batch)])
        h = encode(b["text"])
        loss, _ = cm.loss(cm(h), b, h)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return cm, evaluate_concepts(cm, encode, seed + 1)


@torch.no_grad()
def evaluate_concepts(cm: ConceptModule, encode, seed: int = 1, n: int = 300) -> dict:
    r = random.Random(seed)
    res = {}
    for name, held in (("seen_pairs", False), ("unseen_pairs", True)):
        b = collate([make_example(r, heldout=held) for _ in range(n)])
        out = cm(encode(b["text"]))
        res[name] = {"fine_acc": round(float((out["fine"].argmax(-1) == b["fine"]).float().mean()), 4),
                     "colour_acc": round(float((out["attr"][:, :len(COLOURS)].argmax(-1) ==
                                                b["attrs"][:, :len(COLOURS)].argmax(-1)).float().mean()), 4),
                     "prop_acc": round(float(((out["props"] > 0).float() == b["props"]).float().mean()), 4)}
    return res
