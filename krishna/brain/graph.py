"""Neural knowledge graph (spec 9): triple store with provenance + GNN encoders + link prediction + multi-hop.

KnowledgeGraph   SQLite triples (subject, predicate, object, attrs, time, source, verified, confidence).
                 `verified=1` only for facts from a trusted source; model output is stored as a HYPOTHESIS
                 (verified=0) and is always reported as such.
extract_triples  deterministic pattern-based extraction ("X is a Y", "X has Y", "X is in Y", "X <rel> of Y");
                 every triple keeps the sentence it came from as provenance.
GCNLayer / GATLayer / RGCNLayer  plain-PyTorch message passing (no torch_geometric dependency).
KGModel          R-GCN (or GCN/GAT) entity encoder + DistMult scorer, trained for link prediction with
                 negative sampling; evaluated with filtered MRR / Hits@k on held-out triples.
multi_hop        BFS over verified triples up to k hops, returning paths with their provenance.
family_graph     synthetic CLUTRR-style family KG: held-out grandparent/aunt edges are only inferable by
                 composing parent/sibling edges (tests multi-hop reasoning, not memorisation).
"""
from __future__ import annotations

import random
import re
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = """CREATE TABLE IF NOT EXISTS kg(id INTEGER PRIMARY KEY, s TEXT, p TEXT, o TEXT, attrs TEXT, t REAL,
    source TEXT, verified INTEGER, confidence REAL, UNIQUE(s, p, o, source))"""


class KnowledgeGraph:
    def __init__(self, db: Path | str = ":memory:"):
        self.con = sqlite3.connect(str(db))
        self.con.execute(SCHEMA)

    def add(self, s: str, p: str, o: str, source: str, verified: bool, confidence: float = 1.0, attrs: str = "",
            t: float | None = None) -> None:
        self.con.execute("INSERT OR IGNORE INTO kg(s,p,o,attrs,t,source,verified,confidence) VALUES(?,?,?,?,?,?,?,?)",
                         (s.lower(), p.lower(), o.lower(), attrs, t or time.time(), source, int(verified), confidence))
        self.con.commit()

    def triples(self, verified_only: bool = False) -> list[tuple]:
        q = "SELECT s,p,o,source,verified,confidence FROM kg" + (" WHERE verified=1" if verified_only else "")
        return self.con.execute(q).fetchall()

    def neighbours(self, e: str, verified_only: bool = True):
        q = "SELECT s,p,o,source FROM kg WHERE (s=? OR o=?)" + (" AND verified=1" if verified_only else "")
        return self.con.execute(q, (e.lower(), e.lower())).fetchall()


_PATTERNS = [
    (re.compile(r"\b([A-Z][\w-]*(?: [A-Z][\w-]*)*) is an? ([a-z][\w -]*?)[.,]"), "is_a"),
    (re.compile(r"\b([A-Z][\w-]*(?: [A-Z][\w-]*)*) has an? ([a-z][\w -]*?)[.,]"), "has"),
    (re.compile(r"\b([A-Z][\w-]*(?: [A-Z][\w-]*)*) is (?:located )?in ([A-Z][\w-]*(?: [A-Z][\w-]*)*)"), "located_in"),
    (re.compile(r"\b([A-Z][\w-]*) is the (\w+) of ([A-Z][\w-]*)"), None),
]


def extract_triples(text: str) -> list[tuple[str, str, str, str]]:
    """-> [(s, p, o, provenance sentence)]. Deterministic; precision over recall."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        for rx, rel in _PATTERNS:
            for m in rx.finditer(sent + ("" if sent.endswith((".", ",")) else ".")):
                if rel is None:
                    out.append((m.group(1), m.group(2) + "_of", m.group(3), sent))
                else:
                    out.append((m.group(1), rel, m.group(2).strip(), sent))
    return out


# ---------------------------------------------------------------- GNN layers (dense adjacency, small graphs)
class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, edges, n_rel=None, rel=None):
        n = x.shape[0]
        A = torch.eye(n, device=x.device)
        A[edges[0], edges[1]] = 1.0
        A[edges[1], edges[0]] = 1.0
        deg = A.sum(1)
        Dm = deg.pow(-0.5)
        return self.lin((Dm[:, None] * A * Dm[None, :]) @ x)


class GATLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a = nn.Parameter(torch.randn(2 * d_out) * 0.1)

    def forward(self, x, edges, n_rel=None, rel=None):
        h = self.lin(x)
        n = h.shape[0]
        adj = torch.eye(n, dtype=torch.bool, device=x.device)
        adj[edges[0], edges[1]] = True
        adj[edges[1], edges[0]] = True
        d = h.shape[1]
        e = F.leaky_relu((h @ self.a[:d])[:, None] + (h @ self.a[d:])[None, :], 0.2)
        att = torch.softmax(e.masked_fill(~adj, float("-inf")), dim=1)
        return att @ h


class RGCNLayer(nn.Module):
    """Relational GCN (Schlichtkrull et al. 2018): h_i' = W_0 h_i + sum_r sum_{j in N_r(i)} W_r h_j / |N_r(i)|."""

    def __init__(self, d_in, d_out, n_rel: int):
        super().__init__()
        self.self_loop = nn.Linear(d_in, d_out)
        self.rel = nn.Parameter(torch.randn(2 * n_rel, d_in, d_out) * (1 / d_in ** 0.5))   # + inverse relations

    def forward(self, x, edges, n_rel, rel):
        out = self.self_loop(x)
        src = torch.cat([edges[0], edges[1]])
        dst = torch.cat([edges[1], edges[0]])
        r = torch.cat([rel, rel + n_rel])
        msg = torch.bmm(x[src].unsqueeze(1), self.rel[r]).squeeze(1)
        agg = torch.zeros_like(out).index_add(0, dst, msg)
        cnt = torch.zeros(x.shape[0], device=x.device).index_add(0, dst, torch.ones_like(dst, dtype=torch.float))
        return out + agg / cnt.clamp(min=1)[:, None]


class KGModel(nn.Module):
    def __init__(self, n_ent: int, n_rel: int, d: int = 64, layers: int = 2, kind: str = "rgcn"):
        super().__init__()
        self.n_rel = n_rel
        self.ent = nn.Embedding(n_ent, d)
        L = {"rgcn": lambda: RGCNLayer(d, d, n_rel), "gcn": lambda: GCNLayer(d, d), "gat": lambda: GATLayer(d, d)}[kind]
        self.layers = nn.ModuleList(L() for _ in range(layers))
        self.rel_diag = nn.Parameter(torch.randn(n_rel, d) * 0.1)      # DistMult relation vectors

    def encode(self, edges, rel):
        h = self.ent.weight
        for i, l in enumerate(self.layers):
            h = l(h, edges, self.n_rel, rel)
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return h

    def score(self, h, s, r, o):
        return (h[s] * self.rel_diag[r] * h[o]).sum(-1)


def train_link_prediction(triples: list[tuple[int, int, int]], n_ent: int, n_rel: int, epochs: int = 200,
                          d: int = 64, kind: str = "rgcn", neg: int = 8, lr: float = 1e-2, seed: int = 0) -> KGModel:
    torch.manual_seed(seed)
    m = KGModel(n_ent, n_rel, d, kind=kind)
    T = torch.tensor(triples)
    edges, rel = T[:, [0, 2]].T.contiguous(), T[:, 1]
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        h = m.encode(edges, rel)
        pos = m.score(h, T[:, 0], T[:, 1], T[:, 2])
        corrupt = torch.randint(0, n_ent, (len(T), neg))
        negs = m.score(h, T[:, 0, None].expand(-1, neg), T[:, 1, None].expand(-1, neg), corrupt)
        loss = F.softplus(-pos).mean() + F.softplus(negs).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.train_edges, m.train_rel = edges, rel
    return m


@torch.no_grad()
def link_prediction_metrics(m: KGModel, test: list[tuple[int, int, int]], known: set[tuple[int, int, int]],
                            n_ent: int) -> dict:
    """Filtered ranking of the true object among all entities (other known true triples are excluded)."""
    h = m.encode(m.train_edges, m.train_rel)
    rr, hits1, hits3 = [], 0, 0
    for s, r, o in test:
        sc = m.score(h, torch.full((n_ent,), s), torch.full((n_ent,), r), torch.arange(n_ent))
        for o2 in range(n_ent):
            if o2 != o and (s, r, o2) in known:
                sc[o2] = float("-inf")
        rank = 1 + int((sc > sc[o]).sum())
        rr.append(1 / rank)
        hits1 += rank == 1
        hits3 += rank <= 3
    n = max(1, len(test))
    return {"mrr": round(sum(rr) / n, 4), "hits@1": round(hits1 / n, 4), "hits@3": round(hits3 / n, 4), "n": len(test)}


def multi_hop(kg: KnowledgeGraph, start: str, goal: str, max_hops: int = 3) -> list[list[tuple]]:
    """All shortest verified paths start -> goal (<= max_hops), each edge with its provenance."""
    start, goal = start.lower(), goal.lower()
    q, best, paths = deque([(start, [])]), None, []
    seen = {start: 0}
    while q:
        node, path = q.popleft()
        if best is not None and len(path) > best:
            break
        if node == goal and path:
            best = len(path)
            paths.append(path)
            continue
        if len(path) >= max_hops:
            continue
        for s, p, o, src in kg.neighbours(node):
            nxt = o if s == node else s
            if seen.get(nxt, 99) >= len(path) + 1:
                seen[nxt] = len(path) + 1
                q.append((nxt, path + [(s, p, o, src)]))
    return paths


def family_graph(n_families: int = 20, seed: int = 0, test_frac: float = 0.3):
    """CLUTRR-style: parent_of / sibling_of observed everywhere; grandparent_of observed in 70% of families and
    HELD OUT in the other 30% (inferable only by composing parent_of edges of families never seen with it)."""
    r = random.Random(seed)
    rels = ["parent_of", "sibling_of", "grandparent_of"]
    ents, train, test = [], [], []

    def new():
        ents.append(f"p{len(ents)}")
        return len(ents) - 1
    for f in range(n_families):
        held = r.random() < test_frac
        g = new()
        parents = [new() for _ in range(2)]
        for p in parents:
            train.append((g, 0, p))
            kids = [new() for _ in range(r.randint(1, 3))]
            for k in kids:
                train.append((p, 0, k))
                (test if held else train).append((g, 2, k))
            for a, b in zip(kids, kids[1:]):
                train.append((a, 1, b))
        train.append((parents[0], 1, parents[1]))
    return ents, rels, train, test
