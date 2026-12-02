"""Intent router: predicts a probability for each task (multi-label).

RuleRouter     regex/keyword features - works from day one, used as a baseline
LearnedRouter  tiny neural classifier trained FROM SCRATCH on our own data
               (EmbeddingBag over our BPE tokens -> MLP -> 6 sigmoid outputs)
Router         combines both; mode is switchable for ablations
               ("rule" | "learned" | "hybrid").
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import CKPT_DIR, TASKS
from krishna.identity import is_identity_query

ROUTER_PATH = CKPT_DIR / "router.pt"

RULES = {
    "math": r"\b(solve|integra\w*|derivativ\w*|differentiat\w*|equations?|matri(?:x|ces)|determinant|eigen\w*|"
            r"probabilit\w*|limit of|"
            r"multiplied by|divided by|plus|minus|squared|cubed|square root|"
            r"taylor|maclaurin|series of|laplace|gradient of|partial derivative|gcd|hcf|lcm|eigenvectors?|"
            r"roots of|summation|sum of \S+ (?:for|from)|prime factori[sz]ation|is \d+ (?:a )?prime|\d+ mod \d+|"
            r"calculate|compute|evaluate|simplify|factori[sz]e|percent|sqrt|log\(|sin\(|cos\(|mean of|median)\b|"
            r"[0-9]\s*[\^*/+\-=]\s*[0-9x(]|\bd/dx\b|∫",
    "dsa": r"\b(array|linked list|stack|queue|tree|graph|heap|hash ?(map|table)|recursion|dynamic programming|"
           r"\bdp\b|greedy|backtrack|bfs|dfs|dijkstra|binary search|sort(ing)?|complexity|big ?o|leetcode|avl|trie)\b",
    "code": r"\b(code|program|function|python|java\b|c\+\+|cpp|javascript|bug|error|compile|implement|script|"
            r"class|api|debug|syntax)\b|```",
    "information": r"\b(what is|what are|who is|who was|explain|define|tell me about|history of|how does|why do|"
                   r"latest|news|current|today|recent|research|paper|according to)\b",
    "reasoning": r"\b(why|prove|logic|deduce|if .* then|puzzle|riddle|reason|compare|which is better|step by step)\b",
    "friendly": r"\b(hi|hey|hello|bro|buddy|dude|how are you|sup|good (morning|night)|thanks|lol|haha|bored|sad|"
                r"happy|feel|feeling|stressed|tired|excited|namaste|ela unnavu|kaise ho)\b",
}
RECENCY = r"\b(latest|news|today|tonight|yesterday|this (week|month|year)|current(ly)?|recent(ly)?|now|20(2[5-9]|3\d)|" \
          r"price of|weather|score|who won|stock|release date|update)\b"
MEMORY = r"\b(remember|my name|who am i|about me|my project|last time|previous(ly)?|earlier you|told you)\b"
# exact conversation recall: answered from the stored transcript, never reconstructed by the model
RECALL = (r"(?i)\b(previous|last|earlier|prior|before)\b.{0,25}\b(chat|message|question|conversation|query|"
          r"messages|questions|said|asked|say|ask|talk(?:ed)?)\b|\bwhat did (i|we) (just )?(say|ask|talk about)\b|"
          r"\b(repeat|recall) (my|our|the) (last|previous|earlier)\b|\bchat history\b")
BARE_EXPR = r"^\s*[-+(]*\s*\d[\d\s.+\-*/^()%!]*[+\-*/^%!][\d\s.+\-*/^()%!]*\s*[=?]?\s*$"


class RuleRouter:
    def predict(self, q: str) -> dict[str, float]:
        ql = q.lower()
        hits = {t: len(re.findall(p, ql)) for t, p in RULES.items()}
        if re.fullmatch(BARE_EXPR, ql):              # '2+2', '10*5': pure expression -> math, nothing else
            return {t: (0.95 if t == "math" else 0.02) for t in RULES}
        if is_identity_query(ql) or re.search(RECALL, ql):   # 'what is your name' is chat, not information
            hits["information"] = 0
            hits["friendly"] += 2
        probs = {t: min(0.95, 0.15 + 0.35 * n) if n else 0.05 for t, n in hits.items()}
        if max(hits.values()) == 0:
            probs["friendly"] = 0.7          # default: chat
        return probs

    @staticmethod
    def flags(q: str) -> dict[str, bool]:
        return {"recency": bool(re.search(RECENCY, q, re.I)), "memory": bool(re.search(MEMORY, q, re.I)),
                "explicit_search": bool(re.search(r"(?i)\b(search|google|look up|browse|web)\b", q)),
                "math_expr": bool(re.search(RULES["math"], q, re.I)),
                "write_code": bool(re.search(r"(?i)\b(write|implement|code|program|function|fix|debug)\b|```", q)),
                "recall": bool(re.search(RECALL, q)), "identity": is_identity_query(q),
                "bare_expr": bool(re.fullmatch(BARE_EXPR, q))}


class LearnedRouter(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, n_tasks: int = len(TASKS)):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim, n_tasks))

    def forward(self, flat_ids, offsets):
        return self.mlp(self.emb(flat_ids, offsets))

    def predict_ids(self, ids: list[int]) -> dict[str, float]:
        self.eval()
        with torch.no_grad():
            p = torch.sigmoid(self(torch.tensor(ids or [0]), torch.tensor([0])))[0]
        return {t: float(p[i]) for i, t in enumerate(TASKS)}


def _batch(tok, texts):
    ids = [tok.encode(t)[:128] or [0] for t in texts]
    offs = torch.tensor([0] + [len(x) for x in ids[:-1]]).cumsum(0)
    return torch.tensor([i for x in ids for i in x]), offs


def train_router(tok, examples: list[tuple[str, str]], epochs: int = 5, lr: float = 2e-3, bs: int = 64,
                 log=print) -> tuple[LearnedRouter, float]:
    """examples: (user text, task). Returns model and held-out accuracy (top-1)."""
    rnd = random.Random(0)
    rnd.shuffle(examples)
    n_dev = max(1, len(examples) // 10)
    dev, train = examples[:n_dev], examples[n_dev:]
    counts = {t: sum(1 for _, y in train if y == t) for t in TASKS}
    pos_weight = torch.tensor([max(1.0, (len(train) - counts[t]) / max(1, counts[t])) ** 0.5 for t in TASKS])
    model = LearnedRouter(tok.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        rnd.shuffle(train)
        tot = 0.0
        for i in range(0, len(train), bs):
            b = train[i:i + bs]
            x, o = _batch(tok, [t for t, _ in b])
            y = torch.zeros(len(b), len(TASKS))
            for j, (_, task) in enumerate(b):
                y[j, TASKS.index(task)] = 1
            loss = F.binary_cross_entropy_with_logits(model(x, o), y, pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        acc = router_accuracy(model, tok, dev)
        log(f"router epoch {ep + 1}/{epochs} loss {tot / max(1, len(train)):.4f} dev acc {acc:.3f}")
    ROUTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vocab": tok.vocab_size, "state": model.state_dict()}, ROUTER_PATH)
    return model, acc


def router_accuracy(model, tok, data) -> float:
    if not data:
        return float("nan")
    model.eval()
    with torch.no_grad():
        x, o = _batch(tok, [t for t, _ in data])
        pred = model(x, o).argmax(-1)
    return float(sum(TASKS[p] == y for p, (_, y) in zip(pred.tolist(), data)) / len(data))


class Router:
    def __init__(self, tok=None, mode: str = "hybrid", path: Path = ROUTER_PATH):
        self.rule, self.tok, self.learned = RuleRouter(), tok, None
        if tok is not None and Path(path).exists():
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if ck["vocab"] == tok.vocab_size:
                self.learned = LearnedRouter(tok.vocab_size)
                self.learned.load_state_dict(ck["state"])
        self.mode = mode if (self.learned or mode == "rule") else "rule"

    def route(self, q: str) -> tuple[dict[str, float], dict[str, bool]]:
        r = self.rule.predict(q)
        if self.mode == "rule" or self.learned is None:
            probs = r
        else:
            l = self.learned.predict_ids(self.tok.encode(q))
            probs = l if self.mode == "learned" else {t: 0.5 * r[t] + 0.5 * l[t] for t in TASKS}
        flags = self.rule.flags(q)
        if flags["bare_expr"]:                       # deterministic override: never let a weak learned
            probs = r                                # router send '2+2' anywhere but math
        elif self.mode != "rule" and self.learned is not None and self._no_task_evidence(q, r):
            # 'soap' -> code, 'yes' -> information, 'no' -> reasoning: the learned router learned that
            # short fragments are code docstrings / extractive answers / True-False labels, and its
            # sigmoid outputs are miscalibrated (p=1.00 for 'soap' -> code), so its confidence cannot
            # be used as a gate. Short input with no task keyword is treated as conversation.
            probs = {t: (0.7 if t == "friendly" else min(0.3, probs[t])) for t in TASKS}
        return probs, flags

    SHORT_WORDS = 4

    def _no_task_evidence(self, q: str, rule_probs: dict) -> bool:
        no_rule_hit = all(rule_probs[t] <= 0.05 for t in TASKS if t != "friendly")
        return no_rule_hit and len(q.split()) <= self.SHORT_WORDS
