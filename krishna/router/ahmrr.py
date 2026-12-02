"""AHMRR - Adaptive Hybrid Memory, Retrieval and Reasoning (proposed controller).

For a query q, every execution strategy a is a subset of components
    {memory, rag, web, math, code}   (2^5 = 32 strategies, searched exhaustively)
and gets the score
    J(a|q) = λ1·Q(a,q) + λ2·R(a,q) − λ3·L(a) − λ4·C(a)
  Q  expected quality gain = Σ_task p(task|q) · benefit[task][component]   (+ flags)
  R  evidence relevance    = retrieval confidence, memory relevance, recency need
  L  expected latency      = Σ running-average MEASURED latency (tools run sequentially), normalised
  C  compute cost          = static cost per component (scaled up when VRAM is scarce)
                             + context-overflow penalty when the chosen components together
                             exceed the prompt's context budget (the non-additive term: RAG
                             and web compete for the same tokens, so the best subset is not
                             simply "every individually useful component")
Components with no benefit, unavailable tools, or repeated verification
failures are pruned. The argmax strategy is executed and logged.

Status for your paper: this is a HYPOTHESIS. `benefit` is a hand-set prior;
`calibrate()` fits λ on dev-set ablation results. Its value must be shown
against baselines B0..B7 (see `friendlm research ablation`).
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field

COMPONENTS = ("memory", "rag", "web", "math", "code")

# Prior: how much each component is expected to help each task (0..1).
BENEFIT = {
    "friendly":    {"memory": 0.6, "rag": 0.05, "web": 0.0, "math": 0.0, "code": 0.0},
    "information": {"memory": 0.1, "rag": 0.7, "web": 0.45, "math": 0.0, "code": 0.0},
    "reasoning":   {"memory": 0.1, "rag": 0.25, "web": 0.1, "math": 0.35, "code": 0.15},
    "math":        {"memory": 0.0, "rag": 0.1, "web": 0.0, "math": 0.95, "code": 0.1},
    "code":        {"memory": 0.15, "rag": 0.25, "web": 0.1, "math": 0.0, "code": 0.7},
    "dsa":         {"memory": 0.05, "rag": 0.3, "web": 0.05, "math": 0.05, "code": 0.8},
}
COST = {"memory": 0.05, "rag": 0.15, "web": 0.35, "math": 0.1, "code": 0.4}     # relative compute
DEFAULT_LAT_MS = {"memory": 5, "rag": 30, "web": 2500, "math": 60, "code": 1500}
CONTEXT_TOKENS = {"memory": 40, "rag": 220, "web": 300, "math": 40, "code": 0}   # prompt space each one uses


@dataclass
class Decision:
    components: tuple[str, ...]
    score: float
    breakdown: dict
    alternatives: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return "+".join(("lm",) + self.components) if self.components else "lm"


class AHMRRController:
    def __init__(self, lambdas=(1.0, 0.6, 0.25, 0.2), min_gain: float = 0.12, context_budget: int = 400):
        self.lam = list(lambdas)
        self.min_gain = min_gain
        self.context_budget = context_budget
        self.lat_ms = dict(DEFAULT_LAT_MS)       # updated online with measured latencies (EMA)
        self.failures: dict[str, int] = {c: 0 for c in COMPONENTS}

    # ------------------------------------------------------------ online statistics
    def observe_latency(self, component: str, ms: float, alpha: float = 0.3):
        self.lat_ms[component] = (1 - alpha) * self.lat_ms[component] + alpha * ms

    def observe_verification(self, component: str, ok: bool):
        self.failures[component] = 0 if ok else self.failures[component] + 1

    # ------------------------------------------------------------ decision
    def decide(self, probs: dict[str, float], flags: dict[str, bool], available: dict[str, bool],
               retrieval_conf: float = 0.0, memory_rel: float = 0.0, vram_free_frac: float = 1.0,
               force: tuple[str, ...] | None = None) -> Decision:
        if force is not None:                                   # used by ablation baselines
            comps = tuple(c for c in force if available.get(c, False))
            return Decision(comps, float("nan"), {"forced": True})
        z = sum(probs.values()) or 1.0
        p = {t: v / z for t, v in probs.items()}
        gain = {c: sum(p[t] * BENEFIT[t][c] for t in p) for c in COMPONENTS}
        # expected gain = prior benefit x probability the evidence is actually relevant
        gain["rag"] *= 0.2 + 0.8 * retrieval_conf
        gain["memory"] *= 0.3 + 0.7 * min(1.0, memory_rel)
        if not flags.get("math_expr", True):
            gain["math"] *= 0.3            # no expression or math keyword -> the symbolic tool can't help
        if not flags.get("write_code"):
            gain["code"] *= 0.3            # verification only matters when code is being written
        if flags.get("recency") or flags.get("explicit_search"):
            gain["web"] += 0.5
        if flags.get("memory"):
            gain["memory"] += 0.5
        # R: evidence relevance - only components that bring evidence have it (no double counting)
        rel = {"memory": memory_rel, "rag": retrieval_conf,
               "web": 0.8 if flags.get("recency") or flags.get("explicit_search") else 0.2 * (1 - retrieval_conf),
               "math": 0.0, "code": 0.0}
        for c in COMPONENTS:                                    # repeated failures -> distrust the tool
            gain[c] *= 0.5 ** min(3, self.failures[c])
        lat_norm = {c: math.log1p(self.lat_ms[c]) / math.log1p(5000) for c in COMPONENTS}
        cost = {c: COST[c] / max(0.2, vram_free_frac) for c in COMPONENTS}
        cand = [c for c in COMPONENTS if available.get(c, False) and gain[c] >= self.min_gain]
        best, scored = None, []
        for r in range(len(cand) + 1):
            for subset in itertools.combinations(cand, r):
                Q = sum(gain[c] for c in subset)
                R = sum(rel[c] for c in subset)
                L = sum(lat_norm[c] for c in subset)                  # tools run sequentially
                ctx = sum(CONTEXT_TOKENS[c] for c in subset)
                C = sum(cost[c] for c in subset) + 2.0 * max(0, ctx - self.context_budget) / self.context_budget
                J = self.lam[0] * Q + self.lam[1] * R - self.lam[2] * L - self.lam[3] * C
                scored.append((J, subset, {"Q": Q, "R": R, "L": L, "C": C}))
                if best is None or J > best[0]:
                    best = (J, subset, {"Q": Q, "R": R, "L": L, "C": C})
        scored.sort(key=lambda s: -s[0])
        return Decision(best[1], round(best[0], 4),
                        {**{k: round(v, 4) for k, v in best[2].items()}, "gain": {k: round(v, 3) for k, v in gain.items()}},
                        [("+".join(s) or "lm", round(j, 3)) for j, s, _ in scored[:4]])

    # ------------------------------------------------------------ calibration
    def calibrate(self, ablation_jsonl: str, latency_weight: float = 0.1) -> tuple[list[float], float]:
        """Grid-search λ to maximise mean(correct) - latency_weight * mean(latency_s) on a dev
        set produced by `research ablation --save-dev` (records: probs, flags, per-strategy outcomes)."""
        recs = [json.loads(l) for l in open(ablation_jsonl, encoding="utf-8")]
        grid = [0.25, 0.5, 1.0, 1.5]
        best = (-1e9, self.lam)
        for lam in itertools.product(grid, grid, [0.1, 0.25, 0.5], [0.1, 0.2, 0.4]):
            self.lam = list(lam)
            tot = 0.0
            for r in recs:
                d = self.decide(r["probs"], r["flags"], {c: True for c in COMPONENTS},
                                r.get("retrieval_conf", 0), r.get("memory_rel", 0))
                o = r["outcomes"].get(d.name) or r["outcomes"].get("lm", {"correct": 0, "latency_s": 0})
                tot += o["correct"] - latency_weight * o["latency_s"]
            if tot / max(1, len(recs)) > best[0]:
                best = (tot / max(1, len(recs)), list(lam))
        self.lam = best[1]
        return best[1], best[0]
