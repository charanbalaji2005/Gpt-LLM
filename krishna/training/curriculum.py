"""Adaptive curriculum scheduler for verifiable-task RL (difficulty + domain selection).

State per domain: a difficulty LEVEL (1..max_level) and a window of recent rewards at that level.
  * promote   when the windowed mean reward >= `promote_at`  (task too easy -> little learning signal)
  * demote    when the windowed mean reward <= `demote_at`   (task too hard -> GRPO advantages are all ~0)
  The window is cleared on every level change, so a decision always uses rewards from the current level only,
  and `min_samples` rewards are required before any decision.
Domain sampling: learning-progress (LP) weighting, as in teacher-student curriculum learning
(Matiisen et al. 2017; Portelas et al. 2020): LP = |mean(recent half) - mean(older half)| of the window, so
domains where the reward is CHANGING are sampled more; `explore` of the mass stays uniform so no domain starves.
GRPO-specific: a group whose rewards are all equal produces zero advantage, so a domain whose mean is near 0 or 1
contributes nothing - that is exactly what promote/demote removes.
Everything is deterministic given the seed; `state()` / `load_state()` round-trip into checkpoint metadata.
"""
from __future__ import annotations

import random
from collections import deque


class CurriculumScheduler:
    def __init__(self, domains: list[str], start_level: int = 1, max_level: int = 5, window: int = 32,
                 min_samples: int = 16, promote_at: float = 0.8, demote_at: float = 0.15, explore: float = 0.2,
                 seed: int = 0):
        if not domains:
            raise ValueError("curriculum needs at least one domain")
        self.domains = list(domains)
        self.max_level, self.window, self.min_samples = max_level, window, min_samples
        self.promote_at, self.demote_at, self.explore = promote_at, demote_at, explore
        self.level = {d: max(1, min(start_level, max_level)) for d in self.domains}
        self.recent = {d: deque(maxlen=window) for d in self.domains}
        self.events: list[dict] = []
        self.step = 0
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------ sampling
    def learning_progress(self, d: str) -> float:
        r = list(self.recent[d])
        if len(r) < 4:
            return 1.0                                   # unknown -> treat as promising
        h = len(r) // 2
        return abs(sum(r[h:]) / (len(r) - h) - sum(r[:h]) / h)

    def weights(self) -> dict[str, float]:
        lp = {d: self.learning_progress(d) + 1e-3 for d in self.domains}
        z = sum(lp.values())
        u = 1.0 / len(self.domains)
        return {d: self.explore * u + (1 - self.explore) * lp[d] / z for d in self.domains}

    def sample(self, n: int) -> list[tuple[str, int]]:
        w = self.weights()
        ds = self._rng.choices(self.domains, weights=[w[d] for d in self.domains], k=n)
        return [(d, self.level[d]) for d in ds]

    # ------------------------------------------------------------------ feedback
    def update(self, domain: str, level: int, reward: float) -> str | None:
        """Record one reward. Rewards for a level that is no longer current are ignored. Returns
        'promote'/'demote' when the level changed."""
        self.step += 1
        if domain not in self.level or level != self.level[domain]:
            return None
        q = self.recent[domain]
        q.append(float(reward))
        if len(q) < self.min_samples:
            return None
        m = sum(q) / len(q)
        change = None
        if m >= self.promote_at and self.level[domain] < self.max_level:
            self.level[domain] += 1
            change = "promote"
        elif m <= self.demote_at and self.level[domain] > 1:
            self.level[domain] -= 1
            change = "demote"
        if change:
            self.events.append({"step": self.step, "domain": domain, "event": change, "mean": round(m, 3),
                                "new_level": self.level[domain]})
            q.clear()
        return change

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {"level": dict(self.level), "recent": {d: list(q) for d, q in self.recent.items()},
                "events": self.events[-200:], "step": self.step}

    def load_state(self, s: dict) -> None:
        for d, lv in s.get("level", {}).items():
            if d in self.level:
                self.level[d] = int(lv)
        for d, r in s.get("recent", {}).items():
            if d in self.recent:
                self.recent[d].clear()
                self.recent[d].extend(r)
        self.events = list(s.get("events", []))
        self.step = int(s.get("step", 0))
