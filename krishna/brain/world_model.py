"""Lightweight neural world model + goal-oriented planning (spec 12, 15). Experimental, bounded environments only.

GridWorld       deterministic grid with walls, an agent and a goal; actions up/down/left/right; reward 1 at goal.
WorldModel      state encoder (grid -> latent), action embedding, GRU transition z' = GRU([z; a], z), heads that
                predict the next agent cell (classification over cells), reward and goal-reached; an ensemble of
                K transition heads gives an epistemic-uncertainty estimate (disagreement); a contrastive loss
                aligns predicted latents with encoded true next states.
plan()          goal-conditioned planning INSIDE the model: breadth-first search over imagined transitions to the
                goal (bounded depth/nodes), returning a plan and the predicted path.
GoalAgent       executes a plan in the REAL environment, tracks progress, compares observed vs predicted states,
                and REPLANS on mismatch (failure recovery); completion is verified by the real environment.
This is a small model of a toy world; it does not "understand the physical world".
"""
from __future__ import annotations

import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right


class GridWorld:
    def __init__(self, n: int = 6, wall_frac: float = 0.15, seed: int = 0):
        r = random.Random(seed)
        self.n = n
        cells = [(i, j) for i in range(n) for j in range(n)]
        self.walls = set(r.sample(cells, int(wall_frac * n * n)))
        free = [c for c in cells if c not in self.walls]
        self.start, self.goal = r.sample(free, 2)
        self.pos = self.start

    def reset(self):
        self.pos = self.start
        return self.obs()

    def step_from(self, pos, a):
        di, dj = ACTIONS[a]
        nxt = (pos[0] + di, pos[1] + dj)
        if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or nxt in self.walls:
            nxt = pos
        return nxt, float(nxt == self.goal)

    def step(self, a):
        self.pos, rew = self.step_from(self.pos, a)
        return self.obs(), rew, self.pos == self.goal

    def obs(self, pos=None) -> torch.Tensor:
        pos = pos or self.pos
        g = torch.zeros(3, self.n, self.n)
        for w in self.walls:
            g[0, w[0], w[1]] = 1
        g[1, pos[0], pos[1]] = 1
        g[2, self.goal[0], self.goal[1]] = 1
        return g

    def reachable(self) -> bool:
        return bfs_len(self, self.start) is not None


def bfs_len(env: GridWorld, start) -> int | None:
    q, seen = deque([(start, 0)]), {start}
    while q:
        p, d = q.popleft()
        if p == env.goal:
            return d
        for a in range(4):
            n, _ = env.step_from(p, a)
            if n not in seen:
                seen.add(n)
                q.append((n, d + 1))
    return None


class WorldModel(nn.Module):
    def __init__(self, n: int = 6, d: int = 128, ensemble: int = 3):
        super().__init__()
        self.n = n
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(3 * n * n, d), nn.ReLU(), nn.Linear(d, d))
        self.act = nn.Embedding(4, d)
        self.trans = nn.ModuleList(nn.GRUCell(2 * d, d) for _ in range(ensemble))
        self.pos_head = nn.Linear(d, n * n)
        self.rew_head = nn.Linear(d, 1)

    def step(self, z, a):
        zs = torch.stack([t(torch.cat([z, self.act(a)], -1), z) for t in self.trans])
        return zs.mean(0), zs.var(0).mean(-1)                     # prediction, epistemic disagreement

    def heads(self, z):
        return self.pos_head(z), self.rew_head(z).squeeze(-1)


def collect(n_envs: int = 200, steps: int = 20, n: int = 6, seed: int = 0):
    r = random.Random(seed)
    data = []
    for e in range(n_envs):
        env = GridWorld(n, seed=seed * 100_000 + e)
        env.reset()
        for _ in range(steps):
            a = r.randrange(4)
            o = env.obs()
            o2, rew, done = env.step(a)
            data.append((o, a, o2, env.pos[0] * n + env.pos[1], rew))
            if done:
                env.reset()
    return data


def train_world_model(data, n: int = 6, epochs: int = 15, batch: int = 128, lr: float = 2e-3, seed: int = 0):
    torch.manual_seed(seed)
    m = WorldModel(n)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    O = torch.stack([d[0] for d in data])
    A = torch.tensor([d[1] for d in data])
    O2 = torch.stack([d[2] for d in data])
    P = torch.tensor([d[3] for d in data])
    R = torch.tensor([d[4] for d in data])
    for _ in range(epochs):
        perm = torch.randperm(len(O))
        for i in range(0, len(O), batch):
            idx = perm[i:i + batch]
            z = m.enc(O[idx])
            z2, _ = m.step(z, A[idx])
            pl, rl = m.heads(z2)
            tgt = m.enc(O2[idx])
            con = F.cross_entropy(F.normalize(z2, dim=-1) @ F.normalize(tgt, dim=-1).T / 0.1,
                                  torch.arange(len(idx)))          # contrastive next-state alignment
            loss = F.cross_entropy(pl, P[idx]) + F.binary_cross_entropy_with_logits(rl, R[idx]) + 0.5 * con
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def rollout_accuracy(m: WorldModel, n_envs: int = 50, horizon: int = 5, n: int = 6, seed: int = 777) -> dict:
    """k-step OPEN-LOOP prediction on unseen maps: the model imagines `horizon` steps from one real observation."""
    r = random.Random(seed)
    correct = [0] * horizon
    unc = [0.0] * horizon
    for e in range(n_envs):
        env = GridWorld(n, seed=seed * 1000 + e)
        env.reset()
        z = m.enc(env.obs()[None])
        for k in range(horizon):
            a = r.randrange(4)
            env.step(a)
            z, u = m.step(z, torch.tensor([a]))
            pl, _ = m.heads(z)
            correct[k] += int(pl.argmax(-1).item() == env.pos[0] * n + env.pos[1])
            unc[k] += float(u)
    return {"step_acc": [round(c / n_envs, 3) for c in correct], "uncertainty": [round(u / n_envs, 5) for u in unc]}


@torch.no_grad()
def plan(m: WorldModel, env: GridWorld, start_obs: torch.Tensor, max_depth: int = 20, max_nodes: int = 4000):
    """BFS over IMAGINED transitions (predicted cells as node identity) to a predicted goal cell."""
    n = env.n
    goal_cell = env.goal[0] * n + env.goal[1]
    z0 = m.enc(start_obs[None])
    q = deque([(z0, [], int(m.heads(z0)[0].argmax()))])
    seen = {q[0][2]}
    nodes = 0
    while q and nodes < max_nodes:
        z, acts, cell = q.popleft()
        if cell == goal_cell:
            return acts
        if len(acts) >= max_depth:
            continue
        for a in range(4):
            z2, _ = m.step(z, torch.tensor([a]))
            c2 = int(m.heads(z2)[0].argmax())
            nodes += 1
            if c2 not in seen:
                seen.add(c2)
                q.append((z2, acts + [a], c2))
    return None


class GoalAgent:
    """Plan in the model, act in the real environment, verify progress, replan on mismatch (bounded)."""

    def __init__(self, model: WorldModel, max_replans: int = 5, max_steps: int = 60):
        self.m, self.max_replans, self.max_steps = model, max_replans, max_steps

    @torch.no_grad()
    def solve(self, env: GridWorld) -> dict:
        env.reset()
        steps = replans = mismatches = 0
        while steps < self.max_steps and replans <= self.max_replans:
            p = plan(self.m, env, env.obs())
            if not p:
                replans += 1
                break
            for a in p:
                z = self.m.enc(env.obs()[None])
                pred = int(self.m.heads(self.m.step(z, torch.tensor([a]))[0])[0].argmax())
                _, _, done = env.step(a)
                steps += 1
                if done:
                    return {"solved": True, "steps": steps, "replans": replans, "mismatches": mismatches,
                            "optimal": bfs_len(env, env.start)}
                if pred != env.pos[0] * env.n + env.pos[1]:   # observed state differs from prediction: replan
                    mismatches += 1
                    replans += 1
                    break
            else:
                replans += 1
        return {"solved": False, "steps": steps, "replans": replans, "mismatches": mismatches,
                "optimal": bfs_len(env, env.start)}
