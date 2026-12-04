"""Gradient-conflict mitigation for multi-objective training (RL + language anchor + alignment terms).

When objectives share parameters, their gradients can point in opposing directions (negative cosine); summing them
lets one objective undo the other (e.g. RL reward climbing while general language ability regresses).
  pcgrad   (Yu et al. 2020, "Gradient Surgery for Multi-Task Learning"): for each pair with g_i . g_j < 0, project
           g_i onto the normal plane of g_j; random order per step.
  cagrad   (Liu et al. 2021): move from the average gradient g0 towards the direction that maximises the WORST
           per-objective improvement inside a ball of radius c*|g0|. Two-objective closed form search over the
           simplex (grid) - adequate for the 2-4 objectives used here.
  sum      plain sum (baseline, also used when only one objective is active).
`ConflictMonitor` records per-step cosine similarities and conflict rates so a run can report whether mitigation
was needed at all (it is a no-op when gradients do not conflict).
"""
from __future__ import annotations

import itertools
import random

import torch


def flat_grads(loss: torch.Tensor, params: list[torch.nn.Parameter], retain_graph: bool = True) -> torch.Tensor:
    gs = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).float() for g, p in zip(gs, params)])


def cosine_matrix(grads: dict[str, torch.Tensor]) -> dict[str, float]:
    out = {}
    for a, b in itertools.combinations(grads, 2):
        na, nb = grads[a].norm(), grads[b].norm()
        out[f"{a}|{b}"] = float(grads[a].dot(grads[b]) / (na * nb).clamp(min=1e-20))
    return out


def pcgrad(grads: dict[str, torch.Tensor], rng: random.Random | None = None) -> torch.Tensor:
    rng = rng or random.Random(0)
    names = list(grads)
    total = torch.zeros_like(next(iter(grads.values())))
    for n in names:
        g = grads[n].clone()
        others = [m for m in names if m != n]
        rng.shuffle(others)
        for m in others:
            h = grads[m]
            dot = g.dot(h)
            if dot < 0:
                g = g - dot / h.dot(h).clamp(min=1e-20) * h
        total += g
    return total


def cagrad(grads: dict[str, torch.Tensor], c: float = 0.4, grid: int = 21) -> torch.Tensor:
    G = torch.stack(list(grads.values()))                     # (K, P)
    K = G.shape[0]
    g0 = G.mean(0)
    if K == 1:
        return G[0]
    GG = G @ G.T
    g0n = g0.norm().clamp(min=1e-20)
    best_w, best_v = None, None
    # weights on the simplex (grid for K<=3, else random Dirichlet samples)
    if K <= 3:
        pts = [w for w in itertools.product(range(grid), repeat=K) if sum(w) == grid - 1]
        cands = [torch.tensor(w, dtype=G.dtype, device=G.device) / (grid - 1) for w in pts]
    else:
        gen = torch.Generator().manual_seed(0)
        cands = [torch.distributions.Dirichlet(torch.ones(K)).sample().to(G.device, G.dtype) for _ in range(256)]
        del gen
    for w in cands:                                           # minimise  w.G g0 + c|g0| |G^T w|
        gw_norm = (w @ GG @ w).clamp(min=0).sqrt()
        v = (w @ (G @ g0)) + c * g0n * gw_norm
        if best_v is None or v < best_v:
            best_v, best_w = v, w
    gw = best_w @ G
    d = g0 + c * g0n * gw / gw.norm().clamp(min=1e-20)
    return d / (1 + c) * K                                    # rescale to the magnitude of a SUM of gradients


def combine(grads: dict[str, torch.Tensor], method: str = "pcgrad", rng: random.Random | None = None) -> torch.Tensor:
    if len(grads) == 1 or method == "sum":
        return torch.stack(list(grads.values())).sum(0)
    if method == "pcgrad":
        return pcgrad(grads, rng)
    if method == "cagrad":
        return cagrad(grads)
    raise ValueError(f"unknown gradient combination {method!r} (sum | pcgrad | cagrad)")


def assign(params: list[torch.nn.Parameter], flat: torch.Tensor) -> None:
    off = 0
    for p in params:
        k = p.numel()
        p.grad = flat[off:off + k].view_as(p).to(p.dtype).clone()
        off += k


class ConflictMonitor:
    def __init__(self):
        self.history: list[dict[str, float]] = []

    def record(self, grads: dict[str, torch.Tensor]) -> dict[str, float]:
        cos = cosine_matrix(grads)
        self.history.append(cos)
        return cos

    def summary(self) -> dict:
        if not self.history:
            return {}
        keys = self.history[0].keys()
        return {k: {"mean_cos": round(sum(h[k] for h in self.history) / len(self.history), 4),
                    "conflict_rate": round(sum(h[k] < 0 for h in self.history) / len(self.history), 3)}
                for k in keys}
