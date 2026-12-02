"""Configurable optimisers (spec 43): AdamW (default), Lion, Adafactor, SGD; layer-wise LR decay; EMA weights.

Selected through TrainConfig.extra: {"optimizer": "adamw|lion|adafactor|sgd", "layer_decay": 0.8, "ema": 0.999}.
None of these is assumed to beat AdamW: compare with `friendlm train pretrain --set ...` runs of equal budget.
Optimizer-state memory per parameter (fp32): AdamW 8 B, Lion 4 B, Adafactor ~O(rows+cols) per matrix, SGD-momentum 4 B.
"""
from __future__ import annotations

import copy
import re

import torch


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023): update = sign(beta1*m + (1-beta1)*g); m = beta2*m + (1-beta2)*g. Use ~3-10x smaller
    LR and larger weight decay than AdamW."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                upd = (m * b1 + p.grad * (1 - b1)).sign_()
                p.add_(upd, alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def _layer_id(name: str, n_layers: int) -> int:
    m = re.search(r"blocks\.(\d+)\.", name)
    if m:
        return int(m.group(1)) + 1
    if "tok_emb" in name or "task_emb" in name:
        return 0
    return n_layers + 1                                           # head, norm, memory, brain modules


def param_groups(model, weight_decay: float, layer_decay: float = 1.0) -> list[dict]:
    """No decay on norms/biases/embeddings; optional layer-wise LR decay (top layers lr x1, lower layers smaller)."""
    n_layers = getattr(getattr(model, "cfg", None), "n_layers", 0)
    groups: dict[tuple, dict] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = weight_decay if (p.dim() >= 2 and "emb" not in n) else 0.0
        lid = _layer_id(n, n_layers)
        scale = layer_decay ** (n_layers + 1 - lid) if layer_decay != 1.0 else 1.0
        key = (wd, round(scale, 6))
        g = groups.setdefault(key, {"params": [], "weight_decay": wd, "lr_scale": scale})
        g["params"].append(p)
    return list(groups.values())


def build_optimizer(model, name: str, lr: float, weight_decay: float, device, layer_decay: float = 1.0):
    groups = param_groups(model, weight_decay, layer_decay)
    for g in groups:
        g["lr"] = lr * g["lr_scale"]
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda")
    if name == "lion":
        return Lion(groups, lr=lr, betas=(0.9, 0.99), weight_decay=weight_decay)
    if name == "adafactor":
        return torch.optim.Adafactor(groups, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


def optimizer_state_bytes(opt) -> int:
    return sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values() if torch.is_tensor(t))


class EMA:
    """Exponential moving average of weights (evaluation copy); never used for gradients."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)
