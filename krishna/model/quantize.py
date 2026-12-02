"""Weight-only quantisation for inference (spec 46) and its measured quality cost.

QuantLinear stores weights as symmetric per-group integers (group of `group` input columns):
  INT8  one int8 per weight
  INT4  two 4-bit values packed per uint8 byte (real 2x saving over INT8), values in [-8, 7]
Forward dequantises to the activation dtype and calls F.linear (portable, no custom kernels: memory saving, not
speed). The tied LM head / embedding stays in full precision. `compare` reports held-out loss, KL and top-1 agreement
against the unquantised model so the quality cost is measured, never assumed.
`dynamic_int8` uses PyTorch's built-in CPU dynamic quantisation (int8 matmuls on CPU).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantLinear(nn.Module):
    def __init__(self, lin: nn.Linear, bits: int = 8, group: int = 64):
        super().__init__()
        assert bits in (4, 8)
        self.bits, self.in_f, self.out_f = bits, lin.in_features, lin.out_features
        self.group = group if lin.in_features % group == 0 else lin.in_features
        w = lin.weight.detach().float().reshape(self.out_f, self.in_f // self.group, self.group)
        qmax = 127 if bits == 8 else 7
        scale = (w.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scale), -qmax - (1 if bits == 4 else 0), qmax).to(torch.int8)
        self.register_buffer("scale", scale.squeeze(-1).to(torch.float16))
        if bits == 8:
            self.register_buffer("qweight", q.reshape(self.out_f, self.in_f))
        else:
            u = (q.reshape(self.out_f, -1).to(torch.int16) + 8).to(torch.uint8)       # 0..15
            self.register_buffer("qweight", (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().clone(), requires_grad=False)

    def dequant(self, dtype=torch.float32) -> torch.Tensor:
        if self.bits == 8:
            q = self.qweight.float()
        else:
            lo = (self.qweight & 0x0F).to(torch.int16) - 8
            hi = (self.qweight >> 4).to(torch.int16) - 8
            q = torch.stack([lo, hi], -1).reshape(self.out_f, self.in_f).float()
        w = q.reshape(self.out_f, self.in_f // self.group, self.group) * self.scale.float().unsqueeze(-1)
        return w.reshape(self.out_f, self.in_f).to(dtype)

    def forward(self, x):
        return F.linear(x, self.dequant(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def quantize_model(model: nn.Module, bits: int = 8, group: int = 64, skip=("lm_head",)) -> nn.Module:
    q = copy.deepcopy(model).eval()
    for name, mod in list(q.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                setattr(mod, cname, QuantLinear(child, bits, group))
    return q


def dynamic_int8(model: nn.Module) -> nn.Module:
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def weight_bytes(model: nn.Module) -> int:
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen or t.dim() == 0:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def compare(ref: nn.Module, q: nn.Module, batches: list[torch.Tensor]) -> dict:
    kl, agree, n, lr, lq = 0.0, 0.0, 0, 0.0, 0.0
    for x in batches:
        a = ref(x[:, :-1])["logits"].float()
        b = q(x[:, :-1])["logits"].float()
        pa, pb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kl += float((pa.exp() * (pa - pb)).sum(-1).mean())
        agree += float((a.argmax(-1) == b.argmax(-1)).float().mean())
        lr += float(F.cross_entropy(a.reshape(-1, a.size(-1)), x[:, 1:].reshape(-1)))
        lq += float(F.cross_entropy(b.reshape(-1, b.size(-1)), x[:, 1:].reshape(-1)))
        n += 1
    n = max(1, n)
    return {"kl_nats": round(kl / n, 6), "top1_agreement": round(agree / n, 4), "loss_ref": round(lr / n, 4),
            "loss_quant": round(lq / n, 4), "loss_delta": round((lq - lr) / n, 4),
            "bytes_ref": weight_bytes(ref), "bytes_quant": weight_bytes(q)}
