"""Optional visual processing (spec 39). Randomly initialised; kept OUT of the language-only baseline.

  read_image       pure-Python PNG (8-bit, non-interlaced, gray/RGB/RGBA, all 5 filters) and binary PPM/PGM
                   decoder -> float tensor (3, H, W); no Pillow dependency
  PatchEmbed/ViT   patch embedding + small Transformer encoder (CLS token, learned positions)
  CNNEncoder       small conv net alternative
  VisualProjector  image features -> k visual prefix tokens in the language model's d_model space
  clip_loss        symmetric image-text InfoNCE for image-text alignment (text side: SemanticEncoder or any)
  multimodal_logits run the LM on [visual prefix ; text] and return text-position logits (captioning / VQA /
                   OCR-style training uses the normal next-token loss on these logits)
No dataset of captioned images is bundled: training needs a JSONL of {"image": path, "text": ...}.
Pretrained vision weights are NOT used; an explicitly labelled pretrained configuration would be a separate option.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def read_png(path: Path) -> torch.Tensor:
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w = 8, b"", None
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if depth != 8 or inter != 0 or ctype not in (0, 2, 6):
                raise ValueError("only 8-bit non-interlaced gray/RGB/RGBA PNG supported")
            ch = {0: 1, 2: 3, 6: 4}[ctype]
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = w * ch
    out = bytearray(h * stride)
    prev = bytearray(stride)
    i = 0
    for y in range(h):
        f = raw[i]
        line = bytearray(raw[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                line[x] = (line[x] + _paeth(a, b, c)) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    t = torch.frombuffer(bytes(out), dtype=torch.uint8).reshape(h, w, ch).permute(2, 0, 1).float() / 255
    if ch == 1:
        t = t.repeat(3, 1, 1)
    return t[:3]


def read_pnm(path: Path) -> torch.Tensor:
    data = Path(path).read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos)
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    magic, w, h, mx = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    ch = 3 if magic == b"P6" else 1
    px = torch.frombuffer(data[pos + 1:pos + 1 + w * h * ch], dtype=torch.uint8).reshape(h, w, ch)
    t = px.permute(2, 0, 1).float() / mx
    return t.repeat(3, 1, 1) if ch == 1 else t


def read_image(path: Path, size: int = 64) -> torch.Tensor:
    p = Path(path)
    t = read_png(p) if p.suffix.lower() == ".png" else read_pnm(p)
    return F.interpolate(t[None], size=(size, size), mode="bilinear", align_corners=False)[0]


class PatchEmbed(nn.Module):
    def __init__(self, img: int = 64, patch: int = 8, d: int = 128):
        super().__init__()
        self.proj = nn.Conv2d(3, d, patch, patch)
        self.n = (img // patch) ** 2

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class ViTEncoder(nn.Module):
    def __init__(self, img: int = 64, patch: int = 8, d: int = 128, layers: int = 4, heads: int = 4):
        super().__init__()
        self.patch = PatchEmbed(img, patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, self.patch.n + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        t = self.patch(x)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.norm(self.enc(t))                         # (B, 1 + patches, d); [:, 0] = image embedding


class CNNEncoder(nn.Module):
    def __init__(self, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(64, d, 3, 2, 1), nn.GELU())

    def forward(self, x):
        f = self.net(x).flatten(2).transpose(1, 2)            # (B, cells, d)
        return torch.cat([f.mean(1, keepdim=True), f], 1)


class VisualProjector(nn.Module):
    def __init__(self, d_vis: int, d_model: int, k: int = 8):
        super().__init__()
        self.k = k
        self.q = nn.Parameter(torch.randn(k, d_vis) * 0.02)
        self.attn = nn.MultiheadAttention(d_vis, 4, batch_first=True)
        self.out = nn.Linear(d_vis, d_model)

    def forward(self, feats):
        q = self.q.unsqueeze(0).expand(len(feats), -1, -1)
        return self.out(self.attn(q, feats, feats)[0])        # (B, k, d_model) visual prefix tokens


def clip_loss(img_emb, txt_emb, tau: float = 0.07):
    i, t = F.normalize(img_emb, dim=-1), F.normalize(txt_emb, dim=-1)
    logits = i @ t.T / tau
    y = torch.arange(len(i), device=i.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def multimodal_logits(model, visual_tokens: torch.Tensor, idx: torch.Tensor):
    """[visual prefix ; text] through the language backbone; returns logits for the text positions only."""
    x = torch.cat([visual_tokens.to(model.backbone.tok_emb.weight.dtype), model.backbone.embed(idx)], 1)
    h, _ = model.backbone.run_blocks(x)
    return model.backbone.lm_head(h[:, visual_tokens.shape[1]:])
