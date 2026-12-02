"""Model export (spec 47): SafeTensors, TorchScript, ONNX, experimental GGUF, plus a manifest with fingerprints.

Honest compatibility notes, also written into the manifest:
  * SafeTensors / PyTorch: full fidelity (all modules).
  * TorchScript / ONNX: the plain forward pass without KV cache, memory state or brain conditioning (fixed input
    length; dynamic axes for batch/sequence in ONNX). ONNX needs the `onnx` package.
  * GGUF: a valid GGUF v3 container with FriendLM tensors and metadata (architecture "friendlm"). llama.cpp has
    no "friendlm" architecture, so standard GGUF runtimes will NOT run it without implementing the architecture.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _PlainForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        return self.model(idx)["logits"]


def export_torchscript(model, path: Path, seq: int = 32) -> Path:
    model = model.eval().cpu()
    ex = torch.randint(0, model.cfg.vocab_size, (1, seq))
    with torch.no_grad():
        ts = torch.jit.trace(_PlainForward(model), ex, check_trace=False)
    ts.save(str(path))
    return path


def export_onnx(model, path: Path, seq: int = 32, opset: int = 17) -> Path:
    try:
        import onnx  # noqa: F401
    except ImportError as e:
        raise RuntimeError("ONNX export needs the `onnx` package (pip install onnx)") from e
    model = model.eval().cpu()
    ex = torch.randint(0, model.cfg.vocab_size, (1, seq))
    torch.onnx.export(_PlainForward(model), (ex,), str(path), input_names=["input_ids"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                      opset_version=opset)
    return path


# ---------------------------------------------------------------- GGUF v3 writer (minimal, spec-conformant)
_GGUF_T = {"u32": 4, "i32": 5, "f32": 6, "bool": 7, "str": 8, "arr": 9, "u64": 10}


def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    out = _gstr(key)
    if isinstance(value, bool):
        return out + struct.pack("<I", _GGUF_T["bool"]) + struct.pack("<?", value)
    if isinstance(value, int):
        return out + struct.pack("<I", _GGUF_T["u32"]) + struct.pack("<I", value)
    if isinstance(value, float):
        return out + struct.pack("<I", _GGUF_T["f32"]) + struct.pack("<f", value)
    if isinstance(value, str):
        return out + struct.pack("<I", _GGUF_T["str"]) + _gstr(value)
    if isinstance(value, list):                                 # array of strings
        body = struct.pack("<I", _GGUF_T["str"]) + struct.pack("<Q", len(value)) + b"".join(_gstr(v) for v in value)
        return out + struct.pack("<I", _GGUF_T["arr"]) + body
    raise TypeError(type(value))


def export_gguf(model, path: Path, tokenizer=None, dtype: str = "f16", align: int = 32) -> Path:
    sd = {k: v for k, v in model.state_dict().items() if v.dim() > 0}
    seen, tensors = set(), []
    for k, v in sd.items():                                     # tied weights stored once
        key = v.data_ptr()
        if key in seen:
            continue
        seen.add(key)
        arr = v.detach().cpu().float().numpy()
        arr = arr.astype(np.float16 if dtype == "f16" else np.float32)
        tensors.append((k, arr))
    meta = {"general.architecture": "friendlm", "general.name": model.cfg.name, "general.alignment": align,
            "friendlm.config": json.dumps(model.cfg.to_dict()),
            "friendlm.note": "custom architecture; standard GGUF runtimes cannot execute it"}
    if tokenizer is not None:
        meta["tokenizer.ggml.model"] = "friendlm-bpe"
        meta["tokenizer.ggml.tokens"] = [tokenizer.tok.id_to_token(i) or "" for i in range(tokenizer.vocab_size)]
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    kvs = b"".join(_kv(k, v) for k, v in meta.items())
    infos, offset, blobs = b"", 0, []
    ttype = 1 if dtype == "f16" else 0
    for name, arr in tensors:
        dims = list(reversed(arr.shape))                        # GGUF lists dimensions fastest-first
        infos += _gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", ttype) + struct.pack("<Q", offset)
        data = arr.tobytes()
        pad = (-len(data)) % align
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head = header + kvs + infos
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    return path


def read_gguf_header(path: Path) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        version, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
    return {"magic": magic, "version": version, "tensors": n_t, "kv": n_kv}


def write_manifest(out_dir: Path, model, files: list[Path], tokenizer_fp: str | None, notes: dict) -> Path:
    m = {"config": model.cfg.to_dict(), "params": model.num_params(), "tokenizer_fingerprint": tokenizer_fp,
         "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files if p.exists()},
         "compatibility": notes}
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return path
