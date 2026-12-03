"""Inference weights in SafeTensors (no pickle): export, strict validated loading, inventory, reports.

Layout (HF-compatible names):
  single file   <dir>/model.safetensors
  sharded       <dir>/model-00001-of-00003.safetensors ... + <dir>/model.safetensors.index.json
  integrity     <dir>/model.integrity.json  (sha256 + size of every weights file; written by FriendLM tooling)

Every weights file carries string metadata (safetensors header):
  friendlm_format   "friendlm-weights/1"
  arch_version      ARCH_VERSION
  config            ModelConfig as JSON           config_hash   sha256 of the canonical config JSON (16 hex)
  tokenizer_fp      tokenizer.json fingerprint    dtype         fp32 | fp16 | bf16
  tied              JSON {alias: canonical}       module_status JSON {group: "trained" | "untrained"}
  user_metadata     JSON of caller metadata

Tied / shared tensors (FriendLM ties backbone.lm_head.weight to backbone.tok_emb.weight) are stored ONCE under the
canonical (first) name; loading re-ties them so they share storage again.

Loading never initialises a missing weight silently: missing tensors raise, unless the caller lists the module
prefixes that may start from initialisation (`allow_missing`), and those are reported back.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import torch

from krishna.config import ModelConfig

FORMAT = "friendlm-weights/1"
ARCH_VERSION = "friendlm-1"            # bump when a change to krishna/model makes old state dicts incompatible
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
_DTYPE_NAME = {v: k for k, v in DTYPES.items()}
INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


class WeightsError(ValueError):
    """Raised with every problem found (not just the first), so one run shows the full diagnosis."""

    def __init__(self, path, problems: list[str]):
        self.path, self.problems = str(path), list(problems)
        shown = "\n  - ".join(self.problems[:25])
        more = f"\n  ... and {len(self.problems) - 25} more" if len(self.problems) > 25 else ""
        super().__init__(f"invalid FriendLM weights at {path}:\n  - {shown}{more}")


# ---------------------------------------------------------------- small helpers
def config_hash(cfg: ModelConfig | dict) -> str:
    d = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj) -> None:
    _atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=False).encode("utf-8"))


def tie_groups(state_dict: dict[str, torch.Tensor]) -> dict[str, str]:
    """{alias: canonical} for entries that are the SAME tensor (same storage, offset, shape and stride).
    The canonical name is the first one in state-dict order."""
    seen: dict[tuple, str] = {}
    ties: dict[str, str] = {}
    for k, v in state_dict.items():
        if v.device.type == "meta" or v.numel() == 0:            # empty tensors all report data_ptr 0
            continue
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape), tuple(v.stride()), v.dtype)
        if key in seen:
            ties[k] = seen[key]
        else:
            seen[key] = k
    return ties


def _resolve_out(path: Path) -> tuple[Path, str]:
    path = Path(path)
    if path.suffix == ".safetensors":
        return path.parent, path.stem
    return path, "model"


# ---------------------------------------------------------------- module inventory
# Groups in display order. `prefixes` are matched against state-dict names (see classify()).
GROUPS = ["embeddings", "attention", "norms", "ffn", "task_adapters", "lm_head", "mtp_heads", "memory", "reasoning",
          "cognitive_heads", "emotion", "planner", "workspace", "ancf", "verifier", "hcce_memory_scorer",
          "semantic", "concepts", "world_model", "value_heads", "other"]
# Brain modules that exist in krishna/brain but are SEPARATE models (own checkpoints), never in FriendLM weights.
_SEPARATE = {"semantic": "krishna.brain.semantic.SemanticEncoder (separate model, own checkpoint)",
             "concepts": "krishna.brain.concepts.ConceptModule (separate model, own checkpoint)",
             "world_model": "krishna.brain.world_model.WorldModel (separate model, own checkpoint)",
             "value_heads": "no value-head module exists in the FriendLM architecture"}


def classify(name: str) -> str:
    p = name.split(".")
    if name.startswith(("backbone.tok_emb.", "backbone.task_emb.")):
        return "embeddings"
    if name.startswith("backbone.lm_head."):
        return "lm_head"
    if name == "backbone.norm.weight" or (p[0] == "backbone" and len(p) > 3 and p[3].endswith("norm")):
        return "norms"
    if p[0] == "backbone" and len(p) > 3 and p[1] == "blocks":
        return {"attn": "attention", "ffn": "ffn", "adapter": "task_adapters"}.get(p[3], "other")
    if p[0] == "mtp_heads":
        return "mtp_heads"
    if p[0] == "memory":
        return "memory"
    if p[0] == "reasoner":
        return "reasoning"
    if p[0] == "brain" and len(p) > 1:
        if name.startswith("brain.heads.heads.emotion.") or p[1] == "emo_table":
            return "emotion"
        return {"heads": "cognitive_heads", "planner": "planner", "workspace": "workspace", "u_proj": "workspace",
                "ancf": "ancf", "verifier": "verifier", "mem_scorer": "hcce_memory_scorer"}.get(p[1], "other")
    return "other"


def _observations(group: str, values: dict[str, torch.Tensor]) -> list[str]:
    """Facts read from the weights themselves (never a guess about training)."""
    obs = []
    for name, v in values.items():
        if classify(name) != group:
            continue
        if name.endswith(".alpha") and v.numel() == 1 and float(v) == 0.0:
            obs.append(f"{name} == 0.0: gated read is an exact identity (module has no effect on outputs)")
        if name.endswith(".trained") and v.numel() == 1:
            obs.append(f"{name} == {float(v):g} (training flag buffer set by krishna.brain.hcce)")
    return obs


def module_inventory(shapes: dict[str, tuple], ties: dict[str, str] | None = None,
                     module_status: dict[str, str] | None = None,
                     small_values: dict[str, torch.Tensor] | None = None) -> list[dict]:
    """shapes: {name: shape} of STORED tensors (aliases excluded). Trained flag comes only from `module_status`
    (checkpoint metadata) or from a `.trained` flag buffer stored in the weights; otherwise "unknown"."""
    ties, module_status, small_values = ties or {}, module_status or {}, small_values or {}
    acc = {g: {"group": g, "present": False, "tensors": 0, "params": 0, "names": []} for g in GROUPS}
    for name, shape in shapes.items():
        g = acc[classify(name)]
        g["present"] = True
        g["tensors"] += 1
        g["params"] += int(math.prod(shape)) if len(shape) else 1
        g["names"].append(name)
    for alias, canon in ties.items():
        g = acc[classify(alias)]
        g["present"] = True
        g.setdefault("tied_to", []).append(f"{alias} -> {canon} (shared storage, 0 extra params)")
    out = []
    for gname in GROUPS:
        g = acc[gname]
        if gname in _SEPARATE and not g["present"]:
            g["note"] = _SEPARATE[gname]
        if gname == "other" and not g["present"]:
            continue
        flag = module_status.get(gname)
        if flag in ("trained", "untrained"):
            g["trained"], g["trained_source"] = flag == "trained", "checkpoint metadata (module_status)"
        else:
            flags = [float(v) for n, v in small_values.items()
                     if classify(n) == gname and n.endswith(".trained") and v.numel() == 1]
            if flags:
                g["trained"], g["trained_source"] = all(f >= 0.5 for f in flags), "'.trained' flag buffer in weights"
            else:
                g["trained"], g["trained_source"] = ("unknown", "not recorded in checkpoint metadata") \
                    if g["present"] else (None, "absent")
        obs = _observations(gname, small_values)
        if obs:
            g["observations"] = obs
        g["n_names"] = len(g.pop("names"))
        out.append(g)
    return out


def enabled_modules(cfg: ModelConfig) -> list[str]:
    """Optional modules switched on in the configuration (architecture, not training status)."""
    mods = ["backbone"]
    if cfg.use_lstm_memory:
        mods.append(f"memory:{cfg.memory_type}/{cfg.memory_cell}")
    if cfg.reason_iters > 0:
        mods.append(f"reasoning:{cfg.reason_mode}x{cfg.reason_iters}")
    if cfg.mtp_depth > 1:
        mods.append(f"mtp:{cfg.mtp_depth}")
    if cfg.ffn_type == "moe":
        mods.append(f"moe:{cfg.moe_experts}e/top{cfg.moe_topk}")
    if cfg.ssm_every:
        mods.append(f"ssm:every{cfg.ssm_every}")
    if cfg.brain:
        mods += ["brain:cognitive_heads", "brain:planner", "brain:workspace", "brain:ancf", "brain:verifier",
                 "brain:hcce_memory_scorer"]
    return mods


# ---------------------------------------------------------------- export
def export_safetensors(model, path, dtype: str = "fp32", shard_size_mb: float | None = None,
                       metadata: dict | None = None, tokenizer_fp: str | None = None,
                       module_status: dict[str, str] | None = None) -> dict:
    """Write the model's inference weights. `path` is a directory (-> model.safetensors) or a *.safetensors file.
    dtype casts floating tensors only. shard_size_mb splits into HF-style shards + index when > 1 shard is needed.
    module_status: {group: "trained"|"untrained"}; groups present in the weights but missing here are recorded as
    "unknown" by the inventory. Returns a summary (files, sha256, tie map, bytes)."""
    from safetensors.torch import save as st_save

    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}, got {dtype!r}")
    for g, v in (module_status or {}).items():
        if v not in ("trained", "untrained"):
            raise ValueError(f"module_status[{g!r}] must be 'trained' or 'untrained', got {v!r}")
    out_dir, stem = _resolve_out(Path(path))
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    ties = tie_groups(sd)
    target = DTYPES[dtype]
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in ties:
            continue
        t = v.detach().to("cpu")
        if t.is_floating_point():
            t = t.to(target)
            if not torch.isfinite(t).all():
                raise WeightsError(path, [f"{k}: non-finite values after casting to {dtype} (overflow?)"])
        tensors[k] = t.contiguous().clone()
    cfg = model.cfg
    if tokenizer_fp is None:
        tokenizer_fp = (metadata or {}).get("tokenizer_fp")
    meta = {"friendlm_format": FORMAT, "arch_version": ARCH_VERSION, "format": "pt",
            "config": json.dumps(cfg.to_dict(), sort_keys=True), "config_hash": config_hash(cfg),
            "tokenizer_fp": tokenizer_fp or "", "dtype": dtype, "tied": json.dumps(ties, sort_keys=True),
            "module_status": json.dumps(module_status or {}, sort_keys=True),
            "user_metadata": json.dumps(metadata or {}, sort_keys=True, default=str)}

    # pack into shards (state-dict order, greedy by bytes)
    budget = None if not shard_size_mb else int(shard_size_mb * 1024 * 1024)
    shards: list[dict[str, torch.Tensor]] = [{}]
    used = 0
    for k, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        if budget and shards[-1] and used + nbytes > budget:
            shards.append({})
            used = 0
        shards[-1][k] = t
        used += nbytes
    n = len(shards)
    names = [f"{stem}.safetensors"] if n == 1 else [f"{stem}-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]

    # write every shard to a temp name first, then rename; the index (or single file) is the commit point
    tmps = []
    try:
        for name, shard in zip(names, shards):
            tmp = out_dir / f".{name}.{uuid.uuid4().hex[:8]}.tmp"
            data = st_save(shard, metadata=meta)
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            tmps.append((tmp, out_dir / name))
        for tmp, final in tmps:
            os.replace(tmp, final)
    finally:
        for tmp, _ in tmps:
            if tmp.exists():
                tmp.unlink()
    files = {name: {"sha256": sha256_file(out_dir / name), "bytes": (out_dir / name).stat().st_size} for name in names}
    index_path = out_dir / f"{stem}.safetensors.index.json"
    if n > 1:
        weight_map = {k: names[i] for i, shard in enumerate(shards) for k in shard}
        total = sum(t.numel() * t.element_size() for t in tensors.values())
        _atomic_write_json(index_path, {"metadata": {"total_size": total, **meta,
                                                     "shard_sha256": {k: v["sha256"] for k, v in files.items()}},
                                        "weight_map": weight_map})
    elif index_path.exists():
        index_path.unlink()                                       # stale index from an earlier sharded export
    # remove stale shards of an earlier export with a different shard count
    for old in out_dir.glob(f"{stem}-*-of-*.safetensors"):
        if old.name not in names:
            old.unlink()
    if n > 1 and (out_dir / f"{stem}.safetensors").exists():
        (out_dir / f"{stem}.safetensors").unlink()
    integrity = {"friendlm_format": FORMAT, "dtype": dtype, "config_hash": meta["config_hash"],
                 "tokenizer_fp": tokenizer_fp, "files": files}
    _atomic_write_json(out_dir / f"{stem}.integrity.json", integrity)
    return {"dir": str(out_dir), "files": files, "sharded": n > 1, "index": str(index_path) if n > 1 else None,
            "tied": ties, "dtype": dtype, "tensors": len(tensors), "config_hash": meta["config_hash"],
            "params": sum(t.numel() for t in tensors.values())}


# ---------------------------------------------------------------- reading
def resolve_weight_files(path) -> tuple[list[Path], Path | None, Path]:
    """(weight files, index path or None, directory). Accepts a dir, a .safetensors file or an index json."""
    path = Path(path)
    if path.is_dir():
        idx = path / INDEX_NAME
        if idx.exists():
            path = idx
        elif (path / SINGLE_NAME).exists():
            path = path / SINGLE_NAME
        else:
            cands = sorted(path.glob("*.safetensors.index.json")) or sorted(path.glob("*.safetensors"))
            if len(cands) != 1:
                raise WeightsError(path, [f"expected {SINGLE_NAME} or {INDEX_NAME} in the directory, "
                                          f"found {[c.name for c in cands] or 'no weights'}"])
            path = cands[0]
    if not path.exists():
        raise WeightsError(path, ["file does not exist"])
    if path.name.endswith(".index.json"):
        try:
            idx = json.loads(path.read_text(encoding="utf-8"))
            wm = idx["weight_map"]
        except (ValueError, KeyError, TypeError) as e:
            raise WeightsError(path, [f"unreadable shard index: {e}"]) from e
        names = sorted(set(wm.values()))
        for n in names:
            if Path(n).name != n:
                raise WeightsError(path, [f"index points outside its directory: {n!r}"])
        return [path.parent / n for n in names], path, path.parent
    return [path], None, path.parent


def _stem_of(files: list[Path], index: Path | None) -> str:
    if index is not None:
        return index.name[: -len(".safetensors.index.json")]
    return files[0].stem


def read_header(files: list[Path]) -> tuple[dict, dict[str, dict], list[str]]:
    """(metadata of the first file, {name: {shape, dtype, file}}, problems). Reads headers only."""
    from safetensors import safe_open
    problems, entries, meta0 = [], {}, None
    for f in files:
        if not f.exists():
            problems.append(f"missing weights file {f.name}")
            continue
        try:
            with safe_open(str(f), framework="pt") as h:
                meta = h.metadata() or {}
                if meta0 is None:
                    meta0 = meta
                elif meta.get("config_hash") != meta0.get("config_hash"):
                    problems.append(f"{f.name}: config_hash differs from the other shards")
                for k in h.keys():
                    sl = h.get_slice(k)
                    if k in entries:
                        problems.append(f"tensor {k} appears in two files ({entries[k]['file']}, {f.name})")
                    entries[k] = {"shape": tuple(sl.get_shape()), "dtype": str(sl.get_dtype()), "file": f.name}
        except Exception as e:                                    # header corrupt / truncated / not safetensors
            problems.append(f"{f.name}: corrupted or not a safetensors file ({type(e).__name__}: {e})")
    return meta0 or {}, entries, problems


def _verify_integrity(dir_: Path, stem: str, files: list[Path]) -> tuple[list[str], list[str]]:
    problems, warnings = [], []
    ip = dir_ / f"{stem}.integrity.json"
    if not ip.exists():
        warnings.append(f"no {ip.name}: file hashes not verified (weights not written by FriendLM tooling)")
        return problems, warnings
    try:
        rec = json.loads(ip.read_text(encoding="utf-8"))["files"]
    except (ValueError, KeyError) as e:
        return [f"{ip.name} unreadable: {e}"], warnings
    for f in files:
        r = rec.get(f.name)
        if r is None:
            problems.append(f"{f.name} not listed in {ip.name}")
        elif f.exists() and (f.stat().st_size != r["bytes"] or sha256_file(f) != r["sha256"]):
            problems.append(f"{f.name}: sha256/size mismatch with {ip.name} (file corrupted or modified)")
    return problems, warnings


def _meta_json(meta: dict, key: str, default):
    try:
        return json.loads(meta[key]) if meta.get(key) else default
    except ValueError:
        return default


def _sidecar_config(files: list[Path]) -> dict | None:
    """Weights written by FriendLM.save (best.safetensors) have the config in best.json next to them."""
    side = files[0].with_suffix(".json")
    if side.exists():
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def load_safetensors(path_or_dir, cfg: ModelConfig | None = None, device="cpu", strict: bool = True,
                     tokenizer_fp: str | None = None, allow_missing: tuple[str, ...] = (),
                     verify_hashes: bool = True, dtype: str | None = None):
    """Build a FriendLM and load validated weights. Returns (model, info).

    Checks (all collected, then raised together as WeightsError): file integrity hashes, header readability,
    architecture (config hash vs `cfg`), tokenizer fingerprint vs `tokenizer_fp`, missing / unexpected names,
    shapes, dtypes (vs the declared export dtype), non-finite values. Tied tensors are re-tied (shared storage).
    strict=False tolerates UNEXPECTED tensors (ignored, reported); missing tensors are only tolerated under the
    module prefixes in `allow_missing` (e.g. ("reasoner.",) when adding a module), reported in info["initialised"].
    dtype: cast the loaded model to fp32/fp16/bf16 (default: keep fp32 parameters)."""
    from safetensors import safe_open

    from krishna.model.friendlm import FriendLM

    files, index, dir_ = resolve_weight_files(path_or_dir)
    stem = _stem_of(files, index)
    problems, warnings = [], []
    if verify_hashes:
        p, w = _verify_integrity(dir_, stem, files)
        problems += p
        warnings += w
    meta, entries, p = read_header(files)
    problems += p
    if index is not None:
        wm = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for k, fname in wm.items():
            if k not in entries:
                problems.append(f"index lists {k} in {fname} but it is not in any shard")
            elif entries[k]["file"] != fname:
                problems.append(f"index places {k} in {fname} but it is in {entries[k]['file']}")
        for k in entries:
            if k not in wm:
                problems.append(f"{k} is in {entries[k]['file']} but missing from the index")
    if problems:
        raise WeightsError(path_or_dir, problems)

    stored_conf = _meta_json(meta, "config", None)
    if stored_conf is None:
        stored_conf = _sidecar_config(files)
        if stored_conf is not None:
            warnings.append("no FriendLM metadata in the safetensors header; config read from the sidecar .json")
    if cfg is None:
        if stored_conf is None:
            raise WeightsError(path_or_dir, ["no config in the weights metadata and none given: pass cfg="])
        conf = dict(stored_conf)
        conf.setdefault("memory_type", "gated_add")
        cfg = ModelConfig(**conf)
    elif stored_conf is not None and config_hash(stored_conf) != config_hash(cfg):
        diff = {k: (stored_conf.get(k), v) for k, v in cfg.to_dict().items() if stored_conf.get(k) != v}
        problems.append(f"architecture mismatch: config hash {config_hash(stored_conf)} in weights vs "
                        f"{config_hash(cfg)} requested; differing fields (weights, requested): {diff}")
    if meta.get("arch_version") and meta["arch_version"] != ARCH_VERSION:
        problems.append(f"arch_version {meta['arch_version']} != this code's {ARCH_VERSION}")
    stored_fp = meta.get("tokenizer_fp") or None
    if tokenizer_fp is not None:
        if stored_fp is None:
            (problems if strict else warnings).append(
                f"weights record no tokenizer fingerprint; cannot confirm tokenizer {tokenizer_fp}")
        elif stored_fp != tokenizer_fp:
            problems.append(f"tokenizer mismatch: weights were trained with tokenizer {stored_fp}, "
                            f"given tokenizer is {tokenizer_fp} (same vocab size does not mean same ids)")
    declared = meta.get("dtype")
    if declared and declared not in DTYPES:
        problems.append(f"unknown declared dtype {declared!r}")
    if problems:
        raise WeightsError(path_or_dir, problems)

    with torch.device("cpu"):
        model = FriendLM(cfg)
    msd = model.state_dict()
    model_ties = tie_groups(msd)
    canon_to_alias: dict[str, list[str]] = {}
    for a, c in model_ties.items():
        canon_to_alias.setdefault(c, []).append(a)
    expected = [k for k in msd if k not in model_ties]
    stored_ties = _meta_json(meta, "tied", {})
    # map stored names onto canonical names (a file may store a tie under its alias, e.g. safetensors.save_model)
    name_for: dict[str, str] = {}
    for k in entries:
        canon = model_ties.get(k, k)
        if canon in name_for:
            continue                                               # both members of a tie stored: first wins
        name_for[canon] = k
    missing = [k for k in expected if k not in name_for]
    allowed = [k for k in missing if allow_missing and k.startswith(tuple(allow_missing))]
    missing = [k for k in missing if k not in allowed]
    known = set(msd)
    unexpected = [k for k in entries if k not in known]
    if missing:
        problems.append(f"missing {len(missing)} tensors (never initialised silently): {missing[:10]}")
    if unexpected:
        (problems if strict else warnings).append(f"unexpected {len(unexpected)} tensors: {unexpected[:10]}")
    for k, sk in name_for.items():
        if k not in msd:
            continue
        want, got = tuple(msd[k].shape), entries[sk]["shape"]
        if want != got:
            problems.append(f"shape mismatch {sk}: weights {list(got)} vs model {list(want)}")
        if msd[k].is_floating_point():
            dt = entries[sk]["dtype"]
            if dt not in ("F32", "F16", "BF16", "F64"):
                problems.append(f"dtype mismatch {sk}: {dt} stored for a floating-point parameter")
            elif declared and dt != {"fp32": "F32", "fp16": "F16", "bf16": "BF16"}[declared]:
                problems.append(f"dtype mismatch {sk}: {dt} but the file declares {declared}")
    if problems:
        raise WeightsError(path_or_dir, problems)

    loaded: dict[str, torch.Tensor] = {}
    by_file: dict[str, list[tuple[str, str]]] = {}
    for k, sk in name_for.items():
        if k in msd:
            by_file.setdefault(entries[sk]["file"], []).append((k, sk))
    for fname, pairs in by_file.items():
        with safe_open(str(dir_ / fname), framework="pt", device="cpu") as h:
            for k, sk in pairs:
                try:
                    t = h.get_tensor(sk)
                except Exception as e:                              # truncated data region
                    problems.append(f"{sk}: cannot read tensor data ({type(e).__name__}: {e})")
                    continue
                if t.is_floating_point() and not torch.isfinite(t).all():
                    bad = int((~torch.isfinite(t)).sum())
                    problems.append(f"{sk}: {bad} non-finite values (NaN/Inf)")
                loaded[k] = t
    if problems:
        raise WeightsError(path_or_dir, problems)
    with torch.no_grad():
        for k, t in loaded.items():
            msd[k].copy_(t.to(msd[k].dtype))
    _retie(model, {**model_ties, **{a: c for a, c in stored_ties.items() if a in msd and c in msd}})
    for a, c in model_ties.items():
        if model.state_dict()[a].data_ptr() != model.state_dict()[c].data_ptr():
            raise WeightsError(path_or_dir, [f"tie {a} -> {c} could not be restored"])
    if dtype is not None:
        model = model.to(DTYPES[dtype])
    model = model.to(device).eval()
    info = {"config": cfg.to_dict(), "config_hash": config_hash(cfg), "tokenizer_fp": stored_fp,
            "dtype": declared, "files": [f.name for f in files], "tied": model_ties, "initialised": allowed,
            "warnings": warnings, "module_status": _meta_json(meta, "module_status", {}),
            "user_metadata": _meta_json(meta, "user_metadata", {}), "arch_version": meta.get("arch_version")}
    return model, info


def _retie(model, ties: dict[str, str]) -> None:
    """Make every alias parameter the SAME Parameter object as its canonical (restores shared storage)."""
    for alias, canon in ties.items():
        mod_a, _, attr_a = alias.rpartition(".")
        mod_c, _, attr_c = canon.rpartition(".")
        pa, pc = model.get_submodule(mod_a), model.get_submodule(mod_c)
        target = pc._parameters.get(attr_c)
        if target is not None and attr_a in pa._parameters:
            pa._parameters[attr_a] = target


# ---------------------------------------------------------------- reports
def weights_report(path) -> dict:
    """Header-level report for `friendlm model weights` / `friendlm model inspect` (reads no full tensor except
    scalar flag/gate values)."""
    from safetensors import safe_open
    files, index, dir_ = resolve_weight_files(path)
    meta, entries, problems = read_header(files)
    ties = _meta_json(meta, "tied", {})
    small: dict[str, torch.Tensor] = {}
    for k, e in entries.items():
        if k.endswith((".alpha", ".trained")) and math.prod(e["shape"] or (1,)) == 1 and not problems:
            with safe_open(str(dir_ / e["file"]), framework="pt") as h:
                small[k] = h.get_tensor(k).float()
    shapes = {k: e["shape"] for k, e in entries.items()}
    dtypes: dict[str, int] = {}
    for e in entries.values():
        dtypes[e["dtype"]] = dtypes.get(e["dtype"], 0) + 1
    conf = _meta_json(meta, "config", None) or _sidecar_config(files)
    return {"path": str(path), "format": meta.get("friendlm_format") or "plain safetensors",
            "arch_version": meta.get("arch_version"), "config_hash": meta.get("config_hash"),
            "config": conf, "tokenizer_fp": meta.get("tokenizer_fp") or None, "declared_dtype": meta.get("dtype"),
            "tensor_dtypes": dtypes, "files": [{"name": f.name, "bytes": f.stat().st_size if f.exists() else None}
                                               for f in files],
            "sharded": index is not None, "tensors": len(entries),
            "params": sum(int(math.prod(s)) if s else 1 for s in shapes.values()), "tied": ties,
            "module_status": _meta_json(meta, "module_status", {}),
            "user_metadata": _meta_json(meta, "user_metadata", {}),
            "inventory": module_inventory(shapes, ties, _meta_json(meta, "module_status", {}), small),
            "problems": problems}


def validate_model(path, tokenizer_path=None, cfg: ModelConfig | None = None, run_forward: bool = True) -> dict:
    """Full validation for `friendlm model validate`: strict load (hashes, names, shapes, dtypes, finiteness,
    architecture, tokenizer) plus one forward pass that must give finite logits. Never raises."""
    checks: list[dict[str, Any]] = []
    tok_fp = None
    if tokenizer_path is not None:
        from krishna.tokenizer.bpe import tokenizer_fingerprint
        tok_fp = tokenizer_fingerprint(Path(tokenizer_path))
        checks.append({"check": "tokenizer file", "ok": tok_fp is not None,
                       "detail": f"fingerprint {tok_fp}" if tok_fp else f"{tokenizer_path} not found"})
    try:
        model, info = load_safetensors(path, cfg=cfg, strict=True, tokenizer_fp=tok_fp)
    except WeightsError as e:
        checks.append({"check": "strict load", "ok": False, "detail": e.problems})
        return {"ok": False, "path": str(path), "checks": checks, "warnings": []}
    except Exception as e:                                      # unexpected failure: still a diagnosis
        checks.append({"check": "strict load", "ok": False, "detail": [f"{type(e).__name__}: {e}"]})
        return {"ok": False, "path": str(path), "checks": checks, "warnings": []}
    checks.append({"check": "strict load", "ok": True,
                   "detail": f"{len(info['files'])} file(s), dtype {info['dtype']}, config {info['config_hash']}"})
    if run_forward:
        try:
            n = min(8, model.cfg.max_seq_len)
            idx = torch.arange(n).remainder(model.cfg.vocab_size)[None]
            with torch.no_grad():
                logits = model(idx)["logits"]
            ok = bool(torch.isfinite(logits).all()) and tuple(logits.shape) == (1, n, model.cfg.vocab_size)
            checks.append({"check": "forward pass", "ok": ok, "detail": f"logits {list(logits.shape)}"})
        except Exception as e:
            checks.append({"check": "forward pass", "ok": False, "detail": f"{type(e).__name__}: {e}"})
    return {"ok": all(c["ok"] for c in checks), "path": str(path), "checks": checks, "warnings": info["warnings"],
            "config_hash": info["config_hash"], "tokenizer_fp": info["tokenizer_fp"]}
