"""Resumable TRAINING checkpoints (separate from distributable inference weights).

One version = one directory under a root:

  <root>/step-000001200/
      model.safetensors (+ model.integrity.json)   fp32 weights via krishna.release.weights (no pickle)
      optimizer.pt / scheduler.pt / scaler.pt      torch.save of plain containers + tensors only;
                                                   always read back with torch.load(weights_only=True)
      trainer_state.json                           step, tokens, RNG states (JSON/base64), fingerprints, configs,
                                                   experiment id, val metrics, enabled modules, arch version
      COMPLETE                                     written LAST: sha256 of every file. No marker = not a checkpoint

A version is assembled in <root>/.tmp-<name>-<id>/ and renamed into place, so a crash leaves only a temp dir that
every reader ignores. `recover_latest_complete` additionally re-verifies the hashes.

Legacy single-file .pt checkpoints (krishna.training.trainer.save_checkpoint) contain pickled Python objects; they
are loaded only through `load_legacy` / `convert_legacy`, which warn that this is for trusted local files only.
"""
from __future__ import annotations

import base64
import json
import os
import random
import shutil
import time
import uuid
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import torch

from krishna.release.weights import (ARCH_VERSION, WeightsError, config_hash, enabled_modules, export_safetensors,
                                     load_safetensors, sha256_file)

CKPT_FORMAT = "friendlm-train-ckpt/1"
COMPLETE = "COMPLETE"
STATE_FILE = "trainer_state.json"
_PREFIX = "step-"


class IncompleteCheckpointError(RuntimeError):
    pass


# ---------------------------------------------------------------- safe serialisation
_SAFE_SCALARS = (str, int, float, bool, type(None))


def _check_tensor_only(obj, where: str = "state") -> None:
    """Refuse anything torch.load(weights_only=True) could not read back (custom classes, functions...)."""
    if isinstance(obj, torch.Tensor) or isinstance(obj, _SAFE_SCALARS):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, _SAFE_SCALARS):
                raise TypeError(f"{where}: unsupported key type {type(k).__name__}")
            _check_tensor_only(v, f"{where}[{k!r}]")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_tensor_only(v, f"{where}[{i}]")
        return
    raise TypeError(f"{where}: {type(obj).__name__} is not allowed in a training checkpoint "
                    "(only dict/list/tuple/str/int/float/bool/None/Tensor)")


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.cpu().contiguous().numpy().tobytes()).decode("ascii")


def _unb64(s: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(base64.b64decode(s)), dtype=torch.uint8).clone()


def serialize_rng(py=None, np_state=None, torch_state=None, cuda_states=None) -> dict:
    """JSON-safe RNG snapshot. With no arguments, captures the current process state."""
    py = random.getstate() if py is None else py
    np_state = np.random.get_state() if np_state is None else np_state
    torch_state = torch.get_rng_state() if torch_state is None else torch_state
    if cuda_states is None and torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    return {"python": {"version": py[0], "state": list(py[1]), "gauss_next": py[2]},
            "numpy": {"kind": str(np_state[0]), "keys": [int(x) for x in np.asarray(np_state[1]).tolist()],
                      "pos": int(np_state[2]), "has_gauss": int(np_state[3]), "cached_gaussian": float(np_state[4])},
            "torch": _b64(torch_state), "cuda": [_b64(s) for s in cuda_states] if cuda_states else None}


def restore_rng(rng: dict) -> list[str]:
    """Restore a serialize_rng snapshot. Returns warnings (e.g. CUDA state saved but no GPU now)."""
    notes = []
    p = rng["python"]
    random.setstate((p["version"], tuple(p["state"]), p["gauss_next"]))
    n = rng["numpy"]
    np.random.set_state((n["kind"], np.asarray(n["keys"], dtype=np.uint32), n["pos"], n["has_gauss"],
                         n["cached_gaussian"]))
    torch.set_rng_state(_unb64(rng["torch"]))
    if rng.get("cuda"):
        if torch.cuda.is_available() and torch.cuda.device_count() == len(rng["cuda"]):
            torch.cuda.set_rng_state_all([_unb64(s) for s in rng["cuda"]])
        else:
            notes.append(f"CUDA RNG state for {len(rng['cuda'])} device(s) saved but "
                         f"{torch.cuda.device_count() if torch.cuda.is_available() else 0} available: not restored")
    return notes


def _state_dict_of(obj):
    if obj is None:
        return None
    return obj.state_dict() if hasattr(obj, "state_dict") else obj


def _torch_save_safe(obj, path: Path) -> None:
    _check_tensor_only(obj, path.name)
    torch.save(obj, path)


def _plain(obj):
    if is_dataclass(obj):
        return asdict(obj)
    return obj


# ---------------------------------------------------------------- save
def version_name(step: int) -> str:
    return f"{_PREFIX}{int(step):09d}"


def save_training_checkpoint(root, model, optimizer=None, scheduler=None, scaler=None, *, step: int,
                             tokens_consumed: int | None = None, train_config=None, dataset_fp: str | None = None,
                             tokenizer_fp: str | None = None, experiment_id: str | None = None,
                             val_metrics: dict | None = None, module_status: dict | None = None,
                             extra: dict | None = None, rng: dict | None = None, overwrite: bool = False,
                             keep_last: int | None = None, keep_best: str | None = None) -> Path:
    """Write one complete, resumable version under `root` and return its directory.
    optimizer/scheduler/scaler: objects with state_dict() or already-extracted state dicts.
    rng: a serialize_rng() snapshot (default: capture now). keep_last: prune older complete versions beyond this
    many (the best by `keep_best` metric, lower is better, is never pruned)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = version_name(step)
    final = root / name
    if (final / COMPLETE).exists() and not overwrite:
        raise FileExistsError(f"{final} already holds a complete checkpoint (pass overwrite=True)")
    tmp = root / f".tmp-{name}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        winfo = export_safetensors(model, tmp, dtype="fp32", tokenizer_fp=tokenizer_fp, module_status=module_status,
                                   metadata={"kind": "training_checkpoint", "step": int(step)})
        for fname, obj in (("optimizer.pt", optimizer), ("scheduler.pt", scheduler), ("scaler.pt", scaler)):
            sd = _state_dict_of(obj)
            if sd is not None:
                _torch_save_safe(sd, tmp / fname)
        state = {"format": CKPT_FORMAT, "arch_version": ARCH_VERSION, "global_step": int(step),
                 "tokens_consumed": None if tokens_consumed is None else int(tokens_consumed),
                 "rng": rng if rng is not None else serialize_rng(),
                 "dataset_fp": dataset_fp, "tokenizer_fp": tokenizer_fp,
                 "train_config": json.loads(json.dumps(_plain(train_config), default=str)) if train_config else None,
                 "model_config": model.cfg.to_dict(), "config_hash": config_hash(model.cfg),
                 "experiment_id": experiment_id, "val_metrics": val_metrics or {},
                 "enabled_modules": enabled_modules(model.cfg), "module_status": module_status or {},
                 "has": {k: (tmp / f"{k}.pt").exists() for k in ("optimizer", "scheduler", "scaler")},
                 "weights": {"files": list(winfo["files"]), "tied": winfo["tied"]},
                 "created_unix": time.time(), "extra": extra or {}}
        (tmp / STATE_FILE).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        files = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}
        marker = {"format": CKPT_FORMAT, "files": files, "completed_unix": time.time()}
        with open(tmp / COMPLETE, "w", encoding="utf-8") as f:
            json.dump(marker, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        if final.exists():                                       # overwrite (or a stale incomplete dir)
            trash = root / f".trash-{name}-{uuid.uuid4().hex[:8]}"
            os.replace(final, trash)
            shutil.rmtree(trash, ignore_errors=True)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if keep_last is not None:
        _prune(root, keep_last, keep_best)
    return final


def _prune(root: Path, keep_last: int, keep_best: str | None) -> None:
    vs = [v for v in list_versions(root) if v["complete"]]
    protect = set()
    if keep_best:
        best = select_best(root, keep_best)
        if best is not None:
            protect.add(best.name)
    for v in vs[:-keep_last] if keep_last > 0 else vs:
        p = Path(v["path"])
        if p.name not in protect:
            shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------- inspect / select
def _read_marker(d: Path) -> dict | None:
    try:
        return json.loads((d / COMPLETE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verify_version(d) -> list[str]:
    """Problems with a version directory (empty list = complete and every hash matches)."""
    d = Path(d)
    marker = _read_marker(d)
    if marker is None:
        return [f"{d.name}: no valid {COMPLETE} marker (partially written)"]
    probs = []
    for fname, h in marker.get("files", {}).items():
        p = d / fname
        if not p.exists():
            probs.append(f"{d.name}/{fname} missing")
        elif sha256_file(p) != h:
            probs.append(f"{d.name}/{fname} sha256 mismatch (corrupted)")
    return probs


def list_versions(root) -> list[dict]:
    """All step-* versions sorted by step (incomplete ones included, flagged complete=False)."""
    root = Path(root)
    out = []
    if not root.exists():
        return out
    for d in root.iterdir():
        if not (d.is_dir() and d.name.startswith(_PREFIX)):
            continue
        try:
            step = int(d.name[len(_PREFIX):])
        except ValueError:
            continue
        complete = (d / COMPLETE).exists() and _read_marker(d) is not None
        rec = {"path": str(d), "name": d.name, "step": step, "complete": complete}
        if complete:
            try:
                st = json.loads((d / STATE_FILE).read_text(encoding="utf-8"))
                rec.update(val_metrics=st.get("val_metrics", {}), experiment_id=st.get("experiment_id"),
                           tokens_consumed=st.get("tokens_consumed"), created_unix=st.get("created_unix"))
            except (OSError, ValueError):
                rec["complete"] = False
        out.append(rec)
    return sorted(out, key=lambda r: r["step"])


def partial_dirs(root) -> list[str]:
    """Leftovers of interrupted saves (ignored by every reader; safe to delete)."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(str(d) for d in root.iterdir()
                  if d.is_dir() and (d.name.startswith((".tmp-", ".trash-"))
                                     or (d.name.startswith(_PREFIX) and not (d / COMPLETE).exists())))


def recover_latest_complete(root, verify: bool = True) -> Path | None:
    """Newest version that has a COMPLETE marker (and, with verify, whose file hashes all match)."""
    for v in reversed(list_versions(root)):
        if not v["complete"]:
            continue
        if verify and verify_version(v["path"]):
            continue
        return Path(v["path"])
    return None


def select_best(root, metric: str = "val_loss", mode: str = "min") -> Path | None:
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    cands = [v for v in list_versions(root) if v["complete"] and isinstance(v.get("val_metrics", {}).get(metric),
                                                                             (int, float))]
    if not cands:
        return None
    key = (lambda v: v["val_metrics"][metric]) if mode == "min" else (lambda v: -v["val_metrics"][metric])
    return Path(min(cands, key=key)["path"])


def rollback(root, n: int = 1, apply: bool = False) -> Path:
    """The complete version `n` steps before the latest complete one. apply=True moves the newer versions into
    <root>/rolled_back/ (never deletes), so `recover_latest_complete` then returns the rollback target."""
    vs = [v for v in list_versions(root) if v["complete"]]
    if n < 0 or n >= len(vs):
        raise IndexError(f"cannot roll back {n} version(s): only {len(vs)} complete version(s) in {root}")
    target = vs[-1 - n]
    if apply:
        dest = Path(root) / "rolled_back"
        dest.mkdir(exist_ok=True)
        for v in vs[len(vs) - n:]:
            p = Path(v["path"])
            os.replace(p, dest / f"{p.name}-{uuid.uuid4().hex[:6]}")
    return Path(target["path"])


# ---------------------------------------------------------------- load
def _resolve_version(path) -> Path:
    p = Path(path)
    if (p / COMPLETE).exists():
        return p
    if p.is_dir() and any(d.name.startswith(_PREFIX) for d in p.iterdir() if d.is_dir()):
        latest = recover_latest_complete(p)
        if latest is None:
            raise IncompleteCheckpointError(f"no complete, verified checkpoint version under {p}")
        return latest
    raise IncompleteCheckpointError(f"{p} has no {COMPLETE} marker: partially written or not a training checkpoint")


def load_training_checkpoint(path, model=None, optimizer=None, scheduler=None, scaler=None, device="cpu",
                             restore_rng_state: bool = True, tokenizer_fp: str | None = None,
                             verify: bool = True, strict: bool = True) -> dict:
    """Load a version dir (or the latest complete version under a root). If `model` is given its weights are
    replaced in place (architecture must match exactly); otherwise a model is built from the stored config.
    optimizer/scheduler/scaler, when given, are restored and must have been saved. Returns
    {"model", "state", "path", "weights_info", "notes"}."""
    d = _resolve_version(path)
    if verify:
        probs = verify_version(d)
        if probs:
            raise IncompleteCheckpointError("; ".join(probs))
    state = json.loads((d / STATE_FILE).read_text(encoding="utf-8"))
    if state.get("format") != CKPT_FORMAT:
        raise IncompleteCheckpointError(f"{d}: unknown checkpoint format {state.get('format')!r}")
    if tokenizer_fp and state.get("tokenizer_fp") and state["tokenizer_fp"] != tokenizer_fp:
        raise WeightsError(d, [f"tokenizer mismatch: checkpoint {state['tokenizer_fp']} vs given {tokenizer_fp}"])
    if model is None:
        model, winfo = load_safetensors(d, device="cpu", strict=strict, tokenizer_fp=tokenizer_fp,
                                        verify_hashes=verify)
        model = model.to(device)
    else:
        fresh, winfo = load_safetensors(d, cfg=model.cfg, device="cpu", strict=strict, tokenizer_fp=tokenizer_fp,
                                        verify_hashes=verify)
        with torch.no_grad():
            missing, unexpected = model.load_state_dict(fresh.state_dict(), strict=True)
        del fresh
    model.train()
    for fname, obj in (("optimizer.pt", optimizer), ("scheduler.pt", scheduler), ("scaler.pt", scaler)):
        if obj is None:
            continue
        f = d / fname
        if not f.exists():
            raise FileNotFoundError(f"{d} has no {fname}; it was saved without that state")
        sd = torch.load(f, map_location=device, weights_only=True)
        obj.load_state_dict(sd)
    notes = []
    if restore_rng_state and state.get("rng"):
        notes += restore_rng(state["rng"])
    return {"model": model, "state": state, "path": d, "weights_info": winfo, "notes": notes}


# ---------------------------------------------------------------- legacy .pt
_LEGACY_WARNING = ("legacy .pt checkpoints are pickled Python objects; loading one can execute code. "
                   "Only load .pt files you created yourself on this machine (trusted local files). "
                   "Convert them with krishna.release.checkpoint.convert_legacy and distribute safetensors.")


def load_legacy(path, device="cpu", overrides: dict | None = None):
    """Existing FriendLM.load (pickle-based). Trusted local files only; emits a warning every time."""
    from krishna.model.friendlm import FriendLM
    warnings.warn(f"{path}: {_LEGACY_WARNING}", UserWarning, stacklevel=2)
    return FriendLM.load(Path(path), device, overrides)


def convert_legacy(pt_path, out_root, *, tokenizer_fp: str | None = None, dataset_fp: str | None = None,
                   experiment_id: str | None = None, module_status: dict | None = None,
                   overwrite: bool = False) -> Path:
    """Legacy single-file .pt (trainer.save_checkpoint or FriendLM.save) -> safetensors training checkpoint.
    Optimizer/scaler state and RNG are carried over when the .pt has them; values absent from the .pt (e.g. tokens
    consumed) are recorded as null, never invented."""
    pt_path = Path(pt_path)
    model, extra = load_legacy(pt_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)   # trusted local file (warned above)
    step = int(ck.get("step", extra.get("step", 0)) or 0)
    rng = None
    r = ck.get("rng")
    if r:
        rng = serialize_rng(py=r["py"], np_state=r["np"], torch_state=r["torch"], cuda_states=r.get("cuda"))
    val = ck.get("best_val", extra.get("val"))
    val_metrics = {"val_loss": float(val)} if isinstance(val, (int, float)) and val != float("inf") else {}
    opt_sd = ck.get("optimizer")
    scaler_sd = ck.get("scaler")
    return save_training_checkpoint(
        out_root, model, optimizer=opt_sd, scaler=scaler_sd, step=step, tokens_consumed=None,
        train_config=ck.get("train_config"), dataset_fp=dataset_fp,
        tokenizer_fp=tokenizer_fp or extra.get("tokenizer_fp"), experiment_id=experiment_id,
        val_metrics=val_metrics, module_status=module_status, rng=rng if rng else serialize_rng(),
        extra={"converted_from": str(pt_path), "legacy_sha256": sha256_file(pt_path),
               "legacy_stage": ck.get("stage", extra.get("stage")), "legacy_extra": extra,
               "rng_source": "legacy checkpoint" if rng else "captured at conversion (legacy file had none)"},
        overwrite=overwrite)
