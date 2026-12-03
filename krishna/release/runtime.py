"""Local, offline FriendLM runtime: load a packaged model and chat with it (no tools, no network).

This is a thin wrapper around the code the engine already uses; nothing about decoding is reimplemented:

  * token sampling, KV cache, reasoning depth   krishna.inference.generate.generate / GenConfig
  * UTF-8-safe streaming detokenisation        krishna.inference.generate.StreamDecoder
  * chat template                              KrishnaTokenizer.encode_chat (same layout as training)
  * system prompt                              krishna.identity (the one training used)
  * recurrent memory update after a turn       identical to KrishnaEngine._update_lstm (fit_chat + memory.update)
  * brain checkpoints                          krishna.brain.runtime.BrainRuntime (as KrishnaEngine._generate)

What this module adds: model resolution (registry name / HF-style dir / .flm / checkpoint), stop sequences,
context fitting (oldest turns dropped, system prompt kept), multi-turn sessions, cancellation, sequential batch
generation, resource statistics, a guaranteed neural-only path and an offline network guard.

neural_only: this module never imports krishna.engine, krishna.grounding, krishna.rag.*, krishna.tools.* or the
router. Every reply is the network's own output.
"""
from __future__ import annotations

import contextlib
import ipaddress
import os
import queue
import socket
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterator

import torch

from krishna.config import CKPT_DIR, TASKS, TOKENIZER_PATH, ModelConfig
from krishna.inference.generate import GenConfig, StreamDecoder, generate

TASK_INDEX = {t: i for i, t in enumerate(TASKS)}          # same mapping as krishna.training.data.TASK_INDEX
_MODEL_FIELDS = {f.name for f in fields(ModelConfig)}


# ====================================================================== offline guard
_ORIG_CONNECT: dict = {}
_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


class NetworkBlockedError(ConnectionRefusedError):
    """Raised when offline mode blocks an outbound connection."""


def _is_loopback(address) -> bool:
    if not isinstance(address, tuple):                    # AF_UNIX path etc.: local by definition
        return True
    host = str(address[0]).split("%")[0]
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False                                       # a hostname needing DNS = outbound


def enforce_offline() -> None:
    """Set the Hugging Face offline variables and refuse every non-loopback socket connect in this process."""
    for k in _OFFLINE_ENV:
        os.environ[k] = "1"
    if _ORIG_CONNECT:
        return
    _ORIG_CONNECT["connect"] = socket.socket.connect
    _ORIG_CONNECT["connect_ex"] = socket.socket.connect_ex

    def connect(self, address):
        if not _is_loopback(address):
            raise NetworkBlockedError(f"FriendLM offline mode: outbound connection to {address!r} blocked")
        return _ORIG_CONNECT["connect"](self, address)

    def connect_ex(self, address):
        if not _is_loopback(address):
            raise NetworkBlockedError(f"FriendLM offline mode: outbound connection to {address!r} blocked")
        return _ORIG_CONNECT["connect_ex"](self, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


def allow_network() -> None:
    """Undo enforce_offline()'s socket guard (the environment variables are left as they are)."""
    if _ORIG_CONNECT:
        socket.socket.connect = _ORIG_CONNECT.pop("connect")
        socket.socket.connect_ex = _ORIG_CONNECT.pop("connect_ex")


def offline_enforced() -> bool:
    return bool(_ORIG_CONNECT)


# ====================================================================== parameters / results
@dataclass
class GenParams:
    """Decoding parameters. temperature=0 -> greedy. Defaults are the engine's GenConfig defaults."""
    max_new_tokens: int = GenConfig.max_new_tokens
    temperature: float = GenConfig.temperature
    top_k: int = GenConfig.top_k
    top_p: float = GenConfig.top_p
    repetition_penalty: float = GenConfig.repetition_penalty
    seed: int | None = None
    min_new_tokens: int = GenConfig.min_new_tokens
    stop: list[str] = field(default_factory=list)        # stop sequences (never included in the output)
    task: str | None = "friendly"                        # task token / adapter; None = no task conditioning
    reasoning_budget: int | None = None                  # cap on latent reasoning iterations (RLRE models only)

    @classmethod
    def from_kwargs(cls, base: "GenParams | None" = None, **kw) -> "GenParams":
        d = asdict(base) if base is not None else {}
        aliases = {"max_tokens": "max_new_tokens"}
        for k, v in kw.items():
            k = aliases.get(k, k)
            if k not in cls.__dataclass_fields__:
                raise TypeError(f"unknown generation parameter {k!r}")
            if v is not None or k in ("seed", "task", "reasoning_budget"):
                d[k] = v
        if isinstance(d.get("stop"), str):
            d["stop"] = [d["stop"]]
        p = cls(**d)
        p.validate()
        return p

    def validate(self):
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if self.task is not None and self.task not in TASK_INDEX:
            raise ValueError(f"task must be one of {TASKS} or None")
        if self.reasoning_budget is not None and self.reasoning_budget < 1:
            raise ValueError("reasoning_budget must be >= 1")

    def gen_config(self) -> GenConfig:
        return GenConfig(max_new_tokens=self.max_new_tokens, temperature=self.temperature, top_k=self.top_k,
                         top_p=self.top_p, repetition_penalty=self.repetition_penalty, seed=self.seed,
                         min_new_tokens=self.min_new_tokens)


@dataclass
class GenResult:
    text: str
    token_ids: list[int]
    finish_reason: str                 # stop | length | cancelled
    prompt_tokens: int
    completion_tokens: int
    stats: dict = field(default_factory=dict)


# ====================================================================== streaming text with stop sequences
class _Halt(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class _TextStream:
    """Turns token ids into text pieces: UTF-8 safe (StreamDecoder holds back an unfinished multi-byte
    character), stop-sequence safe (a suffix that may still become a stop sequence is held back) and with
    leading whitespace removed (the engine strips replies too)."""

    def __init__(self, tok, stops: list[str], on_text: Callable[[str], None] | None):
        self.sd = StreamDecoder(tok)
        self.stops = [s for s in stops if s]
        self.on_text = on_text
        self.text = ""          # decoded reply (leading whitespace removed)
        self.emitted = 0
        self.stopped = False

    def _add(self, piece: str):
        if not self.text:
            piece = piece.lstrip()
        self.text += piece

    def push(self, token_id: int) -> bool:
        self._add(self.sd.push(token_id))
        return self._emit(final=False)

    def push_text(self, text: str) -> bool:
        self._add(text)
        return self._emit(final=False)

    def finish(self) -> str:
        if not self.stopped:
            self._add(self.sd.flush())
            self._emit(final=True)
        return self.text.rstrip()

    def _emit(self, final: bool) -> bool:
        cut = min((i for i in (self.text.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            self.text, self.stopped = self.text[:cut], True
            safe = cut
        elif final:
            safe = len(self.text)
        else:
            hold = 0
            for s in self.stops:                     # longest text suffix that is a prefix of a stop sequence
                for n in range(min(len(s) - 1, len(self.text)), hold, -1):
                    if self.text.endswith(s[:n]):
                        hold = n
                        break
            safe = len(self.text) - hold
        if safe > self.emitted:
            piece = self.text[self.emitted:safe]
            self.emitted = safe
            if self.on_text and piece:
                self.on_text(piece)
        return self.stopped


class _BudgetedModel:
    """Forwards everything to the model but caps the latent reasoning depth (reason_depth) of every forward
    pass at `budget`. The reasoner already supports a depth argument (fewer iterations, deeper caches unused),
    so no weights or code paths change; the prompt pass, which normally runs all iterations, is capped too."""

    def __init__(self, model, budget: int):
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "_budget", budget)

    def __getattr__(self, name):
        return getattr(self._m, name)

    def __call__(self, *args, **kw):
        d = kw.get("reason_depth")
        kw["reason_depth"] = self._budget if d is None else min(int(d), self._budget)
        return self._m(*args, **kw)


# ====================================================================== resources
def _peak_ram_mb() -> float | None:
    """Process peak resident memory (lifetime of the process) in MB, None if it cannot be measured."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        for attr in ("peak_wset", "peak_rss"):                   # Windows / some platforms
            if hasattr(mi, attr):
                return round(getattr(mi, attr) / 2**20, 1)
    except Exception:
        pass
    try:
        import resource
        import sys
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / (2**20 if sys.platform == "darwin" else 2**10), 1)
    except Exception:
        return None


# ====================================================================== loading
def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    return torch.device(device)


_DTYPES = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16,
           "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}


def config_from_dict(d: dict) -> ModelConfig:
    """ModelConfig from a saved config dict (top level, or under 'friendlm' / 'friendlm_config')."""
    for key in ("friendlm_config", "friendlm"):
        if isinstance(d.get(key), dict):
            d = d[key]
    conf = {k: v for k, v in d.items() if k in _MODEL_FIELDS}
    if "memory_type" not in conf:                    # saved before 2026-12-02: the old additive memory
        conf["memory_type"] = "gated_add"
    return ModelConfig(**conf)


def _check_keys(missing, unexpected):
    bad_missing = [k for k in missing if not k.startswith(("reasoner.", "brain."))]
    if bad_missing or unexpected:
        raise RuntimeError(f"weights/model mismatch: missing {bad_missing[:5]}, unexpected {list(unexpected)[:5]}")


def load_checkpoint_safe(path: Path, device="cpu"):
    """Same result as FriendLM.load, but torch.load(weights_only=True): a checkpoint cannot execute code."""
    from krishna.model.friendlm import FriendLM
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = FriendLM(config_from_dict(dict(ck["config"])))
    _check_keys(*model.load_state_dict(ck["model"], strict=False))
    return model.to(device), dict(ck.get("extra", {}))


def load_safetensors_model(weights: Path, config: dict, device="cpu"):
    """FriendLM from a .safetensors file + config dict (FriendLM.save writes best.safetensors + best.json)."""
    from safetensors.torch import load_model
    from krishna.model.friendlm import FriendLM
    model = FriendLM(config_from_dict(config))
    _check_keys(*load_model(model, str(weights), strict=False))
    return model.to(device)


def _find_tokenizer(*dirs: Path) -> Path | None:
    for d in dirs:
        if d is not None and (Path(d) / "tokenizer.json").is_file():
            return Path(d) / "tokenizer.json"
    return TOKENIZER_PATH if TOKENIZER_PATH.is_file() else None


def _load_tokenizer(path: Path | None):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    if path is None:
        raise FileNotFoundError("no tokenizer.json found next to the model or in checkpoints/")
    return KrishnaTokenizer.load(Path(path))


def _registry_resolve(name: str):
    """krishna.release.registry.resolve (written by the packaging step); imported lazily so the runtime works
    without it."""
    try:
        from krishna.release import registry
    except ImportError:
        return None
    fn = getattr(registry, "resolve", None)
    if fn is None:
        return None
    try:
        return fn(name)
    except (KeyError, FileNotFoundError, LookupError, ValueError):
        return None


def _load_hf_dir(d: Path, device):
    """HF-style directory: config.json + *.safetensors + tokenizer.json. Uses krishna.release.hf_package when
    available (it owns the layout), otherwise reads the files directly."""
    import json
    try:
        from krishna.release import hf_package
        fn = getattr(hf_package, "load_hf_dir", None) or getattr(hf_package, "load_hf_package", None)
    except ImportError:
        fn = None
    if fn is not None:
        out = fn(d, device=str(device)) if "device" in fn.__code__.co_varnames else fn(d)
        if isinstance(out, tuple):
            model, tok, meta = (list(out) + [None, None])[:3]
            if tok is not None:
                return model.to(device), tok, dict(meta or {})
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    weights = d / "model.safetensors"
    if not weights.is_file():
        cands = sorted(d.glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"no .safetensors weights in {d}")
        weights = cands[0]
    model = load_safetensors_model(weights, cfg, device)
    meta = {}
    for name in ("friendlm_meta.json", "metadata.json", "manifest.json"):
        if (d / name).is_file():
            meta = json.loads((d / name).read_text(encoding="utf-8"))
            break
    tok = _load_tokenizer(_find_tokenizer(d))
    fp = cfg.get("tokenizer_fp") or meta.get("tokenizer_fp")
    return model, tok, {**meta, "tokenizer_fp_expected": fp}


def _load_flm(path: Path, device):
    """.flm container: extracted by krishna.release (safe extraction lives there), then loaded as a directory."""
    loader = None
    for mod_name, fn_name in (("flm", "load_flm"), ("flm", "extract_flm"), ("registry", "load_flm"),
                              ("registry", "extract_flm"), ("hf_package", "extract_flm"), ("weights", "extract_flm")):
        try:
            mod = __import__(f"krishna.release.{mod_name}", fromlist=[fn_name])
        except ImportError:
            continue
        if hasattr(mod, fn_name):
            loader = getattr(mod, fn_name)
            break
    if loader is None:
        raise RuntimeError(".flm support needs krishna.release.flm (extract_flm/load_flm), which is not installed")
    out = loader(path)
    if isinstance(out, (str, Path)) and Path(out).is_dir():
        return _load_hf_dir(Path(out), device)
    if isinstance(out, tuple) and len(out) >= 2:
        model, tok = out[0], out[1]
        return model.to(device), tok, dict(out[2] if len(out) > 2 and out[2] else {})
    raise RuntimeError(f"unexpected result from the .flm loader: {type(out).__name__}")


def resolve_and_load(name_or_path, device: torch.device):
    """Returns (model, tokenizer, info dict)."""
    p = Path(str(name_or_path)).expanduser()
    if not p.exists():
        hit = _registry_resolve(str(name_or_path))
        if hit is not None:
            hp = Path(getattr(hit, "path", hit) if not isinstance(hit, dict) else hit.get("path"))
            model, tok, info = resolve_and_load(hp, device)
            return model, tok, {**info, "name": str(name_or_path), "registry": True}
        cand = CKPT_DIR / str(name_or_path) / "best.pt"
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"{name_or_path!r} is not a file, a directory, a registry model or a "
                                    f"checkpoint under {CKPT_DIR}")
    if p.is_dir() and (p / "best.pt").is_file() and not (p / "config.json").is_file():
        p = p / "best.pt"
    if p.is_dir():
        model, tok, meta = _load_hf_dir(p, device)
        fmt, name = "hf_dir", p.name
    elif p.suffix == ".flm":
        model, tok, meta = _load_flm(p, device)
        fmt, name = "flm", p.stem
    elif p.suffix == ".safetensors":
        import json
        cfg_path = p.with_suffix(".json") if p.with_suffix(".json").is_file() else p.parent / "config.json"
        model = load_safetensors_model(p, json.loads(cfg_path.read_text(encoding="utf-8")), device)
        tok = _load_tokenizer(_find_tokenizer(p.parent, p.parent.parent))
        meta, fmt, name = {}, "safetensors", p.parent.name
    elif p.suffix in (".pt", ".pth", ".bin"):
        model, extra = load_checkpoint_safe(p, device)
        tok = _load_tokenizer(_find_tokenizer(p.parent, p.parent.parent))
        meta = {"tokenizer_fp_expected": extra.get("tokenizer_fp"), "checkpoint_extra": {
            k: v for k, v in extra.items() if isinstance(v, (str, int, float, bool)) or v is None}}
        fmt, name = "checkpoint", p.parent.name if p.stem == "best" else p.stem
    else:
        raise ValueError(f"unsupported model file {p}")
    exp = meta.get("tokenizer_fp_expected")
    if exp and tok.fingerprint and exp != tok.fingerprint:
        raise RuntimeError(f"tokenizer mismatch: model was trained with tokenizer {exp}, found {tok.fingerprint}")
    if model.cfg.vocab_size != tok.vocab_size:
        raise RuntimeError(f"vocabulary mismatch: model {model.cfg.vocab_size} vs tokenizer {tok.vocab_size}")
    return model, tok, {**meta, "format": fmt, "source": str(p), "name": meta.get("name") or name}


# ====================================================================== the model
class LocalModel:
    """A loaded FriendLM + tokenizer, ready for local inference.

    >>> lm = LocalModel.load("checkpoints/knb-tiny_sft", device="cpu", offline=True)   # doctest: +SKIP
    >>> lm.chat([{"role": "user", "content": "hi!"}], temperature=0).text            # doctest: +SKIP
    """

    neural_only = True        # this class has no tool path at all

    def __init__(self, model, tok, name: str = "friendlm", info: dict | None = None, dtype=None,
                 offline: bool = False):
        self.model = model.eval()
        self.tok = tok
        self.name = name
        self.device = next(model.parameters()).device
        self.dtype = dtype if dtype not in (None, torch.float32) else None
        self.offline = offline
        self._info = dict(info or {})
        self.max_context = model.cfg.max_seq_len
        self.banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
        self.stop_ids = {tok.end_turn_id, tok.eos_id}
        from krishna.identity import load_identity
        self.default_system = load_identity().system_prompt()     # == krishna.training.data.SYSTEM_PROMPT

    # ------------------------------------------------------------ construction
    @classmethod
    def load(cls, name_or_path, device: str = "auto", dtype: str | None = None, offline: bool = False,
             neural_only: bool = True) -> "LocalModel":
        """name_or_path: registry name | HF-style dir | .flm file | checkpoint (.pt / dir with best.pt) |
        .safetensors with a sibling .json config.
        dtype: None/'float32' (default), 'float16' or 'bfloat16' - applied with torch.autocast; weights stay
        float32 so the recurrent memory state keeps full precision.
        offline: sets HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE and blocks non-loopback socket connects."""
        if not neural_only:
            raise ValueError("LocalModel is neural-only; tools live in krishna.engine.KrishnaEngine")
        if offline:
            enforce_offline()
        dev = _resolve_device(device)
        dt = None
        if dtype:
            if dtype not in _DTYPES:
                raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
            dt = _DTYPES[dtype]
            if dev.type == "cpu" and dt == torch.float16:
                raise ValueError("float16 is not supported on CPU; use bfloat16 or float32")
        model, tok, info = resolve_and_load(name_or_path, dev)
        return cls(model, tok, info.get("name", "friendlm"), info, dt, offline)

    # ------------------------------------------------------------ metadata
    def info(self) -> dict:
        m = self.model
        mods: dict = {}
        if m.memory is not None:
            gate = m.memory.gate_value() if hasattr(m.memory, "gate_value") else None
            mods["recurrent_memory"] = {"type": m.cfg.memory_type, "cell": m.cfg.memory_cell, "read_gate": gate,
                                        "status": "untrained (gate 0 = identity, no effect)" if gate == 0.0
                                        else "trained"}
        if m.reasoner is not None:
            g = m.reasoner.gate()
            mods["latent_reasoner"] = {"max_iters": m.reasoner.max_iters, "mode": m.cfg.reason_mode, "gate": g,
                                       "status": "untrained (gate 0 = identity, no effect)" if g == 0.0
                                       else "trained"}
        if m.brain is not None:
            mods["brain"] = {"workspace_gate": m.brain.workspace.gate(), "status": "present"}
        return {**self._info, "name": self.name, "parameters": m.num_params(), "config": m.cfg.to_dict(),
                "tokenizer_fp": self.tok.fingerprint, "vocab_size": self.tok.vocab_size,
                "device": str(self.device), "dtype": str(self.dtype or torch.float32).replace("torch.", ""),
                "max_context": self.max_context, "neural_only": True, "tools": [],
                "offline": offline_enforced(), "modules": mods}

    # ------------------------------------------------------------ helpers
    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def _autocast(self):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def init_memory(self):
        if self.model.memory is None:
            return None
        return self.model.memory.init_state(1, self.device)

    @torch.no_grad()
    def update_memory(self, state, user: str, reply: str, task: str | None = "friendly"):
        """Write one finished turn into the recurrent memory - identical to KrishnaEngine._update_lstm."""
        if self.model.memory is None or state is None:
            return state
        try:
            from krishna.training.data import fit_chat         # the engine's exact turn encoding
            ids, _ = fit_chat(self.tok, [{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                              task, None, self.model.cfg.max_seq_len - 1)
        except ImportError:
            ids, _ = self.tok.encode_chat([{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                                          task=task, system=self.default_system)
            ids = ids[-self.model.cfg.max_seq_len:]
        ids = ids[:-1]
        x = torch.tensor(ids, device=self.device)[None]
        with self._autocast():
            out = self.model(x, task_ids=torch.tensor([TASK_INDEX.get(task, 0)], device=self.device),
                             mem_state=state, return_hidden=True)
            return self.model.memory.update(out["hidden"].float(), torch.ones_like(x, dtype=torch.bool), state)

    @staticmethod
    def _split_messages(messages) -> tuple[str | None, list[dict]]:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        system, convo = None, []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if not isinstance(content, str):
                raise ValueError("message content must be a string")
            if role == "system":
                system = content if system is None else system + "\n" + content
            elif role in ("user", "assistant"):
                convo.append({"role": role, "content": content})
            else:
                raise ValueError(f"unsupported role {role!r} (neural-only runtime: no tool messages)")
        if not convo or convo[-1]["role"] != "user":
            raise ValueError("the last message must be from the user")
        return system, convo

    def build_chat_prompt(self, messages, task: str | None = "friendly", max_new_tokens: int = 160,
                          max_context: int | None = None) -> tuple[list[int], int]:
        """Chat prompt that fits max_context - max_new_tokens: the oldest exchanges are dropped first, the
        system prompt and the last user message always stay. Returns (ids, number of dropped messages)."""
        system, convo = self._split_messages(messages)
        system = self.default_system if system is None else system
        limit = min(max_context or self.max_context, self.max_context) - max_new_tokens
        if limit < 8:
            raise ValueError(f"max_new_tokens={max_new_tokens} leaves no room for a prompt in a "
                             f"{min(max_context or self.max_context, self.max_context)}-token context")
        dropped = 0
        while True:
            ids, _ = self.tok.encode_chat(convo, task=task, system=system, add_generation_prompt=True)
            if len(ids) <= limit or len(convo) <= 1:
                break
            cut = next((k for k in range(1, len(convo)) if convo[k]["role"] == "user"), len(convo) - 1)
            dropped += cut
            convo = convo[cut:]
        if len(ids) > limit:                      # one huge user message: keep its END (most recent words)
            head, _ = self.tok.encode_chat([], task=None, system=system)
            head = head[:-1]                      # without <EOS>
            ids = head + ids[len(ids) - (limit - len(head)):] if limit > len(head) + 8 else ids[-limit:]
            dropped += 0
        return ids, dropped

    # ------------------------------------------------------------ core generation
    def _run(self, prompt_ids: list[int], p: GenParams, on_text=None, cancel: threading.Event | None = None,
             mem_state=None, history: list[dict] | None = None) -> GenResult:
        p.validate()
        max_ctx = self.model.cfg.max_seq_len
        g = p.gen_config()
        g.max_new_tokens = max(1, min(g.max_new_tokens, max_ctx - 1))
        prompt_ids = prompt_ids[-(max_ctx - g.max_new_tokens):]        # what generate() would keep anyway
        ts = _TextStream(self.tok, p.stop, on_text)
        new_ids: list[int] = []
        t0 = time.perf_counter()
        first: list[float] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        def cb(i: int):
            new_ids.append(i)
            if not first:
                first.append(time.perf_counter() - t0)
            if ts.push(i):
                raise _Halt("stop")
            if cancel is not None and cancel.is_set():
                raise _Halt("cancelled")

        model = self.model if p.reasoning_budget is None or self.model.reasoner is None \
            else _BudgetedModel(self.model, p.reasoning_budget)
        task_id = TASK_INDEX.get(p.task) if p.task else None
        finish, gstats, extra = "length", {}, {}
        if cancel is not None and cancel.is_set():
            finish = "cancelled"
        else:
            try:
                with self._autocast():
                    if getattr(self.model, "brain", None) is not None:    # as KrishnaEngine._generate
                        from krishna.brain.runtime import BrainRuntime
                        turn = BrainRuntime(model, self.tok).respond(
                            prompt_ids, p.task or "friendly", g, task_id, mem_state, self.banned, cb, history=history)
                        if not new_ids or len(turn.candidates) > 1:       # several candidates: selected one
                            ts = _TextStream(self.tok, p.stop, on_text)
                            ts.push_text(turn.text)
                            new_ids = self.tok.encode(turn.text)
                        extra = {"cognition": turn.cognition, "candidates": len(turn.candidates)}
                        finish = "stop" if ts.stopped or len(new_ids) < g.max_new_tokens else "length"
                    else:
                        out, gstats = generate(model, prompt_ids, self.stop_ids, g, task_id, mem_state, cb,
                                               self.banned)
                        finish = "length" if len(out) >= g.max_new_tokens else "stop"
            except _Halt as h:
                finish = h.reason
        text = ts.finish() if finish != "cancelled" else ts.text[:ts.emitted]
        dt = time.perf_counter() - t0
        stats = {"ttft_s": round(first[0] if first else dt, 4), "total_s": round(dt, 4), "tokens": len(new_ids),
                 "tok_per_s": round(len(new_ids) / max(dt, 1e-6), 2), "prompt_tokens": len(prompt_ids),
                 "device": str(self.device), "peak_ram_mb": _peak_ram_mb(), "peak_ram_scope": "process lifetime"}
        if "reason_depth" in gstats:
            stats["reason_depth"] = gstats["reason_depth"]
        if p.reasoning_budget is not None and self.model.reasoner is not None:
            stats["reasoning_budget"] = p.reasoning_budget
        if self.device.type == "cuda":
            stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1)
        stats.update(extra)
        return GenResult(text, new_ids, finish, len(prompt_ids), len(new_ids), stats)

    # ------------------------------------------------------------ public API
    def chat(self, messages, on_text: Callable[[str], None] | None = None, cancel: threading.Event | None = None,
             mem_state=None, max_context: int | None = None, params: GenParams | None = None, **kw) -> GenResult:
        """One assistant reply for an OpenAI-style message list (or a single user string).

        Stateless: when the model has recurrent memory and no mem_state is given, the earlier (user, assistant)
        exchanges are replayed through the memory exactly as the engine would have written them turn by turn."""
        p = GenParams.from_kwargs(params, **kw)
        system, convo = self._split_messages(messages)
        if mem_state is None and self.model.memory is not None:
            mem_state = self.init_memory()
            for u, a in zip(convo[:-1], convo[1:-1]):
                if u["role"] == "user" and a["role"] == "assistant":
                    mem_state = self.update_memory(mem_state, u["content"], a["content"], p.task)
        full = ([{"role": "system", "content": system}] if system is not None else []) + convo
        ids, dropped = self.build_chat_prompt(full, p.task, min(p.max_new_tokens, self.max_context - 8),
                                              max_context)
        r = self._run(ids, p, on_text, cancel, mem_state, history=convo[:-1])
        r.stats["dropped_messages"] = dropped
        return r

    def complete(self, prompt: str, on_text=None, cancel: threading.Event | None = None,
                 params: GenParams | None = None, **kw) -> GenResult:
        """Raw continuation of `prompt` (no chat template; <BOS> + prompt)."""
        kw.setdefault("task", None)
        p = GenParams.from_kwargs(params, **kw)
        return self._run([self.tok.bos_id] + self.tok.encode(prompt), p, on_text, cancel)

    def generate_batch(self, prompts: list, chat: bool = True, params: GenParams | None = None,
                       cancel: threading.Event | None = None, **kw) -> list[GenResult]:
        """Several prompts, generated one after another (FriendLM's KV cache is single-sequence; padding a batch
        would need attention masks the model does not take). Each result carries its own stats."""
        fn = self.chat if chat else self.complete
        return [fn(x, cancel=cancel, params=params, **kw) for x in prompts]

    def stream(self, fn: Callable[..., GenResult], *args, **kw) -> "StreamHandle":
        return StreamHandle(fn, *args, **kw)

    def stream_chat(self, messages, **kw) -> "StreamHandle":
        """Iterator over text pieces; `.result` holds the GenResult once exhausted. Closing the iterator early
        cancels generation."""
        return StreamHandle(self.chat, messages, **kw)

    @torch.no_grad()
    def embed(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        """Mean-pooled final hidden states (after the final RMSNorm) of <BOS> + text. These are language-model
        states, not a trained retrieval embedding."""
        vecs = []
        for t in texts:
            ids = ([self.tok.bos_id] + self.tok.encode(t))[: self.model.cfg.max_seq_len]
            with self._autocast():
                h = self.model(torch.tensor(ids, device=self.device)[None], return_hidden=True)["hidden"]
            v = h[0].float().mean(0)
            if normalize:
                v = torch.nn.functional.normalize(v, dim=0)
            vecs.append(v.cpu().tolist())
        return vecs

    def session(self, system: str | None = None, task: str | None = "friendly") -> "ChatSession":
        return ChatSession(self, system, task)


class StreamHandle:
    """Runs a generation call in a worker thread and yields its text pieces as they are produced."""

    _END = object()

    def __init__(self, fn: Callable[..., GenResult], *args, **kw):
        self.cancel = kw.pop("cancel", None) or threading.Event()
        self.result: GenResult | None = None
        self._q: queue.Queue = queue.Queue()

        def work():
            try:
                self.result = fn(*args, on_text=self._q.put, cancel=self.cancel, **kw)
            except BaseException as e:      # noqa: BLE001 - re-raised in the consumer thread
                self._q.put(e)
            finally:
                self._q.put(self._END)

        self._t = threading.Thread(target=work, daemon=True)
        self._t.start()

    def __iter__(self) -> Iterator[str]:
        try:
            while True:
                item = self._q.get()
                if item is self._END:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.cancel.set() if self.result is None else None
            self._t.join(timeout=30)


class ChatSession:
    """Multi-turn conversation: keeps the transcript and the recurrent memory state between turns.

    >>> s = lm.session()                       # doctest: +SKIP
    >>> s.send("my name is Asha").text        # doctest: +SKIP
    >>> s.reset()                              # doctest: +SKIP
    """

    def __init__(self, lm: LocalModel, system: str | None = None, task: str | None = "friendly"):
        self.lm, self.system, self.task = lm, system, task
        self.reset()

    def reset(self):
        self.messages: list[dict] = []
        self.mem_state = self.lm.init_memory()
        self.turns = 0
        self.last_stats: dict = {}

    def _msgs(self, user: str) -> list[dict]:
        sys_ = [{"role": "system", "content": self.system}] if self.system else []
        return sys_ + self.messages + [{"role": "user", "content": user}]

    def send(self, user: str, on_text=None, cancel: threading.Event | None = None, **kw) -> GenResult:
        kw.setdefault("task", self.task)
        r = self.lm.chat(self._msgs(user), on_text=on_text, cancel=cancel,
                         mem_state=self.mem_state if self.mem_state is not None else None, **kw)
        if r.finish_reason != "cancelled" and r.text.strip():
            self.messages += [{"role": "user", "content": user}, {"role": "assistant", "content": r.text}]
            if self.mem_state is not None:
                self.mem_state = self.lm.update_memory(self.mem_state, user, r.text, kw["task"])
            self.turns += 1
        self.last_stats = r.stats
        return r

    def stream(self, user: str, **kw) -> StreamHandle:
        return StreamHandle(self.send, user, **kw)


# ====================================================================== interactive REPL
def run_repl(model: LocalModel, system: str | None = None, input_fn: Callable[[str], str] = input,
             write: Callable[[str], None] | None = None, show_stats: bool = False, **gen) -> int:
    """Interactive chat loop used by `friendlm run <model>`. Commands: /reset, /stats, /help, /exit (/quit).
    Replies are streamed. Returns the number of turns."""
    import sys

    def _w(s: str):
        try:
            sys.stdout.write(s)
        except UnicodeEncodeError:                   # legacy Windows console code pages
            sys.stdout.write(s.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or
                                                                                         "utf-8", "replace"))
        sys.stdout.flush()

    write = write or _w
    sess = model.session(system)
    write(f"FriendLM [{model.name}] on {model.device} - neural only, no tools"
          f"{', offline' if offline_enforced() else ''}. /reset clears the chat, /exit quits.\n")
    turns = 0
    while True:
        try:
            line = input_fn(">>> ")
        except (EOFError, KeyboardInterrupt):
            write("\n")
            break
        line = (line or "").strip()
        if not line:
            continue
        if line in ("/exit", "/quit", "/bye"):
            break
        if line == "/reset":
            sess.reset()
            write("(conversation and memory state reset)\n")
            continue
        if line == "/stats":
            write(f"{sess.last_stats}\n")
            continue
        if line == "/help":
            write("/reset  clear history and recurrent memory\n/stats  last reply's statistics\n/exit   quit\n")
            continue
        cancel = threading.Event()
        try:
            r = sess.send(line, on_text=write, cancel=cancel, **gen)
        except KeyboardInterrupt:
            cancel.set()
            write("\n(interrupted)\n")
            continue
        write("\n")
        if show_stats:
            s = r.stats
            write(f"[{s['tokens']} tok, {s['tok_per_s']} tok/s, ttft {s['ttft_s']}s]\n")
        turns += 1
    return turns


def run_command(model: str, device: str = "auto", offline: bool = False, neural_only: bool = True,
                dtype: str | None = None, system: str | None = None, temperature: float = 0.8,
                max_new_tokens: int = 160, show_stats: bool = False) -> int:
    """`friendlm run <model> [--device] [--offline] [--neural-only] [--dtype] [--system] ...`"""
    lm = LocalModel.load(model, device=device, dtype=dtype, offline=offline, neural_only=neural_only)
    return run_repl(lm, system=system, show_stats=show_stats, temperature=temperature, max_new_tokens=max_new_tokens)
