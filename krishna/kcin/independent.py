"""Neural-only (independent) operation and evaluation of KCIN (KCIN spec sections 25 and 26).

Four evaluation modes are ALWAYS reported separately, never blended:

  neural-only          the network alone: model weights, its own recurrent state within the prompt, nothing
                       else. No RAG, no web, no SymPy, no transcript lookup, no code execution, no episodic
                       store. Enforced by `neural_only_guard`, which replaces every such entry point with a
                       function that raises NeuralOnlyViolation for the duration of the block.
  memory-assisted      the model's recurrent memory module carries a state built from earlier turns
                       (conversation_eval.history_state, exactly as the engine does). Still the network's own
                       weights, but information arrives through the memory path instead of the prompt.
                       The external episodic store is not part of this measurement.
  retrieval-assisted   local RAG passages (KnowledgeIndex, lexical search) are placed in the prompt.
  tool-assisted        the verified SymPy engine answers math; this measures the SYSTEM, not the network.

Every accuracy comes with a bootstrap 95% confidence interval (percentile method, resampling items).

`make_neural_only_engine` builds a KrishnaEngine with grounding=False and online=False and then removes the
remaining non-neural paths (RAG index, encoder, episodic store, transcript recall, code verification, tool
routing); its `respond` runs inside `neural_only_guard`, so a regression that calls a tool fails loudly.

Status: IMPLEMENTED and unit-tested on tiny CPU models (guard, engine, bootstrap, evaluation plumbing).
No numbers for real checkpoints are produced or claimed by this file; run `evaluate_independent` to get them.
"""
from __future__ import annotations

import importlib
import json
import random
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

MODES = ("neural-only", "memory-assisted", "retrieval-assisted", "tool-assisted")

# (module, attribute path) of every non-neural entry point reachable from the engine and the evaluators
BLOCKED_ENTRY_POINTS: tuple[tuple[str, str], ...] = (
    ("krishna.tools.web_search", "web_search"),
    ("krishna.tools.web_search", "read_url"),
    ("krishna.tools.web_search", "site_search"),
    ("krishna.tools.web_search", "fetch_passage"),
    ("krishna.tools.math_engine", "solve_query"),
    ("krishna.rag.index", "KnowledgeIndex.search"),
    ("krishna.rag.index", "KnowledgeIndex.load"),
    ("krishna.tools.code_sandbox", "Sandbox.run_tests"),
    ("krishna.tools.code_sandbox", "Sandbox._exec"),
    ("krishna.memory.episodic", "EpisodicMemory.retrieve"),
    ("krishna.memory.episodic", "EpisodicMemory.messages"),
    ("krishna.engine", "KrishnaEngine._recall"),
    ("krishna.engine", "KrishnaEngine._rag"),
    ("krishna.engine", "KrishnaEngine._verify_code"),
    ("krishna.engine", "KrishnaEngine.sandbox"),
)
CKPT_PREFERENCE = ("kcin", "kcin_mt", "ccrl", "hcce", "brain", "memory", "sft")


class NeuralOnlyViolation(BaseException):
    """A tool / retrieval / transcript / code-execution path was called in neural-only mode.
    BaseException on purpose: tool paths wrap calls in `except Exception` (score_task_items, the engine's web and
    index paths), which silently swallowed a RuntimeError and turned a forbidden tool call into a wrong answer."""


def _resolve(mod: str, path: str):
    obj = importlib.import_module(mod)
    *parents, attr = path.split(".")
    for p in parents:
        obj = getattr(obj, p)
    return obj, attr


@contextmanager
def neural_only_guard(entry_points=BLOCKED_ENTRY_POINTS):
    """Every listed entry point raises NeuralOnlyViolation inside the block; originals restored afterwards."""
    saved = []
    try:
        for mod, path in entry_points:
            owner, attr = _resolve(mod, path)
            orig = owner.__dict__.get(attr, getattr(owner, attr))

            def blocked(*a, _name=f"{mod}.{path}", **k):
                raise NeuralOnlyViolation(f"{_name} called in neural-only mode")
            saved.append((owner, attr, orig))
            setattr(owner, attr, blocked)
        yield
    finally:
        for owner, attr, orig in reversed(saved):
            setattr(owner, attr, orig)


# ---------------------------------------------------------------------------------------------- engine
class _NoStore:
    """Stands in for EpisodicMemory in neural-only mode: nothing is read; nothing is persisted."""

    def __init__(self, user: str = "neural-only"):
        self.user = user

    def retrieve(self, *a, **k):
        raise NeuralOnlyViolation("episodic memory retrieval in neural-only mode")

    messages = extract_and_store = retrieve

    def save_state(self, *a, **k):
        return None

    log_message = reset_session = save_state

    def load_state(self, *a, **k):
        return None, 0


def engine_from_model(model, tok, device="cpu", gen=None, grounding: bool = False):
    """A KrishnaEngine around an in-memory model (no checkpoint, no index, no episodic DB, rule router)."""
    from krishna.brain.hcce import CognitiveState
    from krishna.engine import KrishnaEngine
    from krishna.identity import load_identity
    from krishna.inference.generate import GenConfig
    from krishna.router.ahmrr import AHMRRController
    from krishna.router.router import Router
    e = KrishnaEngine.__new__(KrishnaEngine)
    e.device = torch.device(device) if not isinstance(device, torch.device) else device
    e.online, e.allow_unsafe_code = False, False
    e.gen_cfg = gen or GenConfig()
    e.n_code_candidates, e.max_regenerations, e.grounding = 1, 0, grounding
    e.identity, e.tok, e.model, e.ckpt, e.load_error = load_identity(), tok, model.eval(), None, ""
    e.router, e.ctrl, e.memory = Router(tok, "rule"), AHMRRController(), _NoStore()
    e.session, e.history, e.cog_state, e._last_turn = uuid.uuid4().hex[:8], [], CognitiveState(), None
    e.lstm_state = model.memory.init_state(1, e.device) if model.memory is not None else None
    e.turns, e.index, e.encoder, e._sandbox = 0, None, None, None
    return e


class NeuralOnlyEngine:
    """KrishnaEngine(grounding=False) reduced to the network: route -> FriendLM generates -> recurrent state update.
    respond() runs inside neural_only_guard; the reply is exactly the model's text (source='model')."""
    mode = "neural-only"

    def __init__(self, engine):
        if engine.grounding:
            raise ValueError("neural-only mode requires KrishnaEngine(grounding=False)")
        if engine.model is None:
            raise RuntimeError(f"no usable model in the engine: {engine.load_error or 'checkpoint missing'}")
        self.engine = engine
        engine.online = False
        engine.index = engine.encoder = engine._sandbox = None
        engine.memory = _NoStore(getattr(engine.memory, "user", "neural-only"))
        engine.available = lambda: {"memory": False, "rag": False, "web": False, "math": False, "code": False}

    def respond(self, query: str, on_token=None):
        from krishna.engine import Response
        e = self.engine
        t0 = time.perf_counter()
        with neural_only_guard():
            probs, _flags = e.router.route(query)        # flags (recall/search/math) are deliberately ignored
            task = max(probs, key=probs.get)
            e.cog_state.observe_message(query, bool(e.history))
            e._last_turn = None
            text, stats = e._generate(query, task, None, None, on_token)
            cognition = stats.pop("cognition", {})
            e._update_lstm(query, text, task)
            if e._last_turn is not None:
                e.cog_state.update(e._last_turn.h_c, e._last_turn.cognition, [])
        if text.strip():
            e.history = (e.history + [{"role": "user", "content": query}, {"role": "assistant", "content": text}])[-12:]
        r = Response(text, task, "lm", {k: round(v, 3) for k, v in probs.items()}, {"mode": self.mode},
                     gen_stats=stats, raw_model_text=text, source="model", cognition=cognition)
        r.total_ms = (time.perf_counter() - t0) * 1000
        return r

    def reset(self):
        self.engine.reset()


def make_neural_only_engine(checkpoint: Path | None = None, device: str = "auto", *, model=None, tok=None,
                            gen=None, user: str = "kcin-neural-only") -> NeuralOnlyEngine:
    """From a checkpoint (KrishnaEngine(grounding=False, online=False)) or from an in-memory model + tokenizer."""
    if model is not None:
        if tok is None:
            raise ValueError("model given without tokenizer")
        dev = next(model.parameters()).device
        return NeuralOnlyEngine(engine_from_model(model, tok, dev, gen, grounding=False))
    from krishna.engine import KrishnaEngine
    return NeuralOnlyEngine(KrishnaEngine(checkpoint, device, online=False, grounding=False, user=user, gen=gen))


# ---------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(values, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Mean of per-item values with a percentile bootstrap (1-alpha) interval over items."""
    # Sorted: the interval depends only on the multiset of values, not their order (proportion_ci relies on it;
    # [1,1,0,1]*25 and 75 ones + 25 zeros gave lo 0.66 vs 0.67 with the same seed).
    v = np.sort(np.asarray(list(values), dtype=float))
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(1)
    return {"mean": round(float(v.mean()), 4), "lo": round(float(np.quantile(means, alpha / 2)), 4),
            "hi": round(float(np.quantile(means, 1 - alpha / 2)), 4), "n": int(v.size)}


def proportion_ci(k: int, n: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap CI of an accuracy reported only as k/n (resampling binary outcomes depends only on k and n)."""
    return bootstrap_ci([1.0] * int(k) + [0.0] * int(n - k), n_boot, seed=seed)


# ---------------------------------------------------------------------------------------------- evaluators
@torch.no_grad()
def score_task_items(model, tok, task: str, n: int = 200, max_new_tokens: int = 128, tools: bool = False) -> dict:
    """Per-item correctness on held-out reasoning / math (brain.evaluate.load_items + extract).
    tools=False: the model's own answer. tools=True: the SymPy engine's answer (math only)."""
    from krishna.brain.evaluate import _last_number, extract, load_items
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    items = load_items(task, n=n)
    dev = next(model.parameters()).device
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    ok, answered, examples = [], 0, []
    for it in items:
        if tools:
            from krishna.tools.math_engine import solve_query
            gold, _ = extract(task, it["reference"], "")
            try:
                r = solve_query(it["messages"][-1]["content"])
                pred = _last_number(str(r.answer)) if r and r.verified else None
            except Exception:
                pred = None
            text = None
        else:
            ids, _ = tok.encode_chat(it["messages"], task=task, system=SYSTEM_PROMPT, add_generation_prompt=True)
            ids = ids[-(model.cfg.max_seq_len - max_new_tokens):]
            new, _ = generate(model, ids, stop, GenConfig(max_new_tokens=max_new_tokens, temperature=0.0),
                              TASK_INDEX.get(task), None, None, banned)
            text = tok.decode(new)
            gold, pred = extract(task, it["reference"], text)
        answered += pred is not None
        c = pred is not None and (abs(pred - gold) < 1e-6 if task == "math" else pred == gold)
        ok.append(bool(c))
        if len(examples) < 3 and text is not None:
            examples.append({"question": it["messages"][-1]["content"][:160], "model": text[:160], "correct": c})
    return {"task": task, "correct": ok, "answered": answered, "examples": examples}


@torch.no_grad()
def retrieval_items(model, tok, index, category: str = "knowledge", max_new_tokens: int = 64,
                    task: str = "information", k: int = 3) -> dict:
    """Probe-suite items of one category answered with and without local RAG passages in the prompt (paired)."""
    from krishna.evaluation.conversation_eval import SUITE_DIR, _check, _messages
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    data = json.loads((SUITE_DIR / "conversation_v1.json").read_text(encoding="utf-8"))
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for kk, v in tok.special.items() if kk not in ("<END_TURN>", "<EOS>")}
    g = GenConfig(max_new_tokens=max_new_tokens, temperature=0.0)
    without, with_ctx = [], []
    for item in data["items"]:
        if item["category"] != category:
            continue
        msgs = _messages(item)
        hits = index.search(item["user"], k=k)
        ctx = "\n".join(h.chunk.text[:600] for h in hits) or None
        for use, bucket in ((None, without), (ctx, with_ctx)):
            ids, _ = tok.encode_chat(msgs, task=task, context=use, system=SYSTEM_PROMPT, add_generation_prompt=True)
            ids = ids[-(model.cfg.max_seq_len - max_new_tokens):]
            new, _ = generate(model, ids, stop, g, TASK_INDEX.get(task), None, None, banned)
            text = tok.decode(new).strip()
            bucket.append(bool(text) and all(_check(text, c) for c in item["checks"]))
    return {"without": without, "with": with_ctx}


def _suite_summary(suite: dict, n_boot: int, cats=None) -> dict:
    by: dict[str, list[float]] = {}
    for it in suite["items"]:
        by.setdefault(it["category"], []).append(it["pass_rate"])
    return {"category_pass": {c: bootstrap_ci(v, n_boot) for c, v in sorted(by.items()) if not cats or c in cats},
            "overall_pass": bootstrap_ci([it["pass_rate"] for it in suite["items"]
                                          if not cats or it["category"] in cats], n_boot),
            "artifact_rate": suite["artifact_rate"], "loop_rate": suite["loop_rate"],
            "code_leak_rate": suite["code_leak_rate"], "empty_rate": suite["empty_rate"]}


def _find_ckpt(size: str) -> Path:
    from krishna.config import CKPT_DIR
    for st in CKPT_PREFERENCE:
        p = CKPT_DIR / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint for {size} ({', '.join(CKPT_PREFERENCE)})")


def evaluate_independent(size: str = "knb-tiny", checkpoint: Path | None = None, n: int = 200, samples: int = 2,
                         ranking_n: int = 150, ctx_n: int = 150, max_new_tokens: int = 128,
                         modes=MODES, n_boot: int = 1000, device: str = "auto", model=None, tok=None,
                         data_dir: Path | None = None, out_dir: Path | None = None, save: bool = True,
                         log=print) -> dict:
    """Independent evaluation, each result tagged with its mode:
      neural-only        probe suite (per-category pass, bootstrap CI), ranking acc@1, reasoning + math accuracy
                         (model answers only), context sensitivity (CCRL rank@1, shuffled-context gain)
      memory-assisted    probe suite with the recurrent memory state built from the history turns
      retrieval-assisted knowledge probes with local RAG passages vs. the same probes without (paired)
      tool-assisted      SymPy accuracy on the same held-out math items
    The neural-only block runs inside neural_only_guard: a tool call anywhere in it raises."""
    from krishna.config import ROOT
    from krishna.evaluation.conversation_eval import ranking_accuracy, run_suite
    from krishna.training.ccrl import evaluate_context_sensitivity
    from krishna.training.trainer import pick_device
    dev = pick_device(device)
    path = None
    if model is None:
        from krishna.model.friendlm import FriendLM
        path = Path(checkpoint) if checkpoint else _find_ckpt(size)
        model, _ = FriendLM.load(path, dev)
    else:
        dev = next(model.parameters()).device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    model.eval()
    res: dict = {"checkpoint": str(path) if path else "<in-memory model>", "size": size,
                 "time": time.strftime("%Y-%m-%d %H:%M:%S"), "n_boot": n_boot, "modes": {}}
    t0 = time.perf_counter()
    if "neural-only" in modes:
        log("· neural-only (tools blocked)")
        with neural_only_guard():
            suite = run_suite(model, tok, samples=samples, max_new_tokens=min(64, max_new_tokens))
            rank = ranking_accuracy(model, tok, n=ranking_n)
            reason = score_task_items(model, tok, "reasoning", n, max_new_tokens)
            math_ = score_task_items(model, tok, "math", n, max_new_tokens)
            ctxs = evaluate_context_sensitivity(model, tok, dev, n=ctx_n, data_dir=data_dir)
        no = {"conversation": _suite_summary(suite, n_boot),
              "ranking": {**rank, "acc@1_ci": proportion_ci(round(rank.get("acc@1", 0) * rank.get("n", 0)),
                                                             rank.get("n", 0), n_boot)} if "n" in rank else rank,
              "reasoning": {"accuracy": bootstrap_ci(reason["correct"], n_boot), "answered": reason["answered"],
                            "examples": reason["examples"]},
              "math": {"accuracy": bootstrap_ci(math_["correct"], n_boot), "answered": math_["answered"],
                       "examples": math_["examples"]},
              "context_sensitivity": {**ctxs, "rank1_ci": proportion_ci(round(ctxs.get("rank1", 0) * ctxs.get("n", 0)),
                                                                          ctxs.get("n", 0), n_boot)}}
        res["modes"]["neural-only"] = no
        log(f"  reasoning {no['reasoning']['accuracy']}  math {no['math']['accuracy']}  "
            f"ctx rank@1 {ctxs.get('rank1')}")
    if "memory-assisted" in modes:
        if model.memory is None:
            res["modes"]["memory-assisted"] = {"skipped": "checkpoint has no recurrent memory module"}
        else:
            log("· memory-assisted (recurrent memory state from history)")
            with neural_only_guard():                     # still no external tools: only the memory path differs
                s2 = run_suite(model, tok, samples=samples, max_new_tokens=min(64, max_new_tokens), memory=True)
            res["modes"]["memory-assisted"] = {"conversation": _suite_summary(s2, n_boot),
                                               "memory": "model.memory state built by conversation_eval.history_state"}
    if "retrieval-assisted" in modes:
        from krishna.rag.index import KnowledgeIndex
        idx = KnowledgeIndex.load()
        if idx is None or not idx.chunks:
            res["modes"]["retrieval-assisted"] = {"skipped": "no local RAG index (friendlm rag build)"}
        else:
            log("· retrieval-assisted (local RAG passages in the prompt)")
            r = retrieval_items(model, tok, idx, max_new_tokens=min(64, max_new_tokens))
            res["modes"]["retrieval-assisted"] = {"knowledge_pass_with_rag": bootstrap_ci(r["with"], n_boot),
                                                  "knowledge_pass_without_rag": bootstrap_ci(r["without"], n_boot),
                                                  "paired_gain": bootstrap_ci([float(a) - float(b) for a, b in
                                                                               zip(r["with"], r["without"])], n_boot)}
    if "tool-assisted" in modes:
        log("· tool-assisted (SymPy on the same math items)")
        tm = score_task_items(model, tok, "math", n, max_new_tokens, tools=True)
        res["modes"]["tool-assisted"] = {"math": {"accuracy": bootstrap_ci(tm["correct"], n_boot),
                                                  "answered": tm["answered"]},
                                         "note": "measures the verified SymPy engine, not the network"}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    res["note"] = ("modes are never blended; CIs are percentile bootstrap 95% over items. Accuracy CIs for "
                   "ranking/context sensitivity are rebuilt from k/n (exact for binary outcomes).")
    if save:
        d = Path(out_dir or ROOT / "experiments" / "kcin_independent")
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"independent_{size}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        f.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        res["_path"] = str(f)
    return res
