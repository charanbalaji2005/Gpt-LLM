"""KCIN neural-only mode (krishna/kcin/independent.py): the guard blocks every listed tool entry point and restores
them (also after an exception), the neural-only engine generates with tools blocked, the four evaluation modes are
computed from separate sources (no blending), and the bootstrap statistics are sane.

Coverage gaps / design bugs found are pinned as xfail(strict=True) tests so they flip to XPASS once fixed.
No network, no SymPy solving, no subprocess is ever executed: blocked entry points are called only while blocked,
and uncovered ones are only inspected (attribute identity), never called."""
import importlib
import random

import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import independent as IND
from krishna.kcin.independent import (BLOCKED_ENTRY_POINTS, MODES, NeuralOnlyViolation, _resolve, bootstrap_ci,
                                      neural_only_guard, proportion_ci)
from krishna.model.friendlm import FriendLM


def _current(mod, path):
    owner, attr = _resolve(mod, path)
    return owner.__dict__.get(attr, getattr(owner, attr))


def _snapshot(eps=BLOCKED_ENTRY_POINTS):
    return {(m, p): _current(m, p) for m, p in eps}


def _call(mod, path):
    """Call the entry point the way callers do (module function / unbound method / classmethod)."""
    owner, attr = _resolve(mod, path)
    fn = getattr(owner, attr)
    return fn(None, "query") if isinstance(owner, type) and path != "KnowledgeIndex.load" else fn("query")


# ------------------------------------------------------------------------------------------- the guard
def test_all_listed_entry_points_resolve():
    for mod, path in BLOCKED_ENTRY_POINTS:
        owner, attr = _resolve(mod, path)
        assert attr in owner.__dict__, (mod, path)                # defined there (not inherited)


def test_docstring_tool_families_are_listed():
    """Module docstring: 'No RAG, no web, no SymPy, no transcript lookup, no code execution, no episodic store'."""
    listed = {f"{m}.{p}" for m, p in BLOCKED_ENTRY_POINTS}
    for needle in ("web_search.web_search", "math_engine.solve_query", "KnowledgeIndex.search",
                   "KrishnaEngine._recall", "Sandbox._exec", "EpisodicMemory.retrieve"):
        assert any(needle in x for x in listed), needle


@pytest.mark.parametrize("mod,path", BLOCKED_ENTRY_POINTS, ids=[f"{m}:{p}" for m, p in BLOCKED_ENTRY_POINTS])
def test_entry_point_raises_inside_guard(mod, path):
    before = _current(mod, path)
    with neural_only_guard():
        assert _current(mod, path) is not before
        with pytest.raises(NeuralOnlyViolation, match=path.split(".")[-1]):
            _call(mod, path)
    assert _current(mod, path) is before


def test_instance_methods_and_classmethod_blocked_through_instances():
    from krishna.engine import KrishnaEngine
    from krishna.rag.index import KnowledgeIndex
    idx = KnowledgeIndex([])                                      # no index files, no DB
    eng = KrishnaEngine.__new__(KrishnaEngine)
    with neural_only_guard():
        for f in (lambda: idx.search("q"), lambda: KnowledgeIndex.load(), lambda: eng._rag("q"),
                  lambda: eng._recall("q"), lambda: eng.sandbox(), lambda: eng._verify_code("q", "code", None, None)):
            with pytest.raises(NeuralOnlyViolation):
                f()
    assert idx.search("q") == []                                  # restored and working
    assert isinstance(KnowledgeIndex.__dict__["load"], classmethod)


def test_everything_restored_after_exception_inside_block():
    before = _snapshot()
    with pytest.raises(ZeroDivisionError):
        with neural_only_guard():
            1 / 0
    assert _snapshot() == before


def test_everything_restored_after_violation_escapes():
    before = _snapshot()
    from krishna.tools import web_search as ws
    with pytest.raises(NeuralOnlyViolation):
        with neural_only_guard():
            ws.web_search("anything")
    assert _snapshot() == before


def test_restored_when_setup_fails_midway():
    before = _snapshot()
    bad = BLOCKED_ENTRY_POINTS[:5] + (("krishna.tools.web_search", "does_not_exist"),)
    with pytest.raises(AttributeError):
        with neural_only_guard(bad):
            pass
    assert _snapshot() == before


def test_nested_guards_restore_originals():
    before = _snapshot()
    with neural_only_guard():
        inner_before = _snapshot()
        with neural_only_guard():
            pass
        assert _snapshot() == inner_before                         # still blocked after inner exit
        with pytest.raises(NeuralOnlyViolation):
            importlib.import_module("krishna.tools.math_engine").solve_query("1+1")
    assert _snapshot() == before


def test_internal_callers_hit_the_block():
    """site_search -> web_search inside the module resolves the patched global, so it is blocked too."""
    from krishna.tools import web_search as ws
    with neural_only_guard():
        with pytest.raises(NeuralOnlyViolation):
            ws.site_search("q", "example.org")


# ------------------------------------------------------------------------------------------- gaps
# Non-neural entry points in krishna/ that the guard does NOT replace. Each test asserts it SHOULD be replaced
# inside the block; xfail(strict) documents the gap. They are inspected, never called.
GAPS = [
    ("krishna.tools.math_engine", "solve", "SymPy solver callable directly (solve_query is only the dispatcher)"),
    ("krishna.tools.math_engine", "derivative", "SymPy"),
    ("krishna.tools.math_engine", "integral", "SymPy"),
    ("krishna.tools.math_engine", "ode", "SymPy"),
    ("krishna.tools.math_engine", "matrix_op", "SymPy"),
    ("krishna.tools.math_engine", "arithmetic", "exact Decimal/eval arithmetic tool"),
    ("krishna.tools.math_engine", "statistics", "SymPy/stat tool"),
    ("krishna.tools.math_advanced", "dispatch", "advanced SymPy tools (taylor, laplace, roots, ...)"),
    ("krishna.tools.web_search", "_ddg", "the raw DuckDuckGo (ddgs) network call"),
    ("krishna.tools.web_search", "allowed_by_robots", "network fetch of robots.txt"),
    ("krishna.rag.bm25", "BM25.search", "lexical retrieval used directly (bypasses KnowledgeIndex.search)"),
    ("krishna.rag.index", "KnowledgeIndex.build", "reads the knowledge folder and builds an index"),
    ("krishna.memory.episodic", "EpisodicMemory.all", "reads every stored episodic memory"),
    ("krishna.memory.episodic", "EpisodicMemory.load_state", "reads a stored recurrent state from the episodic DB"),
    ("krishna.memory.episodic", "EpisodicMemory.extract_and_store", "writes to the episodic store"),
    ("krishna.tools.code_sandbox", "pick_backend", "runs subprocesses (docker info / unshare) on Sandbox()"),
]


@pytest.mark.parametrize("mod,path,why", GAPS, ids=[f"{m}:{p}" for m, p, _ in GAPS])
@pytest.mark.xfail(strict=True, reason="GAP: tool entry point not in BLOCKED_ENTRY_POINTS (independent.py:41)")
def test_uncovered_entry_point_is_blocked(mod, path, why):
    before = _current(mod, path)
    with neural_only_guard():
        assert _current(mod, path) is not before, f"{mod}.{path} not blocked: {why}"


@pytest.mark.xfail(strict=True, reason="GAP: the guard patches module/class attributes; a reference bound BEFORE "
                                       "the block (from-import at module level, stored bound method) bypasses it")
def test_prebound_reference_is_blocked():
    from krishna.tools import math_engine
    pre_bound = math_engine.solve_query
    with neural_only_guard():
        assert pre_bound is not _resolve("krishna.tools.math_engine", "solve_query")[0].solve_query
        assert getattr(pre_bound, "__name__", "") == "blocked"


# Was xfail(strict): fixed 2026-12-04 (friendlm-0c).
def test_violation_is_not_swallowed_by_tool_paths(monkeypatch):
    import krishna.brain.evaluate as BE
    monkeypatch.setattr(BE, "load_items", lambda task, n=200, **k: [
        {"messages": [{"role": "user", "content": "What is 2 + 2?"}], "reference": "#### 4"}])

    class Tok:
        end_turn_id, eos_id, special = 1, 2, {}

    m = torch.nn.Linear(1, 1)
    with neural_only_guard():
        with pytest.raises(NeuralOnlyViolation):
            IND.score_task_items(m, Tok(), "math", n=1, tools=True)   # returns {"correct": [False]} instead


# ------------------------------------------------------------------------------------------- neural-only engine
WORDS = "hello how are you sad happy exam dog cat job new died lost won great sorry".split()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(WORDS, k=10)) for _ in range(300)], 500,
                                 tmp_path_factory.mktemp("tok") / "tok.json", min_frequency=1)
    torch.manual_seed(0)
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=32, n_heads=4, n_kv_heads=2,
                      max_seq_len=96, lstm_hidden=24)
    return FriendLM(cfg).eval(), tok


def _engine(tiny):
    from krishna.inference.generate import GenConfig
    m, tok = tiny
    return IND.make_neural_only_engine(model=m, tok=tok, gen=GenConfig(max_new_tokens=3, temperature=0.0))


def test_neural_only_engine_strips_non_neural_paths(tiny):
    ne = _engine(tiny)
    e = ne.engine
    assert e.grounding is False and e.online is False
    assert e.index is None and e.encoder is None and e._sandbox is None
    assert isinstance(e.memory, IND._NoStore)
    assert not any(e.available().values())
    with pytest.raises(NeuralOnlyViolation):
        e.memory.retrieve("q")
    with pytest.raises(NeuralOnlyViolation):
        e.memory.messages("s")


def test_neural_only_engine_responds_with_model_text(tiny):
    before = _snapshot()
    ne = _engine(tiny)
    r = ne.respond("hello how are you")
    assert r.source == "model" and r.raw_model_text == r.text
    assert r.decision == {"mode": "neural-only"} and r.tools == [] and r.citations == []
    assert len(ne.engine.history) == 2 and ne.engine.turns == 1          # recurrent state updated, nothing stored
    assert _snapshot() == before


def test_neural_only_engine_tool_call_fails_loudly(tiny, monkeypatch):
    before = _snapshot()
    ne = _engine(tiny)

    def sneaky(query, task, context, memory, on_token=None, seed=None):
        from krishna.tools.web_search import web_search
        web_search(query)
        return "x", {}

    monkeypatch.setattr(ne.engine, "_generate", sneaky)
    with pytest.raises(NeuralOnlyViolation):
        ne.respond("hello")
    assert _snapshot() == before


def test_neural_only_engine_rejects_grounded_or_modelless_engines(tiny):
    m, tok = tiny
    e = IND.engine_from_model(m, tok, "cpu", grounding=True)
    with pytest.raises(ValueError):
        IND.NeuralOnlyEngine(e)
    e = IND.engine_from_model(m, tok, "cpu")
    e.model, e.load_error = None, "x"
    with pytest.raises(RuntimeError):
        IND.NeuralOnlyEngine(e)
    with pytest.raises(ValueError):
        IND.make_neural_only_engine(model=m)


# ------------------------------------------------------------------------------------------- four modes
def _suite(rate):
    return {"items": [{"category": "knowledge", "pass_rate": rate}, {"category": "smalltalk", "pass_rate": rate}],
            "artifact_rate": 0.0, "loop_rate": 0.0, "code_leak_rate": 0.0, "empty_rate": 0.0}


@pytest.fixture
def fake_evaluators(monkeypatch):
    """Each mode's evaluator returns a distinct signature value and records whether tools were blocked."""
    import krishna.evaluation.conversation_eval as CE
    import krishna.training.ccrl as CC
    from krishna.rag.index import KnowledgeIndex
    from krishna.tools import math_engine
    real_solve = math_engine.__dict__["solve_query"]
    calls = []

    def blocked():
        return math_engine.__dict__["solve_query"] is not real_solve

    def run_suite(model, tok, samples=2, max_new_tokens=64, memory=False, **k):
        calls.append(("suite_mem" if memory else "suite", blocked()))
        return _suite(0.9 if memory else 0.2)

    def ranking_accuracy(model, tok, n=150, **k):
        calls.append(("rank", blocked()))
        return {"acc@1": 0.5, "n": 10}

    def score(model, tok, task, n=200, max_new_tokens=128, tools=False):
        calls.append((f"{task}{'_tool' if tools else ''}", blocked()))
        if tools:
            return {"task": task, "correct": [True] * 4, "answered": 4, "examples": []}
        return {"task": task, "correct": [True, False, False, False], "answered": 4, "examples": []}

    def ctx(model, tok, dev, n=150, data_dir=None, **k):
        calls.append(("ctx", blocked()))
        return {"rank1": 0.3, "n": 10}

    def retrieval(model, tok, idx, **k):
        calls.append(("retrieval", blocked()))
        return {"with": [True, True, True, False], "without": [False, False, True, False]}

    class FakeIndex:
        chunks = ["c"]

    monkeypatch.setattr(CE, "run_suite", run_suite)
    monkeypatch.setattr(CE, "ranking_accuracy", ranking_accuracy)
    monkeypatch.setattr(CC, "evaluate_context_sensitivity", ctx)
    monkeypatch.setattr(IND, "score_task_items", score)
    monkeypatch.setattr(IND, "retrieval_items", retrieval)
    monkeypatch.setattr(KnowledgeIndex, "load", classmethod(lambda cls, *a, **k: FakeIndex()))
    return calls


def test_four_modes_reported_separately(tiny, fake_evaluators):
    m, tok = tiny
    res = IND.evaluate_independent(model=m, tok=tok, device="cpu", n=4, n_boot=200, save=False, log=lambda *a: None)
    assert tuple(res["modes"]) == MODES
    calls = dict(fake_evaluators)
    # neural-only and memory-assisted run with tools blocked; retrieval and tool modes do not
    for k in ("suite", "rank", "reasoning", "math", "ctx", "suite_mem"):
        assert calls[k] is True, k
    assert calls["math_tool"] is False and calls["retrieval"] is False
    no, mem, ret, tool = (res["modes"][k] for k in MODES)
    # no blending: each mode carries exactly its own evaluator's numbers
    assert no["math"]["accuracy"]["mean"] == 0.25 and tool["math"]["accuracy"]["mean"] == 1.0
    assert no["reasoning"]["accuracy"]["mean"] == 0.25
    assert no["conversation"]["overall_pass"]["mean"] == 0.2 and mem["conversation"]["overall_pass"]["mean"] == 0.9
    assert ret["knowledge_pass_with_rag"]["mean"] == 0.75 and ret["knowledge_pass_without_rag"]["mean"] == 0.25
    assert ret["paired_gain"]["mean"] == 0.5
    assert no["ranking"]["acc@1"] == 0.5 and no["ranking"]["acc@1_ci"]["n"] == 10
    assert no["context_sensitivity"]["rank1_ci"]["mean"] == 0.3
    assert set(mem) == {"conversation", "memory"} and set(tool) == {"math", "note"}
    assert "math" not in mem and "math" not in ret and "conversation" not in tool
    assert [c for c, _ in fake_evaluators].count("math_tool") == 1


def test_modes_subset_and_memory_skip(tiny, fake_evaluators):
    m, tok = tiny
    res = IND.evaluate_independent(model=m, tok=tok, device="cpu", n=4, n_boot=50, save=False,
                                   modes=("neural-only",), log=lambda *a: None)
    assert list(res["modes"]) == ["neural-only"]
    assert not any(c in ("math_tool", "retrieval", "suite_mem") for c, _ in fake_evaluators)
    mem_less = FriendLM(ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=32, n_heads=4, n_kv_heads=2,
                                    max_seq_len=64, use_lstm_memory=False)).eval()
    res = IND.evaluate_independent(model=mem_less, tok=tok, device="cpu", n=4, n_boot=50, save=False,
                                   modes=("memory-assisted",), log=lambda *a: None)
    assert "skipped" in res["modes"]["memory-assisted"]


def test_results_saved_to_out_dir(tiny, fake_evaluators, tmp_path):
    m, tok = tiny
    res = IND.evaluate_independent(model=m, tok=tok, device="cpu", n=4, n_boot=50, out_dir=tmp_path,
                                   modes=("tool-assisted",), log=lambda *a: None)
    assert res["_path"].startswith(str(tmp_path)) and list(tmp_path.glob("independent_*.json"))


# ------------------------------------------------------------------------------------------- statistics
def test_bootstrap_ci():
    assert bootstrap_ci([]) == {"mean": None, "lo": None, "hi": None, "n": 0}
    c = bootstrap_ci([1.0] * 30 + [0.0] * 70, n_boot=2000)
    assert c["mean"] == 0.3 and c["lo"] < 0.3 < c["hi"] and c["n"] == 100
    assert 0.18 < c["lo"] < 0.26 and 0.34 < c["hi"] < 0.42
    assert bootstrap_ci([1.0] * 5) == {"mean": 1.0, "lo": 1.0, "hi": 1.0, "n": 5}
    assert bootstrap_ci([0, 1, 1], seed=3) == bootstrap_ci([0, 1, 1], seed=3)
    assert proportion_ci(3, 10) == bootstrap_ci([1.0] * 3 + [0.0] * 7)
