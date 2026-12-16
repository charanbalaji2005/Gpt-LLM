"""Regression / acceptance tests for routing, tool grounding, verification, recall and identity.

The engine is driven by a SCRIPTED stand-in for FriendLM that reproduces the failures seen in the
logs ("Total = 17." for 2+2, "Nice, what did you build?" for a code request). These tests check the
SYSTEM behaviour around the model. They say nothing about the model's own accuracy - that must be
measured with `friendlm eval ...` on held-out data after real training.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from krishna import grounding as G
from krishna.router.router import RuleRouter
from krishna.tools.math_engine import solve_query


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    import krishna.tracking as tr
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "state.sqlite")


class ScriptedEngine:
    """Build a KrishnaEngine whose 'model' returns scripted replies, one per call (last one repeats)."""

    @staticmethod
    def make(replies, session="s1"):
        from krishna.engine import KrishnaEngine
        eng = KrishnaEngine(checkpoint=Path("does/not/exist.pt"), online=False, session=session,
                            n_code_candidates=1)
        eng.model = SimpleNamespace(memory=None)
        eng.tok = object()
        eng.index = None
        it = list(replies)
        calls = []

        def fake_generate(query, task, context, memory, on_token=None, seed=None):
            calls.append({"query": query, "task": task, "context": context, "memory": memory, "seed": seed,
                          "on_token": on_token})
            return (it.pop(0) if len(it) > 1 else it[0]), {"tokens": 0}
        eng._generate = fake_generate
        eng.calls = calls
        return eng


# ---------------------------------------------------------------- router
@pytest.mark.parametrize("q,task", [
    ("2+2", "math"), ("10*5", "math"), ("What is 2+2?", "math"), ("Calculate 15 multiplied by 20", "math"),
    ("solve x+5=10", "math"), ("calculate the derivative of x squared", "math"),
    ("Write a Python program to add two numbers", "code"), ("Hi", "friendly"),
    ("What is your name?", "friendly"), ("What is previous chat?", "friendly"),
])
def test_router_tasks(q, task):
    p = RuleRouter().predict(q)
    assert max(p, key=p.get) == task


@pytest.mark.parametrize("q,flag", [("What is your name?", "identity"), ("who are you", "identity"),
                                    ("What is previous chat?", "recall"), ("what was my last question", "recall"),
                                    ("2+2", "bare_expr")])
def test_router_flags(q, flag):
    assert RuleRouter.flags(q)[flag]


def test_bare_expr_not_greedy():
    assert not RuleRouter.flags("I have 2 cats and 3 dogs")["bare_expr"]


# ---------------------------------------------------------------- math NL
@pytest.mark.parametrize("q,kind,answer", [
    ("What is 2+2 in math?", "arithmetic", "4"), ("Calculate 15 multiplied by 20.", "arithmetic", "300"),
    ("Solve x squared minus 5x plus 6 equals zero.", "solve", "x = 2; x = 3"),
    ("Find the derivative of x squared.", "derivative", "2*x"), ("Integrate sin x.", "integral", "-cos(x) + C"),
])
def test_math_natural_language(q, kind, answer):
    r = solve_query(q)
    assert r.kind == kind and r.answer == answer and r.verified


def test_math_never_evals_code():
    from krishna.tools.math_engine import MathError
    assert solve_query("calculate __import__('os').system('echo hi')") is None   # not math: never parsed
    with pytest.raises(MathError):                                                 # reaches parser: rejected
        solve_query("solve __import__('os').system('echo hi') = 0")


# ---------------------------------------------------------------- grounding checks
@pytest.mark.parametrize("text,ok", [("Total = 17.", False), ("Total = 13.", False), ("2 + 2 = 4.", True),
                                     ("The answer is 4", True), ("4 is wrong, it is 22", False)])
def test_math_consistency(text, ok):
    assert G.math_consistent(text, "arithmetic", "4") is ok


def test_repetition_detectors():
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Nice, what did you build?"}]
    assert G.is_stale_repeat("Nice, what did you build?", "write python code", hist)
    assert not G.is_stale_repeat("Nice, what did you build?", "hi", hist)
    assert G.repetition_score("the cat the cat the cat the cat the cat") > 0.35


# ---------------------------------------------------------------- end-to-end system behaviour
@pytest.mark.parametrize("q", ["What is 2+2?", "2+2", "what is 2+2"])
def test_verified_tool_result_is_authoritative(q):
    eng = ScriptedEngine.make(["Total = 17."])
    r = eng.respond(q)
    assert r.raw_model_text == "Total = 17."               # raw model failure stays measurable
    assert r.source == "tool_grounded" and r.text.endswith("= 4")
    assert r.verification["raw_model"]["math_consistent"] is False


def test_consistent_model_answer_is_kept():
    eng = ScriptedEngine.make(["2 + 2 = 4."])
    r = eng.respond("What is 2+2?")
    assert r.text == "2 + 2 = 4." and r.source == "model"


def test_identity_regenerates_then_falls_back():
    eng = ScriptedEngine.make(["A GPU runs many simple calculations in parallel."])
    r = eng.respond("What is your name?")
    assert "Krishna" in r.text and "FriendLM" in r.text and r.source == "identity_fallback"
    assert r.verification["attempts"] == 1 + eng.max_regenerations      # bounded
    assert "Krishna" in (eng.calls[0]["memory"] or "")                   # identity facts given to the model


def test_identity_model_answer_accepted():
    eng = ScriptedEngine.make(["I'm Krishna, powered by FriendLM."])
    assert eng.respond("who are you?").source == "model"


def test_exact_previous_message_recall():
    eng = ScriptedEngine.make(["Hey! What's up?"])
    eng.respond("Hi")
    eng.respond("I am learning CUDA")
    r = eng.respond("what was my previous question?")
    assert r.source == "transcript" and '"I am learning CUDA"' in r.text
    r = eng.respond("What is previous chat?")
    assert "You: Hi" in r.text and "You: I am learning CUDA" in r.text


def test_recall_is_session_isolated():
    a = ScriptedEngine.make(["ok"], session="A")
    a.respond("secret plan alpha")
    b = ScriptedEngine.make(["ok"], session="B")
    assert "alpha" not in b.respond("what did I say earlier?").text


def test_generated_text_is_not_stored_as_fact():
    eng = ScriptedEngine.make(["My name is Bob and I live in Mars."])
    eng.respond("hello")
    assert not any("Bob" in m.text for m in eng.memory.all())


def test_code_request_without_code_is_not_accepted():
    eng = ScriptedEngine.make(["Nice, what did you build?"])
    r = eng.respond("Write a Python program to add two numbers")
    assert r.text != "Nice, what did you build?" and r.source == "abstain"


def test_code_generated_without_sandbox(monkeypatch):
    from krishna.tools import code_sandbox
    monkeypatch.setattr(code_sandbox, "pick_backend",
                        lambda allow_unsafe=False, offline=False: (_ for _ in ()).throw(
                            RuntimeError("No sandbox available.")))
    reply = "```python\na = int(input())\nb = int(input())\nprint(a + b)\n```"
    eng = ScriptedEngine.make([reply])
    r = eng.respond("Write a Python program to add two numbers")
    assert r.text == reply
    assert any(t.status == "unavailable" and "NOT executed" in t.summary for t in r.tools)
    assert any(t.verified and "syntax ok" in t.summary for t in r.tools)


@pytest.mark.parametrize("text,ok", [("```", False), ("```python\n```", False), ("Nice, what did you build?", False),
                                     ("```python\nprint(1 + 2)\n```", True), ("def add(a, b):\n    return a + b", True)])
def test_has_code(text, ok):
    assert G.has_code(text) is ok


def test_python_syntax_error_detected():
    assert not G.python_syntax_ok("def f(:\n  pass")[0]


def test_verified_math_reply_is_not_streamed():
    eng = ScriptedEngine.make(["Total = 17"])
    seen = []
    r = eng.respond("2+2", on_token=seen.append)
    assert eng.calls[0]["on_token"] is None and r.gen_stats["streamed"] is False
    assert r.text.endswith("= 4")


# ---------------------------------------------------------------- advanced math tool
ADV = [
    ("Taylor series of sin(x)", "maclaurin_series", "x**5/120 - x**3/6 + x"),
    ("series of cos(x) at pi order 4", "taylor_series", "(x - pi)**2/2 - 1"),
    ("second derivative of x^4", "derivative_order_2", "12*x**2"),
    ("partial derivative of x^2*y + y^3 with respect to y", "partial_derivative", "x**2 + 3*y**2"),
    ("gradient of x^2*y + y^3", "gradient", "(2*x*y, x**2 + 3*y**2)"),
    ("laplace transform of sin(t)", "laplace_transform", "1/(s**2 + 1)"),
    ("inverse laplace transform of 1/(s^2+1)", "inverse_laplace", "sin(t)"),
    ("sum of k^2 for k from 1 to n", "summation", "n*(2*n**2 + 3*n + 1)/6"),
    ("sum of k from k=1 to 100", "summation", "5050"),
    ("sum of 1/k^2 for k from 1 to infinity", "summation", "pi**2/6"),
    ("solve x^2 - 4 > 0", "inequality", "Union(Interval.open(-oo, -2), Interval.open(2, oo))"),
    ("eigenvectors of [[2,0],[0,3]]", "eigenvectors", "λ=2: [1, 0]; λ=3: [0, 1]"),
    ("prime factorization of 360", "prime_factorization", "2^3 × 3^2 × 5"),
    ("is 97 prime", "primality", "prime"),
    ("gcd of 12 and 18", "gcd", "6"),
    ("lcm of 4, 6", "lcm", "12"),
    ("17 mod 5", "arithmetic", "2"),
]


@pytest.mark.parametrize("q,kind,answer", ADV)
def test_advanced_math(q, kind, answer):
    r = solve_query(q)
    assert (r.kind, r.answer.split(" + O(")[0], r.verified) == (kind, answer, True)


def test_numeric_roots_verified():
    r = solve_query("roots of x^5 - x - 1")
    assert r.kind == "numeric_roots" and r.verified and r.answer.startswith("1.167303978")


@pytest.mark.parametrize("q", [q for q, _, _ in ADV])
def test_advanced_math_routed_to_math(q):
    p = RuleRouter().predict(q)
    assert max(p, key=p.get) == "math"


def test_advanced_math_rejects_code():
    from krishna.tools.math_engine import MathError
    with pytest.raises(MathError):
        solve_query("gradient of __import__('os').getcwd()")


# ---------------------------------------------------------------- hallucinated arithmetic (observed 2026-12-02)
@pytest.mark.parametrize("text,n_bad", [
    ("808 UI layout. I48 - 77 equals8080. (780 - 878 = 778)", 2), ("51 + 778 equals 8681.", 1),
    ("4031 / 91 equals 4.", 1), ("2 + 2 = 4.", 0), ("Total = 27 + 98 = 125. Each gets 125 // 7 = 17.", 0),
    ("Hey! What's up?", 0)])
def test_false_arithmetic_claims(text, n_bad):
    assert len(G.false_arithmetic_claims(text)) == n_bad


@pytest.mark.parametrize("q,reply", [("hi", "51 + 778 equals 8681."), ("ih", "808 UI layout. I48 - 77 equals8080.")])
def test_hallucinated_math_in_chat_rejected(q, reply):
    eng = ScriptedEngine.make([reply])
    r = eng.respond(q)
    assert r.source == "abstain" and r.text == G.UNCERTAIN


def test_wrong_equation_with_right_final_number_grounded():
    eng = ScriptedEngine.make(["4031 / 91 equals 4."])
    r = eng.respond("2+2")
    assert r.source == "tool_grounded" and r.text == "2+2 = 4"


@pytest.mark.parametrize("text,ok", [
    ("62)\n```python\ndef reverse(aack is triting tests in FriendLM. Is a CUDA kernel on GitHub?", False),
    ("(1555 - 648 =t e8555.", False), ("Sure (it works).", True), ("```python\nprint((1)\n```", True)])
def test_well_formed(text, ok):
    assert G.well_formed(text) is ok


def test_garbled_regeneration_not_accepted():
    eng = ScriptedEngine.make(["5 = UI layout. I85 - 94855. (1555 - 648 =t e8555.",
                               "62)\n```python\ndef reverse(aack is triting tests"])
    assert eng.respond("ih").source == "abstain"


# ---------------------------------------------------------------- website content engine
from krishna.tools import web_search as W  # noqa: E402


@pytest.mark.parametrize("q,mode,key,val", [
    ("summarize https://en.wikipedia.org/wiki/CUDA", "read", "url", "https://en.wikipedia.org/wiki/CUDA"),
    ("read https://docs.python.org/3/tutorial/ what are lists?", "read", "query", "what are lists"),
    ("search list comprehension on docs.python.org", "site", "site", "docs.python.org"),
    ("find binary search site:geeksforgeeks.org", "site", "site", "geeksforgeeks.org"),
    ("latest news about ISRO", "search", "query", "latest news about ISRO"),
])
def test_parse_web_request(q, mode, key, val):
    r = W.parse_web_request(q)
    assert r["mode"] == mode and r[key] == val


@pytest.mark.parametrize("url", ["http://localhost:8000/", "http://127.0.0.1/", "http://192.168.1.1/admin",
                                 "file:///C:/Windows/win.ini", "ftp://example.com/"])
def test_read_url_blocks_private_targets(url):
    assert not W.is_public_url(url)
    with pytest.raises(ValueError):
        W.read_url(url)
