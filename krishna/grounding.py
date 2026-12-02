"""Tool Grounding + Response Verification.

Principle: deterministic, VERIFIED tool results are authoritative. The language
model may explain them, but it may not change them. Every check returns a
structured verdict so the evaluation can report

    raw model accuracy        (did FriendLM's own text agree with the tool?)
    system accuracy           (what the user finally saw)

separately - they must never be mixed in the paper.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class ToolOutput:
    """Structured result every tool returns to the engine.
    (Positional order tool, summary, verified, detail, latency_ms kept for old callers.)"""
    tool: str
    summary: str                       # one-line human-readable description
    verified: bool | None = None
    detail: str = ""                   # supporting evidence: verification method, steps, sources
    latency_ms: float = 0.0
    input: str = ""
    status: str = "ok"                 # ok | error | unavailable
    kind: str = ""                     # e.g. arithmetic, derivative, solve
    result: str = ""                   # the machine-readable verified answer
    error: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


ToolResult = ToolOutput


@dataclass
class Verdict:
    ok: bool
    checks: dict = field(default_factory=dict)       # check name -> bool
    reasons: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- math grounding
_NUM = r"-?\d+(?:\.\d+)?(?:/\d+)?"


def _norm(s: str) -> str:
    s = s.replace("**", "^").replace("·", "*").replace("−", "-")
    return re.sub(r"\s+", "", s).lower()


def math_consistent(model_text: str, kind: str, answer: str) -> bool:
    """True iff the model's text states the verified answer and does not end on a different number."""
    ans_main = answer.split("≈")[0].strip()
    if kind == "arithmetic" or re.fullmatch(_NUM, ans_main):
        nums = re.findall(_NUM, model_text.replace(",", ""))
        if not nums:
            return False
        try:
            from fractions import Fraction
            target = Fraction(ans_main)
            return Fraction(nums[-1]) == target          # the final number the model states is the claim
        except (ValueError, ZeroDivisionError):
            return nums[-1] == ans_main
    return _norm(ans_main.replace("+ C", "")) in _norm(model_text)


_CLAIM = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/×x])\s*(-?\d+(?:\.\d+)?)\s*(?:=|equals|is)\s*(-?\d+(?:\.\d+)?)",
                    re.I)
EQUATION = re.compile(r"\d\s*[+\-*/×]\s*\d.{0,12}?(?:=|equals)", re.I)


def false_arithmetic_claims(text: str) -> list[str]:
    """Every 'a op b = c' the reply states is re-computed; returns the false ones.
    A hallucination detector that needs no tool call and applies to ANY task."""
    bad = []
    for a, op, b, c in _CLAIM.findall(text.replace(",", "")):
        a, b, c = float(a), float(b), float(c)
        try:
            v = {"+": a + b, "-": a - b, "*": a * b, "×": a * b, "x": a * b, "X": a * b, "/": a / b}[op]
        except ZeroDivisionError:
            bad.append(f"{a:g} {op} {b:g} (division by zero)")
            continue
        if abs(v - c) > 1e-6 * max(1.0, abs(v)) and not (op == "/" and abs(int(v) - c) < 1e-9):  # allow a // b
            bad.append(f"{a:g} {op} {b:g} = {c:g} (actually {v:g})")
    return bad


def render_math(expr: str, r: ToolResult) -> str:
    """Deterministic, honest answer built only from the verified tool result."""
    if r.kind == "arithmetic":
        return f"{expr.strip()} = {r.result}"
    head = {"solve": "Solution", "derivative": "Derivative", "integral": "Integral",
            "definite_integral": "Definite integral", "ode": "ODE solution"}.get(r.kind, r.kind.replace("_", " ").title())
    return f"{head}: {r.result}"


# ---------------------------------------------------------------- generic checks
def repetition_score(text: str, n: int = 3) -> float:
    """Fraction of repeated word n-grams (0 = none). Catches degenerate loops."""
    w = text.lower().split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
    if len(grams) < 4:
        return 0.0
    c = Counter(grams)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def is_stale_repeat(text: str, query: str, history: list[dict]) -> bool:
    """Same reply as an earlier turn, although the user asked something different."""
    t = text.strip().lower()
    if not t:
        return True
    for i, m in enumerate(history):
        if m["role"] == "assistant" and m["content"].strip().lower() == t:
            prev_q = history[i - 1]["content"].strip().lower() if i > 0 else ""
            if prev_q != query.strip().lower():
                return True
    return False


CODE_LINE = re.compile(r"(?m)^\s*(def |class |#include|public class|function |int main|import |print\(|return |"
                       r"for .+:|while .+:|if .+:|[A-Za-z_]\w*\s*=\s*\S)")


def well_formed(text: str) -> bool:
    """Cheap structural sanity: code fences closed, brackets balanced and correctly nested."""
    if text.count("```") % 2:
        return False
    prose = re.sub(r"```.*?```", "", text, flags=re.S)          # code may legitimately contain anything
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for ch in prose:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def has_code(text: str) -> bool:
    """A real code body, not just an opening fence: fenced block with code-like lines, or bare code lines."""
    blocks = re.findall(r"```[\w+#-]*\n(.*?)(?:```|$)", text, re.S)
    return any(CODE_LINE.search(b) for b in blocks) or bool(CODE_LINE.search(re.sub(r"```.*?```", "", text, flags=re.S)))


def python_syntax_ok(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError line {e.lineno}: {e.msg}"


def verify(text: str, query: str, task: str, history: list[dict], *, wants_code: bool = False,
           identity_query: bool = False, identity_name: str = "", math: ToolResult | None = None) -> Verdict:
    v = Verdict(True)

    def check(name, ok, why):
        v.checks[name] = ok
        if not ok:
            v.ok = False
            v.reasons.append(why)

    check("non_empty", bool(text.strip()), "empty reply")
    check("no_loop", repetition_score(text) < 0.35, "degenerate repetition")
    check("not_stale_repeat", not is_stale_repeat(text, query, history), "same reply as an unrelated earlier turn")
    check("well_formed", well_formed(text), "malformed text (unclosed code fence or unbalanced brackets)")
    if not wants_code and task not in ("code", "dsa"):
        check("no_unrequested_code", "```" not in text, "code block in a reply where no code was asked for")
    wrong = false_arithmetic_claims(text)
    check("no_false_arithmetic", not wrong, f"false arithmetic: {'; '.join(wrong[:3])}")
    if task not in ("math", "reasoning") and not re.search(r"\d", query):
        check("on_topic", not EQUATION.search(text), "equations in a reply to a non-numeric question")
    if math is not None and math.status == "ok" and math.verified:
        check("math_consistent", math_consistent(text, math.kind, math.result),
              f"contradicts verified {math.kind} result {math.result}")
    if wants_code:
        check("contains_code", has_code(text), "code was requested but the reply contains no code")
    if identity_query and identity_name:
        check("identity", identity_name.lower() in text.lower(), f"reply does not identify as {identity_name}")
    return v


UNCERTAIN = ("I'm not confident I can answer that correctly yet - my language model is still small and "
             "under-trained for this kind of request, so I'd rather not guess.")
