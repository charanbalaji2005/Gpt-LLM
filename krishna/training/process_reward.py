"""Process supervision: deterministic STEP-level rewards for verifiable tasks (no learned judge, no external model).

Outcome reward (selfplay.verify) only says whether the final answer is right; a right answer reached through
wrong steps is rewarded and a nearly right derivation gets 0. Process supervision (Lightman et al. 2023,
"Let's Verify Step by Step") scores the intermediate steps. Here the steps are verified by PROGRAMS, not by a
learned process reward model:

  arithmetic       every written equation "a op b ... = c" must be arithmetically true;
  linear_equation  every written equation in x must be SATISFIED by the true solution x* (an equivalence-
                   preserving step keeps x* a solution; a wrong step usually does not).

Anti-gaming: a step only COUNTS if it is grounded - every number on its left side appears in the prompt or is the
result of an earlier step - so padding the answer with "1 + 1 = 2" earns nothing, and a correct-but-unrelated
equation is neither rewarded nor punished. Steps are capped at `max_steps`.

score(task, text) -> ProcessScore(steps, correct, first_error, score) ; score is None when the domain has no
step checker or the text has no grounded steps (callers then fall back to the outcome reward).
combine(outcome, process, w): (1-w)*outcome + w*process ; a correct final answer whose grounded steps contain an
error is capped below a fully correct derivation.
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_EQ_CHAIN = re.compile(r"[0-9xX+\-*/×÷().\s]+(?:=[0-9xX+\-*/×÷().\s]+)+")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
STEP_DOMAINS = ("arithmetic", "linear_equation")


@dataclass
class ProcessScore:
    steps: int
    correct: int
    first_error: int | None
    score: float | None


def _prep(expr: str) -> str:
    e = expr.replace("×", "*").replace("÷", "/").replace("X", "x")
    e = re.sub(r"(\d)\s*x", r"\1*x", e)                  # 4x -> 4*x
    e = re.sub(r"\)\s*\(", ")*(", e)
    return e.strip()


def safe_eval(expr: str, x: float | None = None) -> float | None:
    """Evaluate + - * / and parentheses over numbers (and x). Anything else -> None. Never calls eval()."""
    try:
        tree = ast.parse(_prep(expr), mode="eval")
    except (SyntaxError, ValueError):
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == "x" and x is not None:
            return float(x)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Div) and b == 0:
                raise ZeroDivisionError
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported")
    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, TypeError, RecursionError):
        return None


def extract_steps(text: str, max_steps: int = 12) -> list[tuple[str, str]]:
    """Equations written in the text, in order (the final 'The answer is N' line is not a step). A chain
    'a = b = c' yields the links (a, b) and (b, c), so every '=' is checked."""
    out = []
    for line in re.split(r"[\n;]|(?<=\.)\s+(?=[A-Z])", text):
        if re.search(r"answer is", line, re.I):
            continue
        for m in _EQ_CHAIN.finditer(line):
            parts = [p.strip().rstrip(".").strip() for p in m.group(0).split("=")]
            for lhs, rhs in zip(parts, parts[1:]):
                if lhs and rhs and _NUM.search(lhs + rhs):
                    out.append((lhs, rhs))
        if len(out) >= max_steps:
            break
    return out[:max_steps]


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def score(task, text: str, max_steps: int = 12) -> ProcessScore:
    if task.domain not in STEP_DOMAINS:
        return ProcessScore(0, 0, None, None)
    known = {float(v) for v in _NUM.findall(task.prompt)}
    steps, correct, first_err = 0, 0, None
    for lhs, rhs in extract_steps(text, max_steps):
        nums = [float(v) for v in _NUM.findall(lhs)]
        grounded = all(abs(v) in {abs(k) for k in known} for v in nums) if nums else False
        if task.domain == "arithmetic":
            if "x" in (lhs + rhs).lower():
                continue
            ok = _close(safe_eval(lhs), safe_eval(rhs))
        else:                                            # linear_equation: x* must satisfy the step
            if "x" not in (lhs + rhs).lower():
                ok = _close(safe_eval(lhs), safe_eval(rhs))
            else:
                ok = _close(safe_eval(lhs, task.answer), safe_eval(rhs, task.answer))
            grounded = grounded or "x" in lhs.lower()
        r = safe_eval(rhs) if "x" not in rhs.lower() else None
        if not grounded:                                 # neither rewarded nor punished, and its result does NOT
            continue                                     # become a known value (else padding could chain itself)
        steps += 1
        if ok:
            correct += 1
            if r is not None:
                known.add(r)
        elif first_err is None:
            first_err = steps
    if steps == 0:
        return ProcessScore(0, 0, None, None)
    return ProcessScore(steps, correct, first_err, correct / steps)


def combine(outcome: float, ps: ProcessScore, weight: float = 0.3) -> float:
    if ps.score is None:
        return outcome
    r = (1 - weight) * outcome + weight * ps.score
    if outcome >= 1.0 and ps.first_error is not None:   # right answer, wrong derivation: never full credit
        r = min(r, 1.0 - weight / 2)
    return r


def reference_steps(task) -> str | None:
    """A correct step-by-step solution (supervised warm-up so the policy learns the step format)."""
    if task.domain == "linear_equation":
        m = re.search(r"(-?\d+)x \+ \((-?\d+)\) = (-?\d+)", task.prompt)
        if not m:
            return None
        a, b, c = (int(v) for v in m.groups())
        return f"{a}x = {c} - ({b}) = {c - b}\nx = {c - b} / {a} = {task.answer}\nThe answer is {task.answer}."
    if task.domain == "arithmetic":
        m = re.search(r"Compute (.+?)\. End", task.prompt)
        if not m:
            return None
        toks = m.group(1).split()
        vals, ops = [int(toks[0])], []
        for i in range(1, len(toks), 2):
            ops.append(toks[i])
            vals.append(int(toks[i + 1]))
        lines = []
        while "*" in ops:                                # precedence: multiplications first, left to right
            i = ops.index("*")
            r = vals[i] * vals[i + 1]
            lines.append(f"{vals[i]} * {vals[i + 1]} = {r}")
            vals[i:i + 2], ops[i:i + 1] = [r], []
        acc = vals[0]
        for o, v in zip(ops, vals[1:]):
            r = acc + v if o == "+" else acc - v
            lines.append(f"{acc} {o} {v} = {r}")
            acc = r
        return "\n".join(lines + [f"The answer is {task.answer}."])
    return None
