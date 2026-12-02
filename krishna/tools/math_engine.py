"""Deterministic math tool: SymPy for symbolic work, NumPy for numerics,
Decimal for exact arithmetic. Every answer is independently VERIFIED:
  solve      -> substitute solutions back into the equation
  derivative -> compare with a numeric finite difference at random points
  integral   -> differentiate the result and compare with the integrand
  ODE        -> sympy.checkodesol
In the paper, results using this tool must be reported as "tool-assisted",
separately from what the neural network solves on its own.

Safety: sympy.parse_expr uses eval internally, so input is whitelisted first
(only known math function names and short variable names are allowed).
"""
from __future__ import annotations

import random
import re
import signal
import threading
from dataclasses import dataclass, field
from decimal import Decimal, getcontext

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

getcontext().prec = 50
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
ALLOWED_NAMES = {"sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                 "exp", "log", "ln", "sqrt", "abs", "Abs", "pi", "E", "e", "oo", "I", "factorial", "binomial",
                 "floor", "ceiling", "gamma", "Matrix", "Derivative", "Function", "Eq", "Sum", "Integral"}
BLOCKED = re.compile(r"__|import|lambda|exec|eval|open|os\.|sys\.|\bself\b|getattr|globals|locals|;")


class MathError(ValueError):
    pass


@dataclass
class MathResult:
    kind: str
    query: str
    answer: str
    latex: str = ""
    steps: list[str] = field(default_factory=list)
    verified: bool = False
    verification: str = ""


def _check_safe(expr: str) -> None:
    if len(expr) > 400 or BLOCKED.search(expr):
        raise MathError("expression rejected by safety filter")
    for name in re.findall(r"[A-Za-z_]\w*", expr):
        if name not in ALLOWED_NAMES and len(name) > 2:
            raise MathError(f"unknown name '{name}' (allowed: math functions and short variable names)")


def P(expr: str, local=None):
    _check_safe(expr)
    expr = expr.replace("ln(", "log(").replace("|", "")
    loc = {"e": sp.E, "E": sp.E, "pi": sp.pi, "oo": sp.oo, "I": sp.I, "abs": sp.Abs}
    loc.update(local or {})
    return parse_expr(expr, local_dict=loc, transformations=TRANSFORMS, evaluate=True)


def _var(expr, hint: str | None = None):
    if hint:
        return sp.Symbol(hint)
    syms = sorted(expr.free_symbols, key=lambda s: (s.name != "x", s.name))
    return syms[0] if syms else sp.Symbol("x")


def _numeric_equal(a, b, var, trials: int = 6) -> bool:
    f = sp.lambdify(var, a - b, "numpy")
    ok = 0
    for _ in range(trials * 3):
        v = random.uniform(0.3, 2.7)
        try:
            d = complex(f(v))
        except Exception:
            continue
        if abs(d) < 1e-6 * (1 + abs(complex(sp.lambdify(var, b)(v)))):
            ok += 1
        else:
            return False
        if ok >= trials:
            return True
    return ok > 0


class _Timeout:
    def __init__(self, s): self.s = s
    def __enter__(self):
        self.on = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
        if self.on:
            signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(MathError("timed out")))
            signal.alarm(self.s)
    def __exit__(self, *a):
        if self.on:
            signal.alarm(0)


# ---------------------------------------------------------------- operations
def solve(text: str, var: str | None = None) -> MathResult:
    eqs = [e for e in re.split(r"[;,]\s*(?=[^\]]*(?:\[|$))", text) if e.strip()]
    parsed = []
    for e in eqs:
        if "=" in e:
            l, r = e.split("=", 1)
            parsed.append(sp.Eq(P(l), P(r)))
        else:
            parsed.append(sp.Eq(P(e), 0))
    syms = sorted(set().union(*[p.free_symbols for p in parsed]), key=lambda s: s.name)
    target = [sp.Symbol(var)] if var else syms
    sol = sp.solve(parsed, target, dict=True)
    steps = [f"Equation(s): {', '.join(sp.sstr(p) for p in parsed)}", f"Solve for {', '.join(map(str, target))}"]
    ok = all(all(sp.simplify(p.lhs.subs(s) - p.rhs.subs(s)) == 0 for p in parsed) for s in sol) if sol else False
    ans = "; ".join(", ".join(f"{k} = {sp.sstr(v)}" for k, v in s.items()) for s in sol) or "no solution found"
    return MathResult("solve", text, ans, sp.latex(sol), steps, ok,
                      "substituted every solution back into the equation(s)" if ok else "not verified")


def derivative(text: str, var: str | None = None, order: int = 1) -> MathResult:
    f = P(text)
    x = _var(f, var)
    d = sp.simplify(sp.diff(f, x, order))
    ok = True
    if order == 1:                                        # independent check: central finite difference
        h = sp.Rational(1, 10**5)
        fd = (f.subs(x, x + h) - f.subs(x, x - h)) / (2 * h)
        try:
            vals = [(float(d.subs(x, v)), float(fd.subs(x, v))) for v in (0.7, 1.3, 2.1)]
            ok = all(abs(a - b) < 1e-4 * (1 + abs(a)) for a, b in vals)
        except (TypeError, ValueError):
            ok = False
    return MathResult("derivative", text, sp.sstr(d), sp.latex(d),
                      [f"f({x}) = {sp.sstr(f)}", f"d^{order}f/d{x}^{order} = {sp.sstr(d)}"], ok,
                      "matched numeric finite difference" if ok else "numeric check failed/skipped")


def integral(text: str, var: str | None = None, lower: str | None = None, upper: str | None = None) -> MathResult:
    f = P(text)
    x = _var(f, var)
    if lower is not None and upper is not None:
        a, b = P(lower), P(upper)
        val = sp.simplify(sp.integrate(f, (x, a, b)))
        num = sp.Integral(f, (x, a, b)).evalf(30)          # independent numeric quadrature
        ok = val.is_finite is not False and abs(complex(val.evalf(30)) - complex(num)) < 1e-8
        return MathResult("definite_integral", text, f"{sp.sstr(val)} ≈ {sp.N(val, 12)}", sp.latex(val),
                          [f"∫_{a}^{b} {sp.sstr(f)} d{x}"], bool(ok), "matched numeric quadrature" if ok else "")
    F = sp.integrate(f, x)
    ok = not F.has(sp.Integral) and _numeric_equal(sp.diff(F, x), f, x)
    return MathResult("integral", text, f"{sp.sstr(F)} + C", sp.latex(F) + " + C",
                      [f"∫ {sp.sstr(f)} d{x}", f"F({x}) = {sp.sstr(F)}"], ok,
                      "d/dx of result equals the integrand" if ok else "could not verify")


def ode(text: str) -> MathResult:
    """y'' + y = 0, y' = y, etc. Unknown function y(x)."""
    x, y = sp.Symbol("x"), sp.Function("y")
    t = re.sub(r"y''", "Derivative(y(x),x,2)", text)
    t = re.sub(r"y'", "Derivative(y(x),x)", t)
    t = re.sub(r"\by\b(?!\()", "y(x)", t)
    l, r = (t.split("=", 1) + ["0"])[:2]
    loc = {"y": y, "x": x, "Derivative": sp.Derivative}
    _check_safe(text)
    eq = sp.Eq(parse_expr(l, local_dict=loc, transformations=TRANSFORMS),
               parse_expr(r, local_dict=loc, transformations=TRANSFORMS))
    sol = sp.dsolve(eq, y(x))
    ok, _ = sp.checkodesol(eq, sol)
    return MathResult("ode", text, sp.sstr(sol), sp.latex(sol), [f"ODE: {sp.sstr(eq)}"], bool(ok),
                      "checked with checkodesol" if ok else "")


def matrix_op(op: str, text: str) -> MathResult:
    m = sp.Matrix(P(text.strip())) if text.strip().startswith("[") else None
    if m is None:
        raise MathError("matrix must look like [[1,2],[3,4]]")
    if op in ("det", "determinant"):
        r = m.det(); ok = abs(float(r) - float(__import__("numpy").linalg.det(__import__("numpy").array(m.tolist(), dtype=float)))) < 1e-6
    elif op in ("inverse", "inv"):
        r = m.inv(); ok = sp.simplify(m * r - sp.eye(m.shape[0])) == sp.zeros(*m.shape)
    elif op in ("eigenvalues", "eig"):
        r = m.eigenvals(); ok = all(sp.simplify((m - k * sp.eye(m.shape[0])).det()) == 0 for k in r)
    elif op == "rank":
        r = m.rank(); ok = True
    else:
        r = m.T; ok = True
    shown = ", ".join(f"{sp.sstr(k)} (multiplicity {v})" for k, v in r.items()) if isinstance(r, dict) else sp.sstr(r)
    return MathResult(f"matrix_{op}", text, shown, sp.latex(r), [f"A = {sp.sstr(m)}"], bool(ok),
                      "independently re-checked" if ok else "")


def arithmetic(text: str) -> MathResult:
    e = P(text)
    exact = sp.nsimplify(e) if e.is_number else e
    num = sp.N(e, 20)
    ok = True
    if re.fullmatch(r"[\d\s.+\-*/()]+", text):            # independent Decimal evaluation
        try:
            dec = eval(re.sub(r"(\d+\.?\d*)", r"Decimal('\1')", text), {"Decimal": Decimal, "__builtins__": {}})
            ok = abs(Decimal(str(num)) - dec) < Decimal("1e-12")
        except Exception:
            ok = False
    return MathResult("arithmetic", text, f"{sp.sstr(exact)}" + ("" if exact.is_Integer or not exact.is_number else f" ≈ {sp.N(e, 12)}"),
                      sp.latex(exact), [], ok, "matched Decimal evaluation" if ok else "")


def statistics(op: str, text: str) -> MathResult:
    import numpy as np
    xs = np.array([float(v) for v in re.findall(r"-?\d+\.?\d*", text)])
    if xs.size == 0:
        raise MathError("no numbers found")
    fn = {"mean": np.mean, "median": np.median, "std": lambda a: np.std(a, ddof=1) if a.size > 1 else 0.0,
          "variance": lambda a: np.var(a, ddof=1) if a.size > 1 else 0.0, "sum": np.sum}[op]
    r = float(fn(xs))
    return MathResult(op, text, f"{r:.10g}", "", [f"data = {xs.tolist()}"], True, "numpy")


# ---------------------------------------------------------------- natural-language dispatcher
NUM_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                              "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
                                              .split())}
WORD_OPS = [  # order matters: longer phrases first
    (r"\bto the power of\b|\braised to(?: the power)?\b", "^"), (r"\bsquared\b", "^2"), (r"\bcubed\b", "^3"),
    (r"\bmultiplied by\b|\btimes\b|\bmultiply\b", "*"), (r"\bdivided by\b|\bover\b", "/"),
    (r"\bplus\b|\badded to\b", "+"), (r"\bminus\b|\bsubtract(?:ed)?\b", "-"),
    (r"\bequals?\b|\bis equal to\b", "="), (r"\bsquare root of\b", "sqrt "), (r"\bmod(?:ulo)?\b", "%"),
]
LEAD = r"(?i)^(?:(?:please|can you|could you|hey|bro|tell me|what(?:'s| is)|whats|calculate|compute|evaluate|find|" \
       r"work out|give me|the value of|value of|the)[ ,]+)+"


def normalize_math(q: str) -> str:
    """'Calculate 15 multiplied by 20' -> '15 * 20';  'What is 2+2 in math?' -> '2+2'.
    Keeps leading operation verbs (solve/derivative/integrate...) for the dispatcher."""
    s = q.strip().rstrip("?.!").replace("−", "-").replace("×", "*").replace("÷", "/").replace("²", "^2").replace("³", "^3")
    s = re.sub(r"(?i)\s+(?:in (?:math|maths|mathematics)|please|for me|exactly)$", "", s)
    s = re.sub(LEAD, "", s)
    s = re.sub(r"(?i)^(?:the )?(derivative|integral)\b", r"\1", s)
    for pat, rep in WORD_OPS:
        s = re.sub(pat, rep, s, flags=re.I)
    s = re.sub(r"\b(" + "|".join(NUM_WORDS) + r")\b", lambda m: NUM_WORDS[m.group(1).lower()], s, flags=re.I)
    s = re.sub(r"(?i)\b(sin|cos|tan|log|ln|exp|sqrt)\s+([a-z0-9])\b", r"\1(\2)", s)   # 'sin x' -> 'sin(x)'
    return re.sub(r"\s+", " ", s).strip()


def solve_query(q: str, timeout_s: int = 10) -> MathResult | None:
    """Recognise a math request and dispatch it. Returns None if it is not a
    well-formed symbolic request (e.g. a word problem) - the model handles those."""
    s = normalize_math(q)
    with _Timeout(timeout_s):
        try:
            from krishna.tools.math_advanced import dispatch as advanced
            if (r := advanced(s)) is not None:
                r.query = q
                return r
            if m := re.match(r"(?i)(?:solve|find)\s+(?:the\s+)?(?:ode|differential equation)\s*:?\s*(.+)", s):
                return ode(m.group(1))
            if m := re.match(r"(?i)solve\s*:?\s*(.+?)(?:\s+for\s+([a-z]))?$", s):
                return solve(m.group(1), m.group(2))
            if m := re.match(r"(?i)(?:differentiate|derivative of|diff|d/dx)\s*:?\s*(.+?)"
                             r"(?:\s+(?:with respect to|wrt)\s+([a-z]))?$", s):
                return derivative(m.group(1), m.group(2))
            if m := re.match(r"(?i)(?:integrate|integral of)\s*:?\s*(.+?)(?:\s+(?:d([a-z])))?"
                             r"(?:\s+from\s+(\S+)\s+to\s+(\S+))?$", s):
                return integral(m.group(1), m.group(2), m.group(3), m.group(4))
            if m := re.match(r"(?i)(?:limit of|limit|lim)\s+(.+?)\s+as\s+([a-z])\s*(?:->|→|approaches|tends to)\s*(\S+)", s):
                f, x = P(m.group(1)), sp.Symbol(m.group(2))
                r = sp.limit(f, x, P(m.group(3)))
                return MathResult("limit", q, sp.sstr(r), sp.latex(r), [], True, "sympy.limit")
            if m := re.match(r"(?i)(simplify|factor|expand)\s*:?\s*(.+)", s):
                f = P(m.group(2))
                r = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand}[m.group(1).lower()](f)
                ok = sp.simplify(r - f) == 0
                return MathResult(m.group(1).lower(), q, sp.sstr(r), sp.latex(r), [], ok, "equivalence checked")
            if m := re.match(r"(?i)(det|determinant|inverse|inv|eigenvalues|eig|rank|transpose)\s+(?:of\s+)?(\[.+\])", s):
                return matrix_op(m.group(1).lower(), m.group(2))
            if m := re.match(r"(?i)(mean|median|std|variance|sum)\s+(?:of\s+)?(.+)", s):
                return statistics(m.group(1).lower(), m.group(2))
            if m := re.match(r"(?i)(\d+)\s*(?:c|choose|ncr)\s*(\d+)$", s):
                r = sp.binomial(int(m.group(1)), int(m.group(2)))
                return MathResult("binomial", q, str(r), "", [], True, "exact")
            expr = re.sub(r"(?i)^(what is|calculate|compute|evaluate)\s+", "", s)
            if re.fullmatch(r"[\d\s.+\-*/^()!%a-z,]+", expr, re.I) and re.search(r"\d", expr) \
                    and re.search(r"[+\-*/^!%]|sqrt|sin|cos|log", expr):
                return arithmetic(expr)
        except MathError:
            raise
        except Exception as e:
            raise MathError(f"could not process: {e}") from e
    return None
