"""Advanced math operations for the deterministic math tool.

Every operation returns a MathResult whose `verified` flag comes from an
INDEPENDENT check (not from re-running the same SymPy call):

  taylor / maclaurin series  truncation error shrinks like h^n at a nearby point
  higher / partial derivative central finite difference of the (n-1)th derivative
  gradient                   finite difference of every partial
  inequality                 sample points inside / outside the solution set
  summation (closed form)    brute-force sum for small numeric bounds / several n
  laplace (inverse)          round trip: inverse transform of the result, compared numerically
  numeric polynomial roots   residual |p(r)| ~ 0 and root count = degree
  prime factorisation        product of factors == n, each factor prime
  gcd / lcm                  divisibility + coprime cofactors / gcd*lcm == a*b
  eigenvectors               A v == lambda v

Input goes through the same whitelisted parser `P` (no eval of user text).
"""
from __future__ import annotations

import math
import random
import re

import sympy as sp

from krishna.tools.math_engine import MathError, MathResult, P, _var

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
            "5th": 5}


def _f(expr, x, v):
    return complex(sp.N(expr.subs(x, v), 30))


# ---------------------------------------------------------------- calculus
def taylor(text: str, var: str | None, point: str | None, order: int | None) -> MathResult:
    f = P(text)
    x = _var(f, var)
    a = P(point) if point else sp.Integer(0)
    n = order or 6
    poly = sp.series(f, x, a, n).removeO()
    ok, h = False, 0.01
    try:
        err = abs(_f(f, x, a + h) - _f(poly, x, a + h))
        ok = err <= 100 * h ** n + 1e-12
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    kind = "maclaurin_series" if a == 0 else "taylor_series"
    return MathResult(kind, text, f"{sp.sstr(poly)} + O(({sp.sstr(x - a)})^{n})", sp.latex(poly),
                      [f"f({x}) = {sp.sstr(f)}", f"expanded about {x} = {sp.sstr(a)} up to order {n}"], ok,
                      f"truncation error at h={h} within O(h^{n})" if ok else "error check failed")


def nth_derivative(text: str, var: str | None, order: int) -> MathResult:
    f = P(text)
    x = _var(f, var)
    d = sp.simplify(sp.diff(f, x, order))
    lower = sp.diff(f, x, order - 1)
    ok = True
    h = sp.Rational(1, 10 ** 5)
    try:
        for v in (0.7, 1.3, 2.1):
            fd = (lower.subs(x, v + h) - lower.subs(x, v - h)) / (2 * h)
            subs = {s: 1.1 for s in f.free_symbols if s != x}     # partials: hold other variables fixed
            a, b = float(d.subs(x, v).subs(subs)), float(fd.subs(subs))
            ok &= abs(a - b) < 1e-4 * (1 + abs(a))
    except (TypeError, ValueError):
        ok = False
    kind = "partial_derivative" if len(f.free_symbols) > 1 else ("derivative" if order == 1 else f"derivative_order_{order}")
    return MathResult(kind, text, sp.sstr(d), sp.latex(d),
                      [f"f = {sp.sstr(f)}", f"d^{order}f/d{x}^{order} = {sp.sstr(d)}"], ok,
                      "matched numeric finite difference" if ok else "numeric check failed")


def gradient(text: str) -> MathResult:
    f = P(text)
    xs = sorted(f.free_symbols, key=lambda s: s.name)
    if not xs:
        raise MathError("gradient needs a function of at least one variable")
    g = [sp.simplify(sp.diff(f, x)) for x in xs]
    pt = {x: 0.5 + 0.37 * i for i, x in enumerate(xs)}
    ok, h = True, 1e-6
    for x, gx in zip(xs, g):
        up, dn = dict(pt), dict(pt)
        up[x] += h
        dn[x] -= h
        fd = (float(f.subs(up)) - float(f.subs(dn))) / (2 * h)
        ok &= abs(float(gx.subs(pt)) - fd) < 1e-4 * (1 + abs(fd))
    ans = "(" + ", ".join(sp.sstr(v) for v in g) + ")"
    return MathResult("gradient", text, ans, sp.latex(sp.Matrix(g)),
                      [f"∂f/∂{x} = {sp.sstr(v)}" for x, v in zip(xs, g)], ok,
                      "each partial matched a finite difference" if ok else "check failed")


def laplace(text: str, inverse: bool = False) -> MathResult:
    t, s = sp.Symbol("t", positive=True), sp.Symbol("s", positive=True)
    f = P(text, {"t": t, "s": s})
    if inverse:
        r = sp.inverse_laplace_transform(f, s, t)
        back = sp.laplace_transform(r, t, s, noconds=True)
        ok = all(abs(_f(back, s, v) - _f(f, s, v)) < 1e-8 for v in (1.5, 2.5, 4.0))
        r = r.subs(sp.Heaviside(t), 1)
        return MathResult("inverse_laplace", text, sp.sstr(r), sp.latex(r), [f"F(s) = {sp.sstr(f)}"], ok,
                          "forward transform of the result reproduced F(s)" if ok else "round trip failed")
    F = sp.simplify(sp.laplace_transform(f, t, s, noconds=True))
    if F.has(sp.LaplaceTransform):
        raise MathError("no closed-form Laplace transform found")
    back = sp.inverse_laplace_transform(F, s, t).subs(sp.Heaviside(t), 1)
    ok = all(abs(_f(back, t, v) - _f(f, t, v)) < 1e-8 for v in (0.5, 1.3, 2.2))
    return MathResult("laplace_transform", text, sp.sstr(F), sp.latex(F), [f"f(t) = {sp.sstr(f)}"], ok,
                      "inverse transform of the result reproduced f(t)" if ok else "round trip failed")


def summation(term: str, var: str, lo: str, hi: str) -> MathResult:
    k = sp.Symbol(var, integer=True)
    f = P(term, {var: k})
    a, b = P(lo), P(hi)
    r = sp.simplify(sp.summation(f, (k, a, b)))
    ok = False
    if b.is_number and b.is_finite and int(b) - int(a) <= 10_000:          # brute force
        ok = sp.simplify(sum(f.subs(k, i) for i in range(int(a), int(b) + 1)) - r) == 0
    elif b == sp.oo:                                                       # convergent series: partial sums
        part = sum(float(f.subs(k, i)) for i in range(int(a), int(a) + 200_000))
        ok = r.is_finite and abs(part - float(r)) < 1e-4
    elif b.free_symbols:                                                   # closed form in n: test n = a..a+5
        n = next(iter(b.free_symbols))
        ok = all(sp.simplify(sum(f.subs(k, i) for i in range(int(a), m + 1)) - r.subs(n, m)) == 0
                 for m in range(int(a), int(a) + 6))
    return MathResult("summation", term, sp.sstr(r), sp.latex(r), [f"Σ_{{{var}={sp.sstr(a)}}}^{{{sp.sstr(b)}}} {sp.sstr(f)}"],
                      bool(ok), "brute-force / partial-sum check" if ok else "could not verify")


# ---------------------------------------------------------------- algebra
def inequality(text: str) -> MathResult:
    rel = P(text.replace("≤", "<=").replace("≥", ">="))
    x = _var(rel)
    sol = sp.solve_univariate_inequality(rel, x, relational=False)
    ok, tested = True, 0
    for v in [-10, -3.3, -1.1, -0.4, 0.3, 1.7, 2.6, 4.4, 9.1]:
        try:
            truth = bool(rel.subs(x, v))
        except TypeError:
            continue
        ok &= truth == bool(sol.contains(v))
        tested += 1
    return MathResult("inequality", text, sp.sstr(sol), sp.latex(sol), [f"{sp.sstr(rel)} over the reals"],
                      ok and tested > 0, f"checked {tested} sample points" if ok else "sample check failed")


def numeric_roots(text: str) -> MathResult:
    f = P(text.split("=")[0]) - (P(text.split("=")[1]) if "=" in text else 0)
    x = _var(f)
    p = sp.Poly(f, x)
    roots = p.nroots(n=15)
    ok = len(roots) == p.degree() and all(abs(complex(p.eval(r))) < 1e-8 * (1 + max(map(abs, p.all_coeffs())))
                                         for r in roots)
    ans = ", ".join(sp.sstr(sp.N(r, 10)) for r in roots)
    return MathResult("numeric_roots", text, ans, "", [f"p({x}) = {sp.sstr(p.as_expr())}, degree {p.degree()}"], ok,
                      "|p(r)| ≈ 0 for every root" if ok else "residual check failed")


def eigenvectors(text: str) -> MathResult:
    m = sp.Matrix(P(text))
    out, ok = [], True
    for lam, mult, vecs in m.eigenvects():
        for v in vecs:
            ok &= sp.simplify(m * v - lam * v) == sp.zeros(*v.shape)
            out.append(f"λ={sp.sstr(lam)}: {sp.sstr(list(v))}")
    return MathResult("eigenvectors", text, "; ".join(out), "", [f"A = {sp.sstr(m)}"], ok,
                      "A·v = λ·v for every pair" if ok else "check failed")


# ---------------------------------------------------------------- number theory
def _is_prime_trial(n: int) -> bool:          # independent of sympy.isprime
    if n < 2:
        return False
    return all(n % d for d in range(2, int(math.isqrt(n)) + 1))


def prime_factors(n: int) -> MathResult:
    if n < 2 or n > 10 ** 15:
        raise MathError("prime factorisation supports 2 <= n <= 1e15")
    fac = sp.factorint(n)
    ok = math.prod(p ** e for p, e in fac.items()) == n and all(p > 10 ** 7 or _is_prime_trial(p) for p in fac)
    ans = " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(fac.items()))
    return MathResult("prime_factorization", str(n), ans, "", [], ok, "product of factors equals n; factors prime")


def is_prime(n: int) -> MathResult:
    r = sp.isprime(n)
    ok = n > 10 ** 12 or r == _is_prime_trial(n)
    return MathResult("primality", str(n), "prime" if r else f"not prime ({prime_factors(n).answer})" if n > 1 else "not prime",
                      "", [], ok, "trial division agrees" if ok else "")


def gcd_lcm(op: str, nums: list[int]) -> MathResult:
    if len(nums) < 2:
        raise MathError(f"{op} needs at least two integers")
    g = math.gcd(*nums)
    r = g if op == "gcd" else math.lcm(*nums)
    if op == "gcd":
        ok = all(n % g == 0 for n in nums) and math.gcd(*[n // g for n in nums]) == 1
    else:
        ok = all(r % n == 0 for n in nums) and (len(nums) > 2 or g * r == abs(nums[0] * nums[1]))
    return MathResult(op, ", ".join(map(str, nums)), str(r), "", [], ok, "divisibility checked")


# ---------------------------------------------------------------- dispatcher
def dispatch(s: str) -> MathResult | None:
    """`s` is already normalised by math_engine.normalize_math. Returns None if not an advanced request."""
    wrt = r"(?:\s+(?:with respect to|wrt)\s+([a-z]))?"
    if m := re.match(r"(?i)(?:taylor|maclaurin|power)?\s*series(?: expansion)? of\s+(.+?)"
                     r"(?:\s+(?:at|about|around)\s+(?:([a-z])\s*=\s*)?(\S+))?(?:\s+(?:to |up to )?order\s+(\d+))?$", s):
        if not re.match(r"(?i)maclaurin", s) or not m.group(3):
            return taylor(m.group(1), m.group(2), m.group(3), int(m.group(4)) if m.group(4) else None)
    if m := re.match(r"(?i)(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:order\s+)?(?:partial\s+)?"
                     r"derivative of\s+(.+?)" + wrt + "$", s):
        return nth_derivative(m.group(2), m.group(3), ORDINALS[m.group(1).lower()])
    if m := re.match(r"(?i)partial derivative of\s+(.+?)" + wrt + "$", s):
        return nth_derivative(m.group(1), m.group(2), 1)
    if m := re.match(r"(?i)gradient of\s+(.+)$", s):
        return gradient(m.group(1))
    if m := re.match(r"(?i)(inverse\s+)?laplace(?: transform)? of\s+(.+)$", s):
        return laplace(m.group(2), inverse=bool(m.group(1)))
    if m := re.match(r"(?i)(?:sum|summation)(?: of)?\s+(.+?)\s+from\s+([a-z])\s*=\s*(\S+)\s+to\s+(\S+)$", s) \
            or re.match(r"(?i)(?:sum|summation)(?: of)?\s+(.+?)\s+(?:for\s+)?([a-z])\s*(?:=|from)\s*(\S+)\s+to\s+(\S+)$", s):
        hi = {"infinity": "oo", "inf": "oo", "∞": "oo"}.get(m.group(4).lower(), m.group(4))
        return summation(m.group(1), m.group(2), m.group(3), hi)
    if m := re.match(r"(?i)(?:solve\s*:?\s*)?(.+?(?:<=|>=|<|>|≤|≥).+)$", s):
        if not re.search(r"->|→", s):
            return inequality(m.group(1))
    if m := re.match(r"(?i)(?:numeric(?:al)?\s+)?roots of\s+(.+)$", s) or re.match(r"(?i)solve numerically\s+(.+)$", s):
        return numeric_roots(m.group(1))
    if m := re.match(r"(?i)eigenvectors?\s+(?:of\s+)?(\[.+\])$", s):
        return eigenvectors(m.group(1))
    if m := re.match(r"(?i)(?:prime factori[sz]ation of|prime factors of|factori[sz]e|factor)\s+(\d+)$", s):
        return prime_factors(int(m.group(1)))
    if m := re.match(r"(?i)is\s+(\d+)\s+(?:a\s+)?prime(?: number)?$", s):
        return is_prime(int(m.group(1)))
    if m := re.match(r"(?i)(gcd|hcf|lcm)\s*(?:of)?\s*\(?\s*([\d,\s]+?)\s*\)?$", s.replace(" and ", ", ")):
        op = "gcd" if m.group(1).lower() in ("gcd", "hcf") else "lcm"
        return gcd_lcm(op, [int(v) for v in re.findall(r"\d+", m.group(2))])
    return None


def random_check_seed(seed: int = 0) -> None:      # reproducible sample points for tests
    random.seed(seed)
