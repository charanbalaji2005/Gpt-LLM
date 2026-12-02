"""Causal (spec 10) and abstract (spec 11) reasoning environments with verifiable answers.

All entities are invented symbols (Zorb, Quell, ...), so a correct answer cannot come from memorised world facts:
these tasks measure reasoning, separately from factual recall. Each generator returns a selfplay.Task, so the same
checkers, RLVR and self-play machinery apply.

Causal: structural causal models over boolean variables with known mechanisms.
  causal_intervention   do(X=v): what is Y?            (downstream propagation, intervention != observation)
  causal_counterfactual observed world + "had X been v", with fixed exogenous noise (abduction-action-prediction)
  causal_confounding    X and Y share a cause Z: does forcing X change Y?  (correlation is not causation)
  temporal_order        events with before/after constraints: which happened first?
Abstract:
  analogy               a:b :: c:?  over invented symbol transformations
  sequence_pattern      arithmetic / geometric / alternating / Fibonacci-like continuation
  rule_induction        infer a string rule from examples, apply it to a new input (rules can be COMPOSED)
  abduction             which single cause explains all observations, given rules
  constraint_csp        assign values to variables under not-equal / less-than constraints (unique solution)
Compositional generalisation: `rule_induction` composes two primitive rules; HELDOUT_COMPOSITIONS are never
generated for training and are used only by `heldout_tasks`.
"""
from __future__ import annotations

import itertools
import random

from krishna.training.selfplay import Task

SYMS = ["Zorb", "Quell", "Mirt", "Vosk", "Plin", "Drax", "Tull", "Seph", "Nox", "Kreb", "Wim", "Jorl"]
CAUSAL = ["causal_intervention", "causal_counterfactual", "causal_confounding", "temporal_order"]
ABSTRACT = ["analogy", "sequence_pattern", "rule_induction", "abduction", "constraint_csp"]

PRIMS = {"reverse": lambda s: s[::-1], "double": lambda s: "".join(c * 2 for c in s),
         "shift": lambda s: "".join(chr((ord(c) - 97 + 1) % 26 + 97) for c in s),
         "drop_first": lambda s: s[1:], "upper_last": lambda s: s[:-1] + s[-1].upper() if s else s}
HELDOUT_COMPOSITIONS = {("shift", "reverse"), ("double", "drop_first")}
_ALL_COMP = [(a, b) for a in PRIMS for b in PRIMS if a != b]
TRAIN_COMPOSITIONS = [c for c in _ALL_COMP if c not in HELDOUT_COMPOSITIONS]


def _scm(r: random.Random, n: int):
    """Chain/branching SCM over boolean variables: each non-root var = f(parents), f in {copy, not, and, or}."""
    names = r.sample(SYMS, n)
    mech = {}
    for i, v in enumerate(names):
        if i == 0:
            continue
        k = 1 if i == 1 else r.choice([1, 2])
        parents = r.sample(names[:i], min(k, i))
        op = r.choice(["copy", "not"]) if len(parents) == 1 else r.choice(["and", "or"])
        mech[v] = (op, parents)
    return names, mech


def _run(names, mech, roots: dict, do: dict | None = None):
    val = {}
    for v in names:
        if do and v in do:
            val[v] = do[v]
        elif v not in mech:
            val[v] = roots[v]
        else:
            op, ps = mech[v]
            xs = [val[p] for p in ps]
            val[v] = {"copy": xs[0], "not": not xs[0], "and": all(xs), "or": any(xs)}[op]
    return val


def _describe(mech) -> str:
    out = []
    for v, (op, ps) in mech.items():
        if op == "copy":
            out.append(f"{v} is on exactly when {ps[0]} is on.")
        elif op == "not":
            out.append(f"{v} is on exactly when {ps[0]} is off.")
        elif op == "and":
            out.append(f"{v} is on exactly when both {ps[0]} and {ps[1]} are on.")
        else:
            out.append(f"{v} is on exactly when at least one of {ps[0]} or {ps[1]} is on.")
    return " ".join(out)


def _yn(b: bool) -> str:
    return "on" if b else "off"


def make(domain: str, difficulty: int = 1, rng: random.Random | None = None, heldout: bool = False) -> Task:
    r = rng or random.Random()
    d = max(1, difficulty)
    end = " End with 'The answer is X.'"
    if domain == "causal_intervention":
        names, mech = _scm(r, 3 + d)
        root = names[0]
        x = r.choice(names[1:-1]) if len(names) > 2 else names[1]
        y = names[-1]
        roots = {root: r.random() < 0.5}
        dv = r.random() < 0.5
        ans = _run(names, mech, roots, {x: dv})[y]
        return Task(domain, d, f"{_describe(mech)} {root} is {_yn(roots[root])}. Someone forces {x} to be "
                    f"{_yn(dv)} (an intervention). Is {y} on or off?{end}", _yn(ans))
    if domain == "causal_counterfactual":
        names, mech = _scm(r, 3 + d)
        root, y = names[0], names[-1]
        roots = {root: r.random() < 0.5}
        actual = _run(names, mech, roots)
        cf = _run(names, mech, {root: not roots[root]})
        return Task(domain, d, f"{_describe(mech)} In fact {root} was {_yn(roots[root])} and {y} was "
                    f"{_yn(actual[y])}. Had {root} been {_yn(not roots[root])}, would {y} have been on or off?{end}",
                    _yn(cf[y]))
    if domain == "causal_confounding":
        z, x, y = r.sample(SYMS, 3)
        prompt = (f"{z} causes both {x} and {y}: when {z} is on, {x} and {y} are on; when {z} is off, both are off. "
                  f"{x} does not affect {y}. {x} and {y} are always observed together. If someone forces {x} on while "
                  f"{z} stays off, is {y} on or off?{end}")
        return Task(domain, d, prompt, "off")
    if domain == "temporal_order":
        ev = r.sample(SYMS, 3 + d)
        facts = [f"{ev[i]} happened before {ev[i + 1]}." for i in range(len(ev) - 1)]
        r.shuffle(facts)
        q = r.choice(["first", "last"])
        return Task(domain, d, " ".join(facts) + f" Which event happened {q}?{end}", ev[0] if q == "first" else ev[-1])
    if domain == "analogy":
        p = r.choice(list(PRIMS))
        a, c = ("".join(r.choice("abcdefgh") for _ in range(3 + d)) for _ in range(2))
        return Task(domain, d, f"{a} is to {PRIMS[p](a)} as {c} is to what?{end}", PRIMS[p](c))
    if domain == "sequence_pattern":
        kind = r.choice(["arith", "geom", "alt", "fib"])
        a, k = r.randint(1, 9), r.randint(2, 3 + d)
        if kind == "arith":
            seq = [a + k * i for i in range(5 + d)]
        elif kind == "geom":
            seq = [a * (2 ** i) for i in range(4 + min(d, 3))]
        elif kind == "alt":
            seq = [a + (k if i % 2 else 0) + i // 2 for i in range(6 + d)]
        else:
            seq = [a, k]
            while len(seq) < 6 + d:
                seq.append(seq[-1] + seq[-2])
        return Task(domain, d, f"What comes next: {', '.join(map(str, seq[:-1]))}, ?{end}", seq[-1],
                    {"kind": kind})
    if domain == "rule_induction":
        pool = sorted(HELDOUT_COMPOSITIONS) if heldout else TRAIN_COMPOSITIONS
        f, g = pool[r.randrange(len(pool))]
        rule = lambda s: PRIMS[g](PRIMS[f](s))                       # noqa: E731
        exs = ["".join(r.choice("abcdefgh") for _ in range(4)) for _ in range(2 + d)]
        demo = "; ".join(f"{e} -> {rule(e)}" for e in exs[:-1])
        return Task(domain, d, f"Examples: {demo}. Apply the same rule to {exs[-1]}.{end}", rule(exs[-1]),
                    {"composition": (f, g), "heldout": heldout})
    if domain == "abduction":
        causes = r.sample(SYMS, 3 + d)
        effects = {c: set(r.sample(["glow", "hum", "chill", "spark", "drip", "fade"], 2)) for c in causes}
        true = r.choice(causes)
        obs = sorted(effects[true])
        cands = [c for c in causes if effects[c] >= set(obs)]
        if len(cands) != 1:
            return make(domain, difficulty, r, heldout)
        rules = " ".join(f"{c} produces {' and '.join(sorted(e))}." for c, e in effects.items())
        return Task(domain, d, f"{rules} We observe {' and '.join(obs)}. Which single cause explains all of it?{end}",
                    true)
    if domain == "constraint_csp":
        n = 3 + min(d, 2)
        vars_ = r.sample(SYMS, n)
        perm = r.sample(range(1, n + 1), n)
        sol = dict(zip(vars_, perm))
        cons = [f"{a} < {b}" if sol[a] < sol[b] else f"{b} < {a}" for a, b in itertools.combinations(vars_, 2)]
        r.shuffle(cons)
        for k in range(1, len(cons) + 1):                          # smallest prefix with a unique solution
            sols = [p for p in itertools.permutations(range(1, n + 1))
                    if all(_holds(dict(zip(vars_, p)), c) for c in cons[:k])]
            if len(sols) == 1:
                break
        q = r.choice(vars_)
        return Task(domain, d, f"Each of {', '.join(vars_)} takes a different value from 1 to {n}. "
                    f"{'; '.join(cons[:k])}. What is the value of {q}?{end}", sol[q])
    raise ValueError(domain)


def _holds(assign: dict, c: str) -> bool:
    a, _, b = c.split()
    return assign[a] < assign[b]


def batch(n: int, domains=None, difficulty: int = 1, seed: int = 0, heldout: bool = False) -> list[Task]:
    r = random.Random(seed)
    doms = domains or CAUSAL + ABSTRACT
    return [make(r.choice(doms), difficulty, r, heldout) for _ in range(n)]


def heldout_tasks(n: int = 100, seed: int = 999) -> list[Task]:
    """Unseen rule COMPOSITIONS (compositional generalisation test)."""
    return batch(n, ["rule_induction"], 1, seed, heldout=True)
