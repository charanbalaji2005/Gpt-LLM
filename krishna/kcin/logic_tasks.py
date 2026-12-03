"""KCIN logical reasoning tasks with VERIFIED answers and an unseen-RULE-COMBINATION split (spec 9, 13).

Seven families. Every task is built from a COMBINATION of rule primitives (`combo`); for each family a few
combinations (HELDOUT) are never produced for training/validation and are used only by the `unseen` split.
Accuracy on `unseen` therefore measures compositional generalisation: every primitive was seen in training,
the combination was not.

  family       primitives combined                          answer computed by (independent of the generator)
  deduction    rule polarity (if X then Y / then not Y) x2   forward/backward chaining solver (MP + MT closure)
               x direction (forward / backward)
  conditional  inference form (MP, MT, AC, DA) x rule        truth-table enumeration over the two atoms
               polarity
  syllogism    quantifier form of premise 1 x premise 2      region-satisfiability model check (Venn regions)
  analogy      composition f(g(.)) of string primitives      application of the primitives (reasoning_envs.PRIMS)
  sequence     base progression x term transform             closed-form recomputation of the next term
  multi_hop    relation r1 x relation r2 (chain of hops)     lookup through the stated relation tables
  constraint   two constraint types (lt / neq / sum / diff)  brute force over all assignments (unique solution)

All entities are invented symbols (reasoning_envs.SYMS), so answers cannot come from memorised facts. Each task
carries a closed `choices` list (the correct answer + verified-wrong alternatives) so a model can be evaluated
by likelihood ranking without generation. Difficulty: 1 = simple (short chains), >= 2 = hard (longer chains,
more terms/variables, distractor facts).

Reuses: reasoning_envs.SYMS / PRIMS / TRAIN_COMPOSITIONS / HELDOUT_COMPOSITIONS (analogy) and the selfplay
answer-normalisation idea; the families above are the ones reasoning_envs/selfplay did not cover with a
combination split (deduction, conditional, invented-term syllogisms, multi-hop, typed constraints).
Status: implemented and unit-tested (solvers cross-checked); no model has been trained on them yet.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass, field

from krishna.training.reasoning_envs import HELDOUT_COMPOSITIONS, PRIMS, SYMS, TRAIN_COMPOSITIONS

FAMILIES = ["deduction", "conditional", "syllogism", "analogy", "sequence", "multi_hop", "constraint"]


@dataclass
class LogicTask:
    family: str
    combo: tuple
    difficulty: int
    prompt: str
    answer: str
    choices: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def uid(self) -> str:
        return hashlib.sha1(f"{self.family}|{self.prompt}".encode()).hexdigest()[:12]


def norm(s) -> str:
    return " ".join(str(s).strip().lower().rstrip(".").split())


def verify(task: LogicTask, text: str) -> bool:
    """Exact match after normalisation; also accepts 'The answer is X'."""
    t = norm(text)
    if t.startswith("the answer is "):
        t = t[len("the answer is "):]
    return t == norm(task.answer)


# ---------------------------------------------------------------------------------------------- deduction
POL = ("pos", "neg")
DEDUCTION_COMBOS = [(p1, p2, d) for p1 in POL for p2 in POL for d in ("fwd", "bwd")]
DEDUCTION_HELDOUT = {("neg", "pos", "bwd"), ("pos", "neg", "fwd")}


def deduction_solve(rules: list[tuple[str, str, bool]], facts: dict[str, bool], query: str) -> str:
    """rules: (antecedent, consequent, consequent_value). Closure under modus ponens and modus tollens.
    Returns 'on' / 'off' / 'unknown'."""
    known = dict(facts)
    changed = True
    while changed:
        changed = False
        for a, c, v in rules:
            if known.get(a) is True and c not in known:          # MP: a -> (c = v)
                known[c] = v
                changed = True
            if c in known and known[c] != v and a not in known:  # MT: not (c = v) -> not a
                known[a] = False
                changed = True
    if query not in known:
        return "unknown"
    return "on" if known[query] else "off"


def _rule_text(a: str, c: str, v: bool) -> str:
    return f"If {a} is on, then {c} is {'on' if v else 'off'}."


def make_deduction(r: random.Random, d: int, combo: tuple) -> LogicTask:
    p1, p2, direction = combo
    n = 3 + max(0, d - 1)                                        # chain length grows with difficulty
    atoms = r.sample(SYMS, n + 2)
    chain, extra = atoms[:n], atoms[n:]
    pols = [p1, p2] + [r.choice(POL) for _ in range(n - 3)]
    rules = [(chain[i], chain[i + 1], pols[i] == "pos") for i in range(n - 1)]
    if direction == "fwd":
        facts, query = {chain[0]: True}, chain[-1]
    else:
        last_v = rules[-1][2]
        facts, query = {chain[-1]: not last_v}, chain[0]          # contradict the last consequent -> MT applies
    distract = [(extra[0], extra[1], r.random() < 0.5)]
    if d >= 2:
        distract.append((extra[1], r.choice(chain[1:]), r.random() < 0.5))
    all_rules = rules + distract
    ans = deduction_solve(all_rules, facts, query)
    shown = all_rules[:]
    r.shuffle(shown)
    fact_txt = " ".join(f"{k} is {'on' if v else 'off'}." for k, v in facts.items())
    prompt = (f"Rules: {' '.join(_rule_text(*x) for x in shown)} Fact: {fact_txt} "
              f"Is {query} on, off, or unknown?")
    return LogicTask("deduction", combo, d, prompt, ans, ["on", "off", "unknown"])


# ---------------------------------------------------------------------------------------------- conditional
FORMS = ("MP", "MT", "AC", "DA")      # affirm antecedent, deny consequent, affirm consequent, deny antecedent
CONDITIONAL_COMBOS = [(f, p) for f in FORMS for p in POL]
CONDITIONAL_HELDOUT = {("MT", "neg"), ("DA", "pos")}


def conditional_solve(rules, obs: dict[str, bool], query: str) -> str:
    """Truth-table: the query is 'on' if true in every assignment satisfying rules+obs, 'off' if false in
    every one, else 'unknown'. rules: (a, c, v) meaning a -> (c == v)."""
    atoms = sorted({x for a, c, _ in rules for x in (a, c)} | set(obs) | {query})
    vals = set()
    for bits in itertools.product([False, True], repeat=len(atoms)):
        w = dict(zip(atoms, bits))
        if any(w[k] != v for k, v in obs.items()):
            continue
        if all((not w[a]) or (w[c] == v) for a, c, v in rules):
            vals.add(w[query])
    if vals == {True}:
        return "on"
    if vals == {False}:
        return "off"
    return "unknown"


def make_conditional(r: random.Random, d: int, combo: tuple) -> LogicTask:
    form, pol = combo
    a, c, x, y = r.sample(SYMS, 4)
    v = pol == "pos"
    rules = [(a, c, v)]
    if form == "MP":
        obs, query = {a: True}, c
    elif form == "MT":
        obs, query = {c: not v}, a
    elif form == "AC":
        obs, query = {c: v}, a
    else:
        obs, query = {a: False}, c
    if d >= 2:                                                   # irrelevant rule + observation
        rules.append((x, y, r.random() < 0.5))
        obs[x] = r.random() < 0.5
    ans = conditional_solve(rules, obs, query)
    shown = rules[:]
    r.shuffle(shown)
    obs_txt = " ".join(f"{k} is {'on' if b else 'off'}." for k, b in obs.items())
    prompt = (f"Rule: {' '.join(_rule_text(*q) for q in shown)} Observation: {obs_txt} "
              f"Is {query} on, off, or unknown?")
    return LogicTask("conditional", combo, d, prompt, ans, ["on", "off", "unknown"])


# ---------------------------------------------------------------------------------------------- syllogism
QUANT = ("all", "no", "some", "some_not")
SYLLOGISM_COMBOS = [(q1, q2) for q1 in QUANT for q2 in QUANT]
SYLLOGISM_HELDOUT = {("some", "no"), ("all", "no"), ("no", "some")}
CATS = ["zorbs", "quells", "mirts", "vosks", "plins", "draxes", "tulls", "sephs", "noxes", "krebs"]


def _holds_universal(q: str, x: int, y: int, region: int) -> bool:
    """Is `region` (bitmask of term memberships) ALLOWED by a universal statement?"""
    inx, iny = bool(region >> x & 1), bool(region >> y & 1)
    if q == "all":
        return not (inx and not iny)
    if q == "no":
        return not (inx and iny)
    return True


def _exist_set(q: str, x: int, y: int, k: int) -> list[int]:
    if q == "some":
        return [g for g in range(1 << k) if g >> x & 1 and g >> y & 1]
    if q == "some_not":
        return [g for g in range(1 << k) if g >> x & 1 and not g >> y & 1]
    return []


_NEG = {"all": "some_not", "some_not": "all", "no": "some", "some": "no"}


def syllogism_valid(premises: list[tuple[str, int, int]], conclusion: tuple[str, int, int], k: int) -> bool:
    """Valid iff premises + NOT(conclusion) is unsatisfiable. Universal statements forbid regions; an existential
    statement needs one allowed region (existentials never conflict with each other), so satisfiability is
    exact with an O(2^k) check (modern semantics, no existential import)."""
    stmts = premises + [(_NEG[conclusion[0]], conclusion[1], conclusion[2])]
    allowed = [g for g in range(1 << k) if all(_holds_universal(q, x, y, g) for q, x, y in stmts)]
    for q, x, y in stmts:
        if q in ("some", "some_not") and not any(g in allowed for g in _exist_set(q, x, y, k)):
            return True               # this existential cannot be satisfied -> premises+negation UNSAT -> valid
    return False                      # a model of premises + NOT(conclusion) exists -> does not follow


def _sentence(q: str, a: str, b: str) -> str:
    return {"all": f"All {a} are {b}.", "no": f"No {a} are {b}.", "some": f"Some {a} are {b}.",
            "some_not": f"Some {a} are not {b}."}[q]


def make_syllogism(r: random.Random, d: int, combo: tuple) -> LogicTask:
    q1, q2 = combo
    k = 3 if d < 2 else 4
    names = r.sample(CATS, k)
    prem = [(q1, 0, 1), (q2, 1, 2)]
    if k == 4:
        prem.append(("all", 2, 3))                               # sorites: one more link in the chain
    end = k - 1
    valid_concl = [(q, 0, end) for q in QUANT if syllogism_valid(prem, (q, 0, end), k)]
    if valid_concl and r.random() < 0.5:
        concl = r.choice(valid_concl)
    else:
        invalid = [(q, 0, end) for q in QUANT if (q, 0, end) not in valid_concl]
        concl = r.choice(invalid)
    ans = "yes" if syllogism_valid(prem, concl, k) else "no"
    shown = prem[:]
    r.shuffle(shown)
    prompt = (f"{' '.join(_sentence(q, names[x], names[y]) for q, x, y in shown)} Does it necessarily follow "
              f"that: {_sentence(concl[0], names[concl[1]], names[concl[2]])[:-1]}? Answer yes or no.")
    return LogicTask("syllogism", combo, d, prompt, ans, ["yes", "no"], {"conclusion": concl[0]})


# ---------------------------------------------------------------------------------------------- analogy
ANALOGY_COMBOS = list(TRAIN_COMPOSITIONS) + sorted(HELDOUT_COMPOSITIONS)
ANALOGY_HELDOUT = set(HELDOUT_COMPOSITIONS)


def _compose(f: str, g: str, s: str) -> str:
    return PRIMS[g](PRIMS[f](s))


def make_analogy(r: random.Random, d: int, combo: tuple) -> LogicTask:
    f, g = combo
    L = 3 + d
    for _ in range(50):
        a, c = ("".join(r.choice("abcdefgh") for _ in range(L)) for _ in range(2))
        ans = _compose(f, g, c)
        others = {_compose(x, y, c) for x, y in ANALOGY_COMBOS if (x, y) != (f, g)} | {PRIMS[f](c), PRIMS[g](c)}
        others.discard(ans)
        if len(others) >= 3 and ans:
            break
    choices = [ans] + r.sample(sorted(others), 3)
    r.shuffle(choices)
    prompt = f"{a} becomes {_compose(f, g, a)}. Apply the same transformation: {c} becomes what?"
    return LogicTask("analogy", combo, d, prompt, ans, choices)


# ---------------------------------------------------------------------------------------------- sequence
BASES = ("arith", "geom", "fib")
TRANSFORMS = ("none", "plus_index", "times_two", "alt_sign")
SEQUENCE_COMBOS = [(b, t) for b in BASES for t in TRANSFORMS]
SEQUENCE_HELDOUT = {("geom", "plus_index"), ("fib", "alt_sign")}


def sequence_terms(base: str, transform: str, a: int, k: int, n: int) -> list[int]:
    if base == "arith":
        s = [a + k * i for i in range(n)]
    elif base == "geom":
        s = [a * (2 ** i) for i in range(n)]
    else:
        s = [a, k]
        while len(s) < n:
            s.append(s[-1] + s[-2])
        s = s[:n]
    if transform == "plus_index":
        s = [v + i for i, v in enumerate(s)]
    elif transform == "times_two":
        s = [2 * v for v in s]
    elif transform == "alt_sign":
        s = [v if i % 2 == 0 else -v for i, v in enumerate(s)]
    return s


def make_sequence(r: random.Random, d: int, combo: tuple) -> LogicTask:
    base, tr = combo
    a, k = r.randint(1, 9), r.randint(2, 5)
    n = 5 + min(d, 3) if base != "geom" else 4 + min(d, 2)
    s = sequence_terms(base, tr, a, k, n)
    ans = s[-1]
    wrong = {ans + 1, ans - 1, ans + k, -ans if ans else ans + 2, s[-2] + (s[-2] - s[-3])}
    wrong.discard(ans)
    choices = [str(ans)] + [str(w) for w in r.sample(sorted(wrong), 3)]
    r.shuffle(choices)
    return LogicTask("sequence", combo, d, f"What comes next: {', '.join(map(str, s[:-1]))}, ?", str(ans), choices)


# ---------------------------------------------------------------------------------------------- multi-hop
RELATIONS = ("mentor", "rival", "neighbour", "landlord")
MULTI_HOP_COMBOS = [(a, b) for a in RELATIONS for b in RELATIONS if a != b]
MULTI_HOP_HELDOUT = {("rival", "mentor"), ("landlord", "neighbour")}


def multi_hop_solve(tables: dict[str, dict[str, str]], start: str, path: list[str]) -> str:
    cur = start
    for rel in path:
        cur = tables[rel][cur]
    return cur


def make_multi_hop(r: random.Random, d: int, combo: tuple) -> LogicTask:
    path = list(combo) + [r.choice(RELATIONS) for _ in range(max(0, d - 1))]   # hard: 3+ hops
    ents = r.sample(SYMS, 7)
    tables = {rel: {e: r.choice([x for x in ents if x != e]) for e in ents} for rel in RELATIONS}
    start = r.choice(ents)
    ans = multi_hop_solve(tables, start, path)
    needed, cur = [], start
    for rel in path:
        needed.append((cur, rel))
        cur = tables[rel][cur]
    distract = [(e, rel) for e in ents for rel in RELATIONS if (e, rel) not in needed]
    facts = needed + r.sample(distract, 2 + 2 * d)
    r.shuffle(facts)
    txt = " ".join(f"The {rel} of {e} is {tables[rel][e]}." for e, rel in facts)
    q = start
    for rel in path:
        q = f"the {rel} of {q}"
    inter = multi_hop_solve(tables, start, path[:-1])
    pool = [e for e in ents if e != ans]
    wrong = ([inter] if inter != ans else []) + r.sample([e for e in pool if e != inter], 3)
    choices = [ans] + wrong[:3]
    r.shuffle(choices)
    return LogicTask("multi_hop", combo, d, f"{txt} Who is {q}?", ans, choices, {"hops": len(path)})


# ---------------------------------------------------------------------------------------------- constraint
CTYPES = ("lt", "neq", "sum", "diff")
CONSTRAINT_COMBOS = [("lt", "sum"), ("lt", "neq"), ("neq", "sum"), ("lt", "diff"), ("sum", "diff"), ("neq", "diff")]
CONSTRAINT_HELDOUT = {("neq", "sum"), ("lt", "diff")}


def _c_holds(asg: dict, c: tuple) -> bool:
    t, a, b, k = c
    if t == "lt":
        return asg[a] < asg[b]
    if t == "neq":
        return asg[a] != asg[b] + k
    if t == "sum":
        return asg[a] + asg[b] == k
    return abs(asg[a] - asg[b]) == k


def _c_text(c: tuple) -> str:
    t, a, b, k = c
    return {"lt": f"{a} < {b}", "neq": f"{a} is not {b} + {k}", "sum": f"{a} + {b} = {k}",
            "diff": f"|{a} - {b}| = {k}"}[t]


def constraint_solutions(vars_: list[str], n: int, cons: list[tuple]) -> list[dict]:
    out = []
    for p in itertools.permutations(range(1, n + 1), len(vars_)):
        asg = dict(zip(vars_, p))
        if all(_c_holds(asg, c) for c in cons):
            out.append(asg)
    return out


def make_constraint(r: random.Random, d: int, combo: tuple) -> LogicTask:
    n = 3 if d < 2 else 4
    for _ in range(200):
        vars_ = r.sample(SYMS, n)
        sol = dict(zip(vars_, r.sample(range(1, n + 1), n)))
        pool = {t: [] for t in combo}
        for a, b in itertools.permutations(vars_, 2):
            for t in combo:
                if t == "lt" and sol[a] < sol[b]:
                    pool[t].append(("lt", a, b, 0))
                elif t == "neq":
                    k = r.choice([x for x in (1, 2) if sol[a] != sol[b] + x] or [0])
                    if k:
                        pool[t].append(("neq", a, b, k))
                elif t == "sum" and a < b:
                    pool[t].append(("sum", a, b, sol[a] + sol[b]))
                elif t == "diff" and a < b:
                    pool[t].append(("diff", a, b, abs(sol[a] - sol[b])))
        if any(not v for v in pool.values()):
            continue
        cons = [r.choice(pool[t]) for t in combo]
        rest = [c for t in combo for c in pool[t] if c not in cons]
        r.shuffle(rest)
        sols = constraint_solutions(vars_, n, cons)
        while len(sols) > 1 and rest:
            cons.append(rest.pop())
            sols = constraint_solutions(vars_, n, cons)
        if len(sols) == 1 and sols[0] == sol:
            q = r.choice(vars_)
            r.shuffle(cons)
            prompt = (f"Each of {', '.join(vars_)} takes a different whole number from 1 to {n}. "
                      f"Constraints: {'; '.join(_c_text(c) for c in cons)}. What is {q}?")
            return LogicTask("constraint", combo, d, prompt, str(sol[q]), [str(i) for i in range(1, n + 1)],
                             {"n_constraints": len(cons)})
    raise RuntimeError(f"could not build a uniquely solvable constraint task for {combo}")


# ---------------------------------------------------------------------------------------------- registry
REGISTRY = {
    "deduction": (make_deduction, DEDUCTION_COMBOS, DEDUCTION_HELDOUT),
    "conditional": (make_conditional, CONDITIONAL_COMBOS, CONDITIONAL_HELDOUT),
    "syllogism": (make_syllogism, SYLLOGISM_COMBOS, SYLLOGISM_HELDOUT),
    "analogy": (make_analogy, ANALOGY_COMBOS, ANALOGY_HELDOUT),
    "sequence": (make_sequence, SEQUENCE_COMBOS, SEQUENCE_HELDOUT),
    "multi_hop": (make_multi_hop, MULTI_HOP_COMBOS, MULTI_HOP_HELDOUT),
    "constraint": (make_constraint, CONSTRAINT_COMBOS, CONSTRAINT_HELDOUT),
}


def combos(family: str, split: str) -> list[tuple]:
    _, allc, held = REGISTRY[family]
    if split == "unseen":
        return sorted(held)
    return [c for c in allc if c not in held]


def make(family: str, difficulty: int = 1, rng: random.Random | None = None, split: str = "train") -> LogicTask:
    r = rng or random.Random()
    fn = REGISTRY[family][0]
    pool = combos(family, split)
    return fn(r, max(1, int(difficulty)), pool[r.randrange(len(pool))])


_SPLIT_SEED = {"train": 0, "val": 10_000_019, "unseen": 20_000_033}


def generate(n: int, split: str = "train", families=None, difficulties=(1, 2), seed: int = 0,
             exclude: set[str] | None = None, balance_tries: int = 12) -> list[LogicTask]:
    """n tasks balanced over families. split: train | val (same combos as train, different seeds; prompts that
    also occur in `exclude` are dropped) | unseen (held-out combos only).
    Answer balancing: per slot, up to `balance_tries` draws are made to avoid an answer that is already
    over-represented in its family (some combos admit only one answer, e.g. invalid syllogism moods -> 'no'),
    so a constant-answer model cannot score high. Remaining skew is reported by `majority_baseline`."""
    fams = list(families or FAMILIES)
    r = random.Random(seed + _SPLIT_SEED[split])
    out, seen = [], set(exclude or ())
    counts: dict[str, dict[str, int]] = {f: {} for f in fams}
    tries = 0
    while len(out) < n and tries < n * 40:
        fam = fams[len(out) % len(fams)]
        t = None
        for _ in range(balance_tries):
            tries += 1
            c = make(fam, r.choice(list(difficulties)), r, "unseen" if split == "unseen" else "train")
            if c.uid in seen:
                continue
            t = c
            fc = counts[fam]
            mean = (sum(fc.values()) / max(1, len(c.choices)))
            if fc.get(c.answer, 0) <= mean + 1:
                break
        if t is None:
            continue
        seen.add(t.uid)
        counts[fam][t.answer] = counts[fam].get(t.answer, 0) + 1
        out.append(t)
    return out


def majority_baseline(tasks: list[LogicTask]) -> dict[str, float]:
    """Accuracy of always answering each family's most frequent answer (the bar a model must beat), and
    uniform chance 1/|choices|."""
    out = {}
    for fam in sorted({t.family for t in tasks}):
        ts = [t for t in tasks if t.family == fam]
        freq: dict[str, int] = {}
        for t in ts:
            freq[t.answer] = freq.get(t.answer, 0) + 1
        out[fam] = round(max(freq.values()) / len(ts), 4)
    return out
