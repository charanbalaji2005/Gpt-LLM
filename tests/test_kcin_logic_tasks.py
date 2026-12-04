"""KCIN logic tasks (krishna/kcin/logic_tasks.py): every family's label is re-derived by an INDEPENDENT solver
written here, from the prompt TEXT only (not from the generator's internals); premises are perturbed to check the
answer moves when it must; the unseen split uses only held-out rule combinations; generation is deterministic."""
import itertools
import random
import re

import pytest

from krishna.kcin import logic_tasks as LT

N_PER_FAMILY = 150
DIFFS = (1, 2, 3)


def _tasks(family, split="train", n=N_PER_FAMILY, seed=7):
    return LT.generate(n, split, [family], DIFFS, seed)


def _all_splits(family, n=N_PER_FAMILY):
    out = []
    for split in ("train", "val", "unseen"):
        out += _tasks(family, split, n)
    return out


# ------------------------------------------------------------------------------- independent propositional solver
RULE_RE = re.compile(r"If (\w+) is on, then (\w+) is (on|off)\.")
FACT_RE = re.compile(r"(\w+) is (on|off)\.")


def _parse_prop(prompt, fact_label):
    rules_txt, rest = prompt.split(f" {fact_label}: ", 1)
    facts_txt, q = rest.rsplit(" Is ", 1)
    rules = [(a, c, v == "on") for a, c, v in RULE_RE.findall(rules_txt)]
    facts = {k: v == "on" for k, v in FACT_RE.findall(facts_txt)}
    query = q.split(" ")[0]
    assert q == f"{query} on, off, or unknown?"
    return rules, facts, query


def _entails(rules, facts, query):
    """Semantic entailment by full model enumeration (a -> (c == v))."""
    atoms = sorted({x for a, c, _ in rules for x in (a, c)} | set(facts) | {query})
    vals = set()
    for bits in itertools.product((False, True), repeat=len(atoms)):
        w = dict(zip(atoms, bits))
        if all(w[k] == v for k, v in facts.items()) and all(not w[a] or w[c] == v for a, c, v in rules):
            vals.add(w[query])
    assert vals, "premises are contradictory"
    return {frozenset({True}): "on", frozenset({False}): "off"}.get(frozenset(vals), "unknown")


@pytest.mark.parametrize("family,label", [("deduction", "Fact"), ("conditional", "Observation")])
def test_propositional_labels_match_model_enumeration(family, label):
    for t in _all_splits(family):
        rules, facts, query = _parse_prop(t.prompt, label)
        assert _entails(rules, facts, query) == t.answer, t.prompt
        assert t.choices == ["on", "off", "unknown"]


def test_conditional_forms_follow_textbook_logic():
    """MP and MT are valid; AC (affirming the consequent) and DA (denying the antecedent) are fallacies."""
    for t in _all_splits("conditional"):
        form, pol = t.combo
        val = "on" if pol == "pos" else "off"
        expected = {"MP": val, "MT": "off", "AC": "unknown", "DA": "unknown"}[form]
        assert t.answer == expected, (t.combo, t.prompt)


def test_deduction_perturbing_premises_changes_answer():
    """fwd tasks: removing the starting fact makes the query unknown; flipping a determined chain's last rule
    polarity flips the answer (checked with the independent solver on the edited premise text)."""
    changed = 0
    for t in _all_splits("deduction"):
        rules, facts, query = _parse_prop(t.prompt, "Fact")
        if t.answer == "unknown":
            continue
        assert len(facts) == 1
        assert _entails(rules, {}, query) == "unknown"                  # without the fact nothing follows
        assert LT.deduction_solve(rules, {}, query) == "unknown"
        # the rule that concludes the query, with its polarity flipped
        idx = [i for i, (a, c, _) in enumerate(rules) if c == query]
        if t.combo[2] == "fwd" and len(idx) == 1:
            i = idx[0]
            flipped = rules[:i] + [(rules[i][0], query, not rules[i][2])] + rules[i + 1:]
            new = _entails(flipped, facts, query)
            assert new != t.answer and new in ("on", "off")
            assert LT.deduction_solve(flipped, facts, query) == new          # module solver agrees on the edit
            changed += 1
    assert changed > 20


def test_deduction_solver_handles_mp_and_mt():
    rules = [("a", "b", True), ("b", "c", False)]
    assert LT.deduction_solve(rules, {"a": True}, "c") == "off"
    assert LT.deduction_solve(rules, {"c": True}, "b") == "off"                  # MT
    assert LT.deduction_solve(rules, {"c": True}, "a") == "off"                  # MT chained
    assert LT.deduction_solve(rules, {"c": False}, "a") == "unknown"
    assert LT.conditional_solve([("a", "c", True)], {"c": True}, "a") == "unknown"    # affirming the consequent


# ------------------------------------------------------------------------------- syllogisms
SENT_RE = re.compile(r"(All|No|Some) (\w+) are (not )?(\w+)")


def _stmt(m):
    q, a, neg, b = m
    q = {"All": "all", "No": "no", "Some": "some_not" if neg else "some"}[q]
    assert not (neg and q != "some_not")
    return q, a, b


def _syllogism_follows(premises, conclusion):
    """Brute force over every model: a model = the set of inhabited Venn regions (2^(2^k) models)."""
    terms = sorted({x for _, a, b in premises + [conclusion] for x in (a, b)})
    k = len(terms)
    idx = {t: i for i, t in enumerate(terms)}
    R = 1 << k

    def masks(q, a, b):
        ia, ib = idx[a], idx[b]
        if q in ("all", "some_not"):
            sel = [g for g in range(R) if g >> ia & 1 and not g >> ib & 1]
        else:
            sel = [g for g in range(R) if g >> ia & 1 and g >> ib & 1]
        return sum(1 << g for g in sel)

    def holds(model, q, m):
        return (model & m) == 0 if q in ("all", "no") else (model & m) != 0

    pm = [(q, masks(q, a, b)) for q, a, b in premises]
    cq, cm = conclusion[0], masks(*conclusion)
    for model in range(1 << R):
        if all(holds(model, q, m) for q, m in pm) and not holds(model, cq, cm):
            return False
    return True


def test_syllogism_labels_match_brute_force_model_search():
    n_yes = 0
    for t in _all_splits("syllogism", 80):
        body, concl = t.prompt.split(" Does it necessarily follow that: ")
        premises = [_stmt(m) for m in SENT_RE.findall(body)]
        conclusion = _stmt(SENT_RE.findall(concl)[0])
        assert len(premises) == (2 if t.difficulty < 2 else 3)
        ans = "yes" if _syllogism_follows(premises, conclusion) else "no"
        assert ans == t.answer, t.prompt
        n_yes += ans == "yes"
    assert n_yes > 10


@pytest.mark.parametrize("prem,concl,valid", [
    ([("all", 0, 1), ("all", 1, 2)], ("all", 0, 2), True),          # Barbara
    ([("all", 0, 1), ("no", 1, 2)], ("no", 0, 2), True),            # Celarent
    ([("some", 0, 1), ("all", 1, 2)], ("some", 0, 2), True),        # Darii
    ([("all", 1, 0), ("all", 1, 2)], ("some", 0, 2), False),        # Darapti needs existential import: invalid
    ([("all", 0, 1), ("all", 2, 1)], ("all", 0, 2), False),         # undistributed middle
    ([("some", 0, 1), ("some", 1, 2)], ("some", 0, 2), False),
    ([("all", 0, 1), ("some_not", 0, 2)], ("some_not", 1, 2), True),
])
def test_syllogism_valid_known_forms(prem, concl, valid):
    assert LT.syllogism_valid(prem, concl, 3) is valid


def test_syllogism_perturbing_premise_changes_validity():
    prem = [("all", 0, 1), ("all", 1, 2)]
    assert LT.syllogism_valid(prem, ("all", 0, 2), 3)
    assert not LT.syllogism_valid([("some", 0, 1), ("all", 1, 2)], ("all", 0, 2), 3)
    assert not LT.syllogism_valid([("all", 0, 1), ("some", 1, 2)], ("all", 0, 2), 3)


# ------------------------------------------------------------------------------- analogy
def _prims():
    return {"reverse": lambda s: s[::-1], "double": lambda s: "".join(ch * 2 for ch in s),
            "shift": lambda s: "".join(chr((ord(ch) - ord("a") + 1) % 26 + ord("a")) for ch in s),
            "drop_first": lambda s: s[1:], "upper_last": lambda s: (s[:-1] + s[-1].upper()) if s else s}


def test_analogy_labels_and_unambiguous():
    P = _prims()
    comps = [(f, g) for f in P for g in P if f != g]
    for t in _all_splits("analogy"):
        m = re.fullmatch(r"(\w+) becomes (\w+)\. Apply the same transformation: (\w+) becomes what\?", t.prompt)
        a, b, c = m.groups()
        f, g = t.combo
        assert P[g](P[f](a)) == b                                      # the shown example uses the task's combo
        assert P[g](P[f](c)) == t.answer
        consistent = {P[y](P[x](c)) for x, y in comps if P[y](P[x](a)) == b}
        assert consistent == {t.answer}, (t.prompt, consistent)        # no other composition explains the example
        assert len(set(t.choices)) == len(t.choices) == 4 and t.answer in t.choices


# ------------------------------------------------------------------------------- sequences
def _terms(base, tr, a, k, n):
    if base == "arith":
        s = [a + k * i for i in range(n)]
    elif base == "geom":
        s = [a * 2 ** i for i in range(n)]
    else:
        s = [a, k]
        while len(s) < n:
            s.append(s[-1] + s[-2])
        s = s[:n]
    return {"none": s, "plus_index": [v + i for i, v in enumerate(s)], "times_two": [2 * v for v in s],
            "alt_sign": [v if i % 2 == 0 else -v for i, v in enumerate(s)]}[tr]


def test_sequence_labels_by_rule_search():
    """Search every (base, transform, a, k) that reproduces the SHOWN terms; the label must be the unique
    continuation, and no wrong choice may be a valid continuation."""
    space = [(b, tr, a, k) for b in ("arith", "geom", "fib")
             for tr in ("none", "plus_index", "times_two", "alt_sign") for a in range(1, 10) for k in range(2, 6)]
    for t in _all_splits("sequence"):
        shown = [int(v) for v in re.findall(r"-?\d+", t.prompt)]
        nexts = {str(s[-1]) for s in (_terms(*p, len(shown) + 1) for p in space) if s[:-1] == shown}
        assert nexts == {t.answer}, (t.prompt, nexts)
        assert len(set(t.choices)) == 4 and t.answer in t.choices


def test_sequence_closed_form():
    assert LT.sequence_terms("arith", "none", 3, 2, 4) == [3, 5, 7, 9]
    assert LT.sequence_terms("geom", "plus_index", 3, 2, 4) == [3, 7, 14, 27]
    assert LT.sequence_terms("fib", "alt_sign", 1, 2, 5) == [1, -2, 3, -5, 8]
    assert LT.sequence_terms("arith", "times_two", 1, 3, 3) == [2, 8, 14]


# ------------------------------------------------------------------------------- multi-hop
FACT_HOP = re.compile(r"The (\w+) of (\w+) is (\w+)\.")


def _hop_answer(prompt):
    facts, q = prompt.rsplit(" Who is ", 1)
    table = {}
    for rel, e, v in FACT_HOP.findall(facts):
        assert table.setdefault((e, rel), v) == v                       # no conflicting statements
    parts = q[:-1].split(" of ")
    rels = [p.replace("the ", "") for p in parts[:-1]]
    cur = parts[-1]
    for rel in reversed(rels):
        cur = table[(cur, rel)]                                         # KeyError = a needed fact is missing
    return cur, table, rels


def test_multi_hop_labels_by_lookup_and_perturbation():
    for t in _all_splits("multi_hop"):
        ans, table, rels = _hop_answer(t.prompt)
        assert ans == t.answer, t.prompt
        assert len(rels) == t.meta["hops"] and tuple(reversed(rels))[:2] == t.combo
        assert len(set(t.choices)) == 4 and t.answer in t.choices
        # perturb the LAST hop's fact: the answer must follow it
        facts, q = t.prompt.rsplit(" Who is ", 1)
        parts = q[:-1].split(" of ")
        cur = parts[-1]
        for rel in reversed(rels[1:]):
            cur = table[(cur, rel)]
        last_rel = rels[0]
        new_val = next(e for e in t.choices if e != t.answer)
        fact = f"The {last_rel} of {cur} is {t.answer}."
        if facts.count(fact) > 1:                                       # same fact used by an earlier hop too
            continue
        edited = facts.replace(fact, f"The {last_rel} of {cur} is {new_val}.")
        assert edited != facts
        assert _hop_answer(f"{edited} Who is {q}")[0] == new_val


# ------------------------------------------------------------------------------- constraints
def _parse_constraints(prompt):
    m = re.fullmatch(r"Each of (.+) takes a different whole number from 1 to (\d+)\. Constraints: (.+)\. "
                     r"What is (\w+)\?", prompt)
    vars_, n, body, q = m.group(1).split(", "), int(m.group(2)), m.group(3), m.group(4)
    cons = []
    for c in body.split("; "):
        if mm := re.fullmatch(r"(\w+) < (\w+)", c):
            cons.append(lambda s, a=mm[1], b=mm[2]: s[a] < s[b])
        elif mm := re.fullmatch(r"(\w+) is not (\w+) \+ (\d+)", c):
            cons.append(lambda s, a=mm[1], b=mm[2], k=int(mm[3]): s[a] != s[b] + k)
        elif mm := re.fullmatch(r"(\w+) \+ (\w+) = (\d+)", c):
            cons.append(lambda s, a=mm[1], b=mm[2], k=int(mm[3]): s[a] + s[b] == k)
        elif mm := re.fullmatch(r"\|(\w+) - (\w+)\| = (\d+)", c):
            cons.append(lambda s, a=mm[1], b=mm[2], k=int(mm[3]): abs(s[a] - s[b]) == k)
        else:
            raise AssertionError(f"unparsed constraint {c!r}")
    return vars_, n, cons, q


def _solutions(vars_, n, cons):
    out = []
    for p in itertools.permutations(range(1, n + 1), len(vars_)):
        s = dict(zip(vars_, p))
        if all(c(s) for c in cons):
            out.append(s)
    return out


def test_constraint_labels_by_brute_force_and_uniqueness():
    for t in _all_splits("constraint", 100):
        vars_, n, cons, q = _parse_constraints(t.prompt)
        sols = _solutions(vars_, n, cons)
        assert len(sols) == 1, t.prompt
        assert str(sols[0][q]) == t.answer
        assert t.choices == [str(i) for i in range(1, n + 1)]
        # both primitive constraint types of the combo are present in the text
        for ct in t.combo:
            sym = {"lt": " < ", "neq": " is not ", "sum": " + ", "diff": "|"}[ct]
            assert sym in t.prompt.split("Constraints: ")[1]


def test_constraint_perturbation_breaks_uniqueness_or_changes_answer():
    hits = 0
    for t in _all_splits("constraint", 60):
        vars_, n, cons, q = _parse_constraints(t.prompt)
        for i in range(len(cons)):
            sols = _solutions(vars_, n, cons[:i] + cons[i + 1:])
            if len(sols) > 1:
                hits += 1
                break
    assert hits > 30                                              # the given constraints are (mostly) all needed


# ------------------------------------------------------------------------------- splits
@pytest.mark.parametrize("family", LT.FAMILIES)
def test_unseen_split_uses_only_heldout_combos(family):
    _, allc, held = LT.REGISTRY[family]
    assert held and set(held) <= set(allc)
    unseen = _tasks(family, "unseen", 80)
    assert unseen and {t.combo for t in unseen} <= set(held)
    assert {t.combo for t in unseen} == set(held)                   # every held-out combination is exercised
    for split in ("train", "val"):
        ts = _tasks(family, split, 120)
        assert not ({t.combo for t in ts} & set(held))
    assert set(LT.combos(family, "train")) == set(LT.combos(family, "val")) == set(allc) - set(held)


@pytest.mark.parametrize("family", LT.FAMILIES)
def test_heldout_combos_use_only_primitives_seen_in_training(family):
    """'every primitive was seen in training, the combination was not' (per slot of the combination)."""
    train = LT.combos(family, "train")
    for c in LT.combos(family, "unseen"):
        assert c not in train
        for i, prim in enumerate(c):
            assert any(tc[i] == prim for tc in train), (family, c, i)


def test_generation_is_deterministic_and_seed_dependent():
    for split in ("train", "val", "unseen"):
        a = LT.generate(70, split, None, (1, 2, 3), seed=11)
        b = LT.generate(70, split, None, (1, 2, 3), seed=11)
        c = LT.generate(70, split, None, (1, 2, 3), seed=12)
        assert [(t.uid, t.answer, t.choices) for t in a] == [(t.uid, t.answer, t.choices) for t in b]
        assert [t.uid for t in a] != [t.uid for t in c]
        assert len({t.uid for t in a}) == len(a)                      # no duplicate prompts within a split


def test_val_with_exclude_has_no_train_prompts():
    train = LT.generate(400, "train", None, (1, 2, 3), seed=0)
    uids = {t.uid for t in train}
    val = LT.generate(200, "val", None, (1, 2, 3), seed=0, exclude=uids)
    assert val and not ({t.uid for t in val} & uids)
    assert all(t.uid not in uids for t in LT.generate(100, "unseen", None, (1, 2, 3), seed=0, exclude=uids))


def test_family_balance_and_majority_baseline():
    ts = LT.generate(140, "train", None, (1, 2), seed=3)
    by = {f: sum(t.family == f for t in ts) for f in LT.FAMILIES}
    assert set(by.values()) == {20}
    mb = LT.majority_baseline(ts)
    assert set(mb) == set(LT.FAMILIES) and all(0 < v <= 1 for v in mb.values())
    for f in LT.FAMILIES:                                           # answer balancing: no family is near-constant
        assert mb[f] < 0.9, (f, mb[f])


def test_verify_normalisation():
    t = LT.make("conditional", 1, random.Random(0))
    assert LT.verify(t, f"The answer is {t.answer.upper()}.")
    assert LT.verify(t, f"  {t.answer} ")
    assert not LT.verify(t, "maybe")
