"""Offline checks for the cognitive dataset builders (no network, no raw data needed)."""
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_cognitive_data as cog  # noqa: E402
import build_cross_task as xt  # noqa: E402


def test_arithmetic_answers_are_correct():
    rng = random.Random(0)
    for _ in range(2000):
        q, a, r = xt.arithmetic(rng)
        nums = [int(x) for x in re.findall(r"\d+", q)]
        x, y = nums[0], nums[1]
        if any(w in q for w in ("plus", "added", "+")):
            assert r == x + y
        elif "minus" in q or " - " in q:
            assert r == x - y
        elif any(w in q for w in ("times", "multiplied", "×")):
            assert r == x * y
        else:
            assert y and r * y == x
        assert str(r) in a


def test_followup_uses_previous_result():
    rng = random.Random(1)
    for _ in range(500):
        prev = rng.randint(-50, 500)
        q, a, r = xt.follow_arith(rng, prev)
        k = int(re.findall(r"\d+", q)[0])
        assert r in (prev * k, prev + k, prev - k)
        assert str(r) in a


def test_conversations_alternate_switch_and_match_greetings():
    rng = random.Random(2)
    pools = {d: [(f"{d} question {i}?", f"{d} answer {i}.") for i in range(50)]
             for d in ("casual", "emotional", "code", "facts", "reasoning", "word")}
    usage, n = Counter(), 0
    while n < 300:
        rec, kinds = xt.conversation(rng, pools, usage)
        if rec is None:
            continue
        n += 1
        msgs = rec["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"] * (len(msgs) // 2)
        core = [k for k in kinds if k not in ("greeting", "closing", "recall", "math_followup")]
        assert all(a != b for a, b in zip(core, core[1:]))
        if kinds[0] == "greeting" and msgs[0]["content"] in xt.GREET_PLAIN:
            assert msgs[1]["content"] in xt.GREET_PLAIN_A
        if "recall" in kinds:
            first = msgs[2 if kinds[0] == "greeting" else 0]["content"]
            assert first in [m["content"] for m in msgs if m["content"].startswith("You asked")][0]


def test_validator_rejects_bad_records():
    st = Counter()
    assert not cog._valid({"messages": [cog.U("hi")]}, st)
    assert not cog._valid({"messages": [cog.A("x"), cog.U("y")]}, st)
    assert not cog._valid({"messages": [cog.U("x"), cog.A("  ")]}, st)
    assert not cog._valid({"messages": [cog.U("Bob has number0 apples"), cog.A("3")]}, st)
    assert not cog._valid({"messages": [cog.U("a"), cog.A("b"), cog.U("c")]}, st)
    assert cog._valid({"messages": [cog.U("Is it?"), cog.A("Yes.")]}, st)


def test_prepare_maps_new_categories_and_excludes_replaced_sources():
    from krishna.data.prepare import CATEGORY_TO_TASK, SOURCE_POLICY
    assert CATEGORY_TO_TASK["semantic"] == "reasoning" and CATEGORY_TO_TASK["concepts"] == "reasoning"
    for src in ("ceshine/multinli-nyu", "mathurinache/proofwriter", "va6573/meld-text-data"):
        assert "exclude" in SOURCE_POLICY[src]
    assert "exclude" not in SOURCE_POLICY.get("cog/snli", {})


def test_correction_recomputes_with_same_numbers():
    rng = random.Random(3)
    for _ in range(1000):
        q, a, r, x, y, op = xt.arithmetic_ops(rng)
        q2, a2, r2 = xt.correct_arith(rng, x, y, op)
        assert r2 in {x + y, x - y, x * y} | ({x // y} if y and x % y == 0 else set())
        assert r2 is not None and str(r2) in a2


def test_greeting_regex():
    assert xt.GREETING_RE.match("hi how are you today") and xt.GREETING_RE.match("Hello!")
    assert not xt.GREETING_RE.match("highway robbery?")


def test_mathqa_detokenise():
    assert cog._detok("the banker ' s gain is rs . 36 , what ' s ( x ) ?") == "The banker's gain is rs. 36, what's (x)?"
    assert cog._detok("rate = 12 . 5 %") == "Rate = 12.5%"


def test_held_out_split_is_deterministic():
    keys = [f"id{i}" for i in range(4000)]
    a = [cog._held_out(k, 0.05) for k in keys]
    assert a == [cog._held_out(k, 0.05) for k in keys] and 0.03 < sum(a) / len(a) < 0.07


def test_foreign_assistant_identity_filtered():
    assert cog._FOREIGN_ID.search("I am Vicuna, a language model trained by LMSYS.")
    assert cog._FOREIGN_ID.search("As ChatGPT, I can't browse.")
    assert not cog._FOREIGN_ID.search("Here are three small mATX cases you could consider.")
