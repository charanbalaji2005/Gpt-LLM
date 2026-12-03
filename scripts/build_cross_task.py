"""Cross-task conversations: multi-turn dialogues that switch between greetings, casual talk, emotional
support, programming, arithmetic, factual questions and reasoning, so FriendLM learns to answer the CURRENT
user turn instead of continuing the previous topic.

Turns are real single-exchange pairs from the processed data (train split for training, test split for the
held-out eval, so the two can never share an exchange) plus generated arithmetic whose answers are computed.
About 30% of conversations contain a context-DEPENDENT follow-up whose answer is verified by construction:
  * arithmetic on the previous result ("Now multiply that by 3.")
  * recall of an earlier turn ("What was the first thing I asked you?")

    python scripts/build_cross_task.py [--n 30000] [--eval 1000]
Output: datasets/raw/friendly/cog__cross_task/part_0000.jsonl, datasets/eval/cognitive/cross_task.jsonl,
        entry "cross_task" in datasets/manifests/cognitive_v1.json
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from krishna.data.response_filter import reply_problem  # noqa: E402

PROC = ROOT / "datasets" / "processed"
OUT = ROOT / "datasets" / "raw" / "friendly" / "cog__cross_task"
EVAL = ROOT / "datasets" / "eval" / "cognitive" / "cross_task.jsonl"
MANIFEST = ROOT / "datasets" / "manifests" / "cognitive_v1.json"
MAX_CHARS = 1700            # ~450 tokens: fits the 512-token context

# (pool, processed file, source filter, max user chars, max assistant chars)
POOLS = [
    ("casual", "chat_friendly", ("dailydialog", "personachat", "blended_skill_talk"), 160, 160),
    ("emotional", "chat_friendly", ("empathetic",), 220, 200),
    ("code", "chat_code", ("mbpp", "python-train", "codesearchnet"), 220, 600),
    ("facts", "chat_information", ("slimorca", "dolly", "alpaca", "trivia"), 160, 220),
    ("reasoning", "chat_reasoning", ("copa", "social_iqa", "commonsenseqa", "openbookqa", "arc"), 300, 120),
    ("word", "chat_reasoning", ("wordnet", "conceptnet", "wikidata"), 200, 200),
    ("semantic", "chat_reasoning", ("snli", "multinli", "stsb", "wic"), 320, 140),
]
# Same-topic blocks: 2-3 CONSECUTIVE exchanges from real multi-turn conversations (natural continuations).
BLOCK_SOURCES = ("dailydialog", "blended_skill_talk", "multiwoz", "personachat")
BLOCK_MAX_CHARS = 700
GREETING_RE = re.compile(r"(?i)^\W*(hi|hello|hey|good (morning|evening|afternoon))\b")
# A reply must answer what the greeting actually asked: only "how are you"-type greetings get a status reply.
GREET_ASK = ["Hi, how are you?", "Hi! How's it going?", "Hey, what's up?", "Hello, how's your day going?",
             "Hey! How are you doing today?"]
GREET_ASK_A = ["I'm doing well, thanks for asking! How are you?", "Hey! I'm good. What's on your mind?",
               "Hi! Doing great. How about you?", "Pretty good, thanks! What can I do for you?"]
GREET_PLAIN = ["Hello!", "Hey there!", "Good morning!", "Hi there", "Good evening!"]
GREET_PLAIN_A = ["Hello! How can I help you today?", "Hi! What's on your mind?",
                 "Good to hear from you! What can I do for you?", "Hey! What would you like to talk about?"]
CLOSE_U = ["Thanks!", "Thank you, that helps.", "Great, thanks a lot.", "Okay, bye!", "That's all for now, thanks."]
CLOSE_A = ["You're welcome!", "Glad I could help!", "Anytime! Take care.", "Bye! Have a good day.",
           "You're welcome. See you next time!"]
RECALL_U = ["What was the first thing I asked you?", "Remind me, what was my first question?",
            "What did I ask you at the start?"]


def arithmetic(rng):
    q, a_txt, r, *_ = arithmetic_ops(rng)
    return q, a_txt, r


def _calc(x, y, op):
    return {"+": x + y, "-": x - y, "*": x * y, "/": x // y if y else None}[op]


def arithmetic_ops(rng):
    op = rng.choice("+-*/")
    a, b = rng.randint(1, 99), rng.randint(1, 99)
    if op == "/":
        b = rng.randint(1, 12)
        a = b * rng.randint(0, 20)
        r = a // b
    else:
        r = {"+": a + b, "-": a - b, "*": a * b}[op]
    word = {"+": ["plus", "added to"], "-": ["minus"], "*": ["times", "multiplied by"], "/": ["divided by"]}[op]
    sym = {"+": "+", "-": "-", "*": "×", "/": "÷"}[op]
    q = rng.choice([f"What is {a} {rng.choice(word)} {b}?", f"what's {a} {sym} {b}", f"Calculate {a} {sym} {b}.",
                    f"Quick one: {a} {rng.choice(word)} {b}?"])
    a_txt = rng.choice([f"{r}.", f"{a} {sym} {b} = {r}.", f"It's {r}."])
    return q, a_txt, r, a, b, op


OP_WORD = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
OP_SYM = {"+": "+", "-": "-", "*": "×", "/": "÷"}


def correct_arith(rng, x, y, op):
    """The user corrects the operation they meant; the answer is recomputed from the same numbers."""
    new = rng.choice([o for o in "+-*" if o != op] + (["/"] if y and x % y == 0 and op != "/" else []))
    r = _calc(x, y, new)
    q = rng.choice([f"Sorry, I meant {x} {OP_WORD[new]} {y}.", f"Oops, I meant {OP_WORD[new]}, not {OP_WORD[op]}.",
                    f"Wait, make that {x} {OP_SYM[new]} {y}."])
    return q, rng.choice([f"No problem: {x} {OP_SYM[new]} {y} = {r}.", f"Then it's {r}."]), r


def follow_arith(rng, prev):
    k = rng.randint(2, 9)
    op = rng.choice(["*", "+", "-"])
    r = {"*": prev * k, "+": prev + k, "-": prev - k}[op]
    q = {"*": rng.choice([f"Now multiply that by {k}.", f"And times {k}?"]),
         "+": rng.choice([f"Add {k} to that.", f"Plus {k}?"]),
         "-": rng.choice([f"Now subtract {k} from that.", f"Minus {k}?"])}[op]
    sym = {"*": "×", "+": "+", "-": "-"}[op]
    return q, rng.choice([f"{prev} {sym} {k} = {r}.", f"That gives {r}."]), r


def load_pools(split, rng, per_pool=40_000):
    pools = defaultdict(list)
    for name, fname, srcs, umax, amax in POOLS:
        p = PROC / split / f"{fname}.jsonl"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                src = r.get("source", "").lower()
                if not any(s in src for s in srcs):
                    continue
                m = r["messages"]
                if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
                    continue
                u, a = m[0]["content"].strip(), m[1]["content"].strip()
                if reply_problem(a):              # aggressive / threatening / malformed reply: not a positive
                    continue
                if len(u) <= umax and len(a) <= amax and len(u) > 3 and len(a) > 1:
                    pools[name].append((u, a))
        rng.shuffle(pools[name])
        pools[name] = pools[name][:per_pool]
    p = PROC / split / "chat_friendly.jsonl"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not any(s in r.get("source", "").lower() for s in BLOCK_SOURCES):
                    continue
                m = r["messages"]
                k = 2 * rng.randint(2, 3)
                if len(m) < k or any(m[i]["role"] != ("user" if i % 2 == 0 else "assistant") for i in range(k)):
                    continue
                ex = [(m[i]["content"].strip(), m[i + 1]["content"].strip()) for i in range(0, k, 2)]
                if any(reply_problem(a) or not u or not a for u, a in ex):
                    continue
                if sum(len(u) + len(a) for u, a in ex) <= BLOCK_MAX_CHARS:
                    pools["block"].append(ex)
        rng.shuffle(pools["block"])
        pools["block"] = pools["block"][:per_pool]
    return pools


def conversation(rng, pools, usage):
    msgs, kinds = [], []
    if rng.random() < 0.4:
        msgs += ([rng.choice(GREET_ASK), rng.choice(GREET_ASK_A)] if rng.random() < 0.6 else
                 [rng.choice(GREET_PLAIN), rng.choice(GREET_PLAIN_A)])
        kinds.append("greeting")
    n_core = rng.randint(2, 4)
    last_kind, last_val, last_ops = None, None, None
    pool_users = []                                          # pool-derived turns (for the eval-reuse check)
    domains = [d for d in ("casual", "emotional", "code", "facts", "reasoning", "word", "semantic", "math") if
               d == "math" or pools.get(d)]
    for _ in range(n_core):
        # context-dependent follow-ups on arithmetic (verified: computed from the previous turn)
        if last_kind == "math" and rng.random() < 0.45:
            if last_ops and rng.random() < 0.35:
                q, a, last_val = correct_arith(rng, *last_ops)
                kind, last_ops = "correction", None
            else:
                q, a, last_val = follow_arith(rng, last_val)
                kind = "math_followup"
            msgs += [q, a]
            kinds.append(kind)
            usage[kind] += 1
            continue
        if pools.get("block") and last_kind != "block" and rng.random() < 0.2:   # a same-topic stretch of a real chat
            ex = pools["block"][usage["block"] % len(pools["block"])]
            usage["block"] += 1
            if msgs and GREETING_RE.match(ex[0][0]):         # the chat already opened: skip the block's own hello
                ex = ex[1:]
            for u, a in ex:
                msgs += [u, a]
                kinds.append("same_topic")
                pool_users.append(u)
            last_kind = "block"                              # never two unrelated blocks back to back
            continue
        choices = [d for d in domains if d != last_kind]     # otherwise switch topic
        d = rng.choice(choices)
        if d == "math":
            q, a, last_val, *last_ops = arithmetic_ops(rng)
        else:
            q, a = pools[d][usage[d] % len(pools[d])]
            pool_users.append(q)
        usage[d] += 1
        msgs += [q, a]
        kinds.append(d)
        last_kind = d
    first_q_idx = 2 if kinds[0] == "greeting" else 0
    if rng.random() < 0.12 and len(msgs) >= 4:               # recall an earlier, now-irrelevant turn
        msgs += [rng.choice(RECALL_U), f'You asked: "{msgs[first_q_idx]}"']
        kinds.append("recall")
        usage["recall"] += 1
    if rng.random() < 0.3:
        msgs += [rng.choice(CLOSE_U), rng.choice(CLOSE_A)]
        kinds.append("closing")
    out = [{"role": "user" if i % 2 == 0 else "assistant", "content": c} for i, c in enumerate(msgs)]
    if sum(len(c) for c in msgs) > MAX_CHARS:
        return None, kinds
    return {"messages": out, "kinds": kinds, "pool_users": pool_users}, kinds


def build(split, n, seed):
    rng = random.Random(seed)
    pools = load_pools(split, rng)
    usage, switches, made, too_long = Counter(), Counter(), [], 0
    seen = set()
    while len(made) < n:
        rec, kinds = conversation(rng, pools, usage)
        if rec is None:
            too_long += 1
            if too_long > 20 * n:
                break
            continue
        key = json.dumps(rec["messages"])
        if key in seen:
            continue
        seen.add(key)
        for a, b in zip(kinds, kinds[1:]):
            switches["same" if a == b else "switch"] += 1
        made.append(rec)
    return made, {k: len(v) for k, v in pools.items()}, dict(usage), dict(switches), too_long


def main(argv):
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 30_000
    ne = int(argv[argv.index("--eval") + 1]) if "--eval" in argv else 1000
    t0 = time.time()
    train, pool_sizes, usage, sw, tl = build("train", n, "cross-task-v1-train")
    evals, epool, _, _, _ = build("test", 2 * ne, "cross-task-v1-test")    # over-generate: reuse is dropped
    # Eval independence: no eval conversation may reuse an underlying (pool-derived) training turn.
    used = {u for r in train for u in r["pool_users"]}
    n_before = len(evals)
    evals = [r for r in evals if not any(u in used for u in r["pool_users"])]
    eval_reuse_dropped = n_before - len(evals)
    evals = evals[:ne]
    OUT.mkdir(parents=True, exist_ok=True)
    EVAL.parent.mkdir(parents=True, exist_ok=True)
    asst = 0
    with open(OUT / "part_0000.jsonl", "w", encoding="utf-8") as f:
        for r in train:
            asst += sum(len(m["content"]) for m in r["messages"] if m["role"] == "assistant")
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with open(EVAL, "w", encoding="utf-8") as f:
        for r in evals:
            f.write(json.dumps({"messages": r["messages"], "kinds": r["kinds"]}, ensure_ascii=False) + "\n")
    info = {"name": "cross_task", "status": "ok" if train else "EMPTY", "category": "friendly",
            "dir": str(OUT.relative_to(ROOT)), "provenance": "composed from processed train pairs (eval: test pairs) "
            "+ generated arithmetic with computed answers", "license": "inherits component licenses",
            "train_records": len(train), "eval_records": len(evals), "eval_file": str(EVAL.relative_to(ROOT)),
            "assistant_chars": asst, "est_assistant_tokens": int(asst / 3.8), "train_pool_sizes": pool_sizes,
            "eval_pool_sizes": epool, "turn_usage": usage, "adjacent_turns": sw, "rejected_too_long": tl,
            "eval_dropped_for_training_reuse": eval_reuse_dropped,
            "seconds": round(time.time() - t0)}
    (OUT / ".done").write_text(json.dumps(info))
    m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"version": "cognitive_v1", "sources": {}}
    m["sources"]["cross_task"] = info
    MANIFEST.write_text(json.dumps(m, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
