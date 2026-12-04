"""Cognitive dataset expansion v1: acquire + convert semantic, concept, reasoning, dialogue, math, code and
summarization datasets into chat JSONL that `friendlm dataset prepare` reads.

Output per source:  datasets/raw/<category>/cog__<name>/part_0000.jsonl   (+ .done marker)
Held-out eval:      datasets/eval/cognitive/<name>.jsonl                   (never under raw/, never trained)
Manifest:           datasets/manifests/cognitive_v1.json                   (provenance, license, counts, rejects)

It also converts local raw copies whose generic adapter conversion was broken (audit 2026-12-04):
SNLI/MultiNLI/STS-B (TSV/CSV read as text or README-as-chat), WordNet x3 / ProofWriter (0 records),
MELD (adjacent utterances of different speakers paired as user/assistant). The originals are excluded in
krishna/data/prepare.py SOURCE_POLICY, so raw data is never deleted.

    python scripts/build_cognitive_data.py              # all sources
    python scripts/build_cognitive_data.py wic copa     # selected
    python scripts/build_cognitive_data.py --force ...  # rebuild finished sources
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "datasets" / "raw"
EVAL = ROOT / "datasets" / "eval" / "cognitive"
MANIFEST = ROOT / "datasets" / "manifests" / "cognitive_v1.json"
csv.field_size_limit(10_000_000)


def U(t):
    return {"role": "user", "content": t}


def A(t):
    return {"role": "assistant", "content": t}


def chat(*msgs):
    return {"messages": list(msgs)}


def pick(rng, options):
    return options[rng.randrange(len(options))]


def hf(repo, cfg=None, split="train", rev=None):
    from datasets import load_dataset
    kw = {"streaming": True}
    if rev:
        kw["revision"] = rev
    return load_dataset(repo, cfg, split=split, **kw)


def _tsv(path, header=True):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        cols = next(r) if header else None
        for row in r:
            yield dict(zip(cols, row)) if header else row


def _csv(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        yield from csv.DictReader(f)


# --------------------------------------------------------------------------- semantic
NLI_Q = ['Premise: "{p}"\nHypothesis: "{h}"\nDoes the premise imply the hypothesis?',
         'If "{p}" is true, is "{h}" also true?',
         'Sentence A: {p}\nSentence B: {h}\nDoes A entail B, contradict it, or neither?',
         'Given that {p_l} can we conclude that {h_l}',
         'Read this: "{p}"\nNow, is it true that "{h}"?']
NLI_A = {"entailment": ["Yes. The first sentence implies the second.", "Yes, that follows.",
                        "Entailment: if the first is true, the second must be true too."],
         "contradiction": ["No. The two sentences contradict each other.", "No, that contradicts it.",
                           "Contradiction: both cannot be true at the same time."],
         "neutral": ["Not necessarily. The first sentence doesn't say either way.",
                     "We can't tell; it might be true, but the premise doesn't establish it.",
                     "Neither: the second sentence is possible but not implied."]}


def _nli(rng, p, h, label):
    q = pick(rng, NLI_Q).format(p=p, h=h, p_l=p[0].lower() + p[1:] if p else p,
                                h_l=(h[0].lower() + h[1:]).rstrip(".") + "?" if h else h)
    return chat(U(q), A(pick(rng, NLI_A[label])))


def snli(rng, cap):
    d = RAW / "semantic" / "stanfordu__stanford-natural-language-inference-corpus"
    def gen(fname):
        for r in _csv(d / fname):
            if r.get("gold_label") in NLI_A and r["sentence1"].strip() and r["sentence2"].strip():
                yield _nli(rng, r["sentence1"].strip(), r["sentence2"].strip(), r["gold_label"])
    return gen("snli_1.0_train.csv"), gen("snli_1.0_test.csv")


def mnli(rng, cap):
    d = RAW / "semantic" / "ceshine__multinli-nyu"
    def gen(fname):
        for r in _tsv(d / fname):
            if r.get("gold_label") in NLI_A and r.get("sentence1", "").strip() and r.get("sentence2", "").strip():
                yield _nli(rng, r["sentence1"].strip(), r["sentence2"].strip(), r["gold_label"])
    return gen("multinli_1.0_train.txt"), gen("multinli_1.0_dev_matched.txt")


def _sts_words(s):
    return ("they mean the same thing" if s >= 4.5 else "they mean almost the same thing" if s >= 3.5
            else "they are roughly similar but differ in important details" if s >= 2.5
            else "they share a topic but say different things" if s >= 1.5
            else "they are only loosely related" if s >= 0.5 else "they are unrelated")


def stsb(rng, cap):
    d = RAW / "semantic" / "ayan78__stsbenchmark"
    qs = ['How similar in meaning are these two sentences?\n1. {a}\n2. {b}',
          'Do these sentences say the same thing?\n"{a}"\n"{b}"',
          'Rate the semantic similarity (0-5) of: "{a}" and "{b}"']
    def gen(fname):
        for row in _tsv(d / fname, header=False):
            if len(row) < 7:
                continue
            try:
                s = float(row[4])
            except ValueError:
                continue
            a, b = row[5].strip(), row[6].strip()
            if a and b:
                yield chat(U(pick(rng, qs).format(a=a, b=b)),
                           A(f"About {s:.1f} out of 5: {_sts_words(s)}."))
    return gen("sts-train.csv"), gen("sts-test.csv")


def wic(rng, cap):
    qs = ['Does the word "{w}" mean the same thing in these two sentences?\n1. {a}\n2. {b}',
          'In "{a}" and "{b}", is "{w}" used with the same meaning?',
          'Word: {w}\nSentence 1: {a}\nSentence 2: {b}\nSame sense or different sense?']
    def gen(split):
        for ex in hf("aps/super_glue", "wic", split):
            same = ex["label"] == 1
            w = ex["word"]
            yield chat(U(pick(rng, qs).format(w=w, a=ex["sentence1"], b=ex["sentence2"])),
                       A(f'Yes, "{w}" has the same meaning in both sentences.' if same else
                         f'No, "{w}" is used with a different meaning in each sentence.'))
    return gen("train"), gen("validation")


# --------------------------------------------------------------------------- concepts
def _wordnet(kind, rng, cap):
    names = {"synonyms": "duketemon__wordnet-synonyms", "antonyms": "duketemon__antonyms-wordnet",
             "hypernyms": "duketemon__hypernyms-wordnet"}
    path = RAW / "concepts" / names[kind] / f"{kind}.csv"
    # The part of speech is always stated: WordNet answers are sense-specific ("cat" as a verb -> "keep down").
    qs = {"synonyms": ["What is another word for \"{w}\" ({pos})?", "Give a synonym of the {pos} \"{w}\".",
                       "What words mean the same as the {pos} \"{w}\"?"],
          "antonyms": ["What is the opposite of \"{w}\" ({pos})?", "Give an antonym of the {pos} \"{w}\".",
                       "What word means the opposite of the {pos} \"{w}\"?"],
          "hypernyms": ["What kind of thing is a \"{w}\" ({pos})?", "The {pos} \"{w}\" is a type of what?",
                        "What broader category does the {pos} \"{w}\" belong to?"]}

    def gen():
        rows = list(_csv(path))
        rng.shuffle(rows)
        for r in rows:
            w, pos = r["lemma"].strip(), r["part_of_speech"].strip()
            vals = [v.strip() for v in re.split(r"[;|]", r.get(kind, "")) if v.strip() and v.strip() != w]
            vals = list(dict.fromkeys(vals))[:4]
            if not vals or not re.search(r"[a-zA-Z]{2}", w) or "_" in w:
                continue
            if kind == "hypernyms" and (re.fullmatch(r"[\d.]+", w)):
                continue
            ans = {"synonyms": f'"{w}" can also be expressed as: {", ".join(vals)}.',
                   "antonyms": f'The opposite of "{w}" is "{vals[0]}".' if len(vals) == 1 else
                               f'Opposites of "{w}" include: {", ".join(vals)}.',
                   "hypernyms": f'A {w} is a kind of {vals[0]}.' if len(vals) == 1 else
                                f'"{w}" is a kind of {" / ".join(vals)}.'}[kind]
            yield chat(U(pick(rng, qs[kind]).format(w=w, pos=pos)), A(ans))
    return gen(), iter(())


CN_REL = {  # relation -> (question templates, answer template); {s}=start concept, {e}=joined ends
    "IsA": (["What is {s}?", "What kind of thing is {s}?"], "{S} is a kind of {e}."),
    "PartOf": (["What is {s} part of?"], "{S} is part of {e}."),
    "HasA": (["What does {s} have?", "What parts does {s} have?"], "{S} has {e}."),
    "UsedFor": (["What is {s} used for?", "What can you use {s} for?"], "{S} is used for {e}."),
    "CapableOf": (["What can {s} do?"], "{S} can {e}."),
    "AtLocation": (["Where would you find {s}?", "Where is {s} usually found?"], "You'd find {s} at {e}."),
    "Causes": (["What can {s} cause?", "What does {s} lead to?"], "{S} can cause {e}."),
    "HasPrerequisite": (["What do you need before {s}?"], "Before {s}, you need {e}."),
    "HasProperty": (["What is {s} like?", "Describe a property of {s}."], "{S} is {e}."),
    "MotivatedByGoal": (["Why would someone {s}?"], "People {s} because they want {e}."),
    "Desires": (["What does {s} want?"], "{S} wants {e}."),
    "MadeOf": (["What is {s} made of?"], "{S} is made of {e}."),
    "Antonym": (["What is the opposite of {s}?"], "The opposite of {s} is {e}."),
    "Synonym": (["What is another word for {s}?"], "{S} means about the same as {e}."),
    "CreatedBy": (["What creates {s}?"], "{S} is created by {e}."),
    "ReceivesAction": (["What can be done to {s}?"], "{S} can be {e}."),
}


def conceptnet(rng, cap):
    def gen():
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        cur = None
        def flush(key):
            ends = list(dict.fromkeys(groups.pop(key, [])))[:4]
            if not ends:
                return None
            s, rel = key
            qs, at = CN_REL[rel]
            e = ", ".join(ends[:-1]) + (" and " if len(ends) > 1 else "") + ends[-1]
            return chat(U(pick(rng, qs).format(s=s)), A(at.format(s=s, S=s[0].upper() + s[1:], e=e)))
        seen = 0
        for ex in hf("openworld-domains/conceptnet-full-en-essentials"):
            seen += 1
            rel, s, e = ex.get("relation_text"), (ex.get("start_text") or "").strip(), (ex.get("end_text") or "").strip()
            if rel not in CN_REL or not s or not e or s == e or len(s) > 40 or len(e) > 60:
                continue
            if not ex.get("start_uri", "").startswith("/c/en/") or not ex.get("end_uri", "").startswith("/c/en/"):
                continue
            key = (s, rel)
            if cur is not None and key != cur and cur in groups:
                rec = flush(cur)
                if rec and rng.random() < 0.5:        # subsample: keeps breadth, halves near-template volume
                    yield rec
            cur = key
            groups[key].append(e)
            if seen > 6_000_000:
                break
    return gen(), iter(())


# Wikidata relations with a natural question form; others are skipped (ids, coordinates, external identifiers).
WD_REL = {
    "instance of": "What is {s}?", "subclass of": "What kind of thing is {s}?", "part of": "What is {s} part of?",
    "has part(s)": "What are the parts of {s}?", "country": "Which country is {s} in?",
    "capital": "What is the capital of {s}?", "capital of": "What is {s} the capital of?",
    "continent": "Which continent is {s} on?", "located in the administrative territorial entity": "Where is {s} located?",
    "official language": "What is the official language of {s}?", "currency": "What currency does {s} use?",
    "occupation": "What does {s} do for a living?", "country of citizenship": "What is {s}'s nationality?",
    "place of birth": "Where was {s} born?", "place of death": "Where did {s} die?",
    "author": "Who wrote {s}?", "director": "Who directed {s}?", "composer": "Who composed {s}?",
    "performer": "Who performed {s}?", "genre": "What genre is {s}?", "founded by": "Who founded {s}?",
    "headquarters location": "Where is {s} headquartered?", "manufacturer": "Who makes {s}?",
    "educated at": "Where did {s} study?", "award received": "What awards has {s} received?",
    "notable work": "What is {s} known for?", "spouse": "Who is {s}'s spouse?", "father": "Who is {s}'s father?",
    "mother": "Who is {s}'s mother?", "child": "Who are {s}'s children?", "parent taxon": "What group does {s} belong to?",
    "country of origin": "Where does {s} come from?", "member of political party": "Which party is {s} a member of?",
    "languages spoken, written or signed": "What languages does {s} speak?", "position held": "What positions has {s} held?",
    "field of work": "What field does {s} work in?", "named after": "What is {s} named after?",
    "shares border with": "What does {s} share a border with?", "language of work or name": "What language is {s} in?",
    "original language of film or TV show": "What language is {s} in?", "sport": "What sport is {s} associated with?",
    "member of sports team": "Which teams has {s} played for?", "employer": "Who has {s} worked for?",
    "religion or worldview": "What is {s}'s religion?", "influenced by": "Who influenced {s}?",
    "location": "Where is {s}?", "owned by": "Who owns {s}?", "developer": "Who developed {s}?",
    "publisher": "Who published {s}?", "material used": "What is {s} made of?", "follows": "What came before {s}?",
    "followed by": "What came after {s}?",
}


def wikidata(rng, cap):
    def label_ok(x):
        return x and not re.fullmatch(r"[QP]\d+", x) and len(x) <= 60 and not x.startswith("Category:")
    def gen():
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        cur = None
        def emit(key):
            ends = list(dict.fromkeys(groups.pop(key, [])))[:5]
            s, rel = key
            e = ", ".join(ends[:-1]) + (" and " if len(ends) > 1 else "") + ends[-1]
            return chat(U(WD_REL[rel].format(s=s)), A(f"{rel[0].upper() + rel[1:]} of {s}: {e}."))
        seen = 0
        for ex in hf("RJZ/wikidata_triple_en"):
            seen += 1
            s, rel, e = ex.get("s_label"), ex.get("r_label"), ex.get("e_label")
            if rel not in WD_REL or not label_ok(s) or not label_ok(e) or s == e:
                continue
            key = (s, rel)
            if cur is not None and key != cur and cur in groups:
                if rng.random() < 0.3:              # subsample: entities are many, keep breadth over depth
                    yield emit(cur)
                else:
                    groups.pop(cur, None)
            cur = key
            groups[key].append(e)
            if seen > 30_000_000:
                break
    return gen(), iter(())


# --------------------------------------------------------------------------- reasoning
def proofwriter(rng, cap):
    base = RAW / "reasoning" / "mathurinache__proofwriter" / "OWA" / "depth-3"
    def gen(fname):
        with open(base / fname, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                qs = list(d["questions"].values())
                rng.shuffle(qs)
                msgs = []
                for i, q in enumerate(qs[:4]):            # one theory, several questions = one multi-turn record
                    ans = q["answer"]
                    head = {True: "True.", False: "False.", "Unknown": "Unknown."}.get(ans, str(ans) + ".")
                    steps = []
                    for p in (q.get("proofsWithIntermediates") or [])[:1]:
                        ints = p.get("intermediates") or {}
                        if isinstance(ints, dict):
                            steps = [v["text"] for k, v in sorted(ints.items(), key=lambda kv: -int(kv[0][3:] or 0))]
                    if ans == "Unknown":
                        body = " The facts and rules neither prove nor disprove it."
                    elif q.get("QDep", 0) == 0:
                        body = " It is stated directly." if ans is True else " Its negation is stated directly."
                    elif steps:
                        body = " Reasoning: " + " ".join(steps) + (" So it is true." if ans is True else " So it is false.")
                    else:
                        body = ""
                    stmt = q["question"]
                    u = (f"{d['theory']}\n\nBased only on the text above, is this statement true, false, or unknown? "
                         f"{stmt}") if i == 0 else f"And this one: {stmt}"
                    msgs += [U(u), A(head + body)]
                if msgs:
                    yield {"messages": msgs}
    return gen("meta-train.jsonl"), gen("meta-test.jsonl")


def prontoqa(rng, cap):
    def gen_train():
        for ex in hf("longface/prontoqa-train"):
            m = re.match(r"###Context:\s*(.*?)\s*Is the following statement true or false\?\s*(.*?)\s*###(?:Answer|Response):?\s*(.*)",
                         ex["prompt"], re.S)
            if not m:
                continue
            ctx, stmt, resp = (x.strip() for x in m.groups())
            if not re.search(r"\b(True|False)\b", resp):
                continue
            yield chat(U(f"{ctx}\nIs the following statement true or false? {stmt}"), A(resp))
    def gen_eval():
        for ex in hf("renma/ProntoQA", split="validation"):
            yield chat(U(f"{ex['context']}\n{ex['question']}"), A(ex["answer"]))
    return gen_train(), gen_eval()


def clutrr(rng, cap):
    def facts(node, out):
        if isinstance(node, dict):
            for k, v in node.items():
                for x in v:
                    facts(x, out) if isinstance(x, dict) else out.append(x)
        return out
    def gen(split):
        for ex in hf("CLUTRR/v1", "default", split, rev="refs/convert/parquet"):
            try:
                a, b = ast.literal_eval(ex["query"])
                proof = ast.literal_eval(ex["proof_state"])
            except Exception:
                continue
            story = re.sub(r"\[([^\]]+)\]", r"\1", ex["story"]).strip()
            rel = ex["target_text"]
            chain = []
            for p in proof[:1]:
                for (x, r, y) in facts(p, []):
                    chain.append(f"{y} is {x}'s {r}.")
            reason = (" " + " ".join(chain)) if 1 < len(chain) <= 6 else ""
            yield chat(U(f"{story}\n\nHow is {b} related to {a}?"),
                       A(f"{b} is {a}'s {rel}.{(' Because:' + reason) if reason else ''}"))
    return gen("train"), gen("test")


def copa(rng, cap):
    def gen(split):
        for ex in hf("pkavumba/balanced-copa", split=split):
            q = "What was the cause?" if ex["question"] == "cause" else "What happened as a result?"
            ans = ex["choice1"] if ex["label"] == 0 else ex["choice2"]
            yield chat(U(f"{ex['premise']} {q}\nA) {ex['choice1']}\nB) {ex['choice2']}"),
                       A(f"{'A' if ex['label'] == 0 else 'B'}) {ans}"))
    return gen("train"), gen("test")


def siqa(rng, cap):
    def gen(split):
        for ex in hf("allenai/social_i_qa", split=split, rev="refs/convert/parquet"):
            opts = [ex["answerA"], ex["answerB"], ex["answerC"]]
            try:
                k = int(ex["label"]) - 1
            except ValueError:
                continue
            if not 0 <= k < 3:
                continue
            yield chat(U(f"{ex['context']}\n{ex['question']}\nA) {opts[0]}\nB) {opts[1]}\nC) {opts[2]}"),
                       A(f"{'ABC'[k]}) {opts[k]}"))
    return gen("train"), gen("validation")


# --------------------------------------------------------------------------- dialogue
def blended_skill_talk(rng, cap):
    def gen(split):
        for ex in hf("ParlAI/blended_skill_talk", split=split, rev="refs/convert/parquet"):
            turns = [t for t in ex["previous_utterance"] if t.strip()]
            if len(turns) % 2:
                turns = turns[1:]
            for f, g in zip(ex["free_messages"], ex["guided_messages"]):
                turns += [f, g]
            msgs = [U(t.strip()) if i % 2 == 0 else A(t.strip()) for i, t in enumerate(turns) if t.strip()]
            if len(msgs) >= 4:
                yield {"messages": msgs}
    return gen("train"), gen("test")


def multiwoz(rng, cap):
    def gen(split):
        for ex in hf("pfb30/multi_woz_v22", split=split, rev="refs/convert/parquet"):
            t = ex["turns"]
            msgs = [U(u.strip()) if s == 0 else A(u.strip()) for s, u in zip(t["speaker"], t["utterance"])]
            if len(msgs) >= 2 and all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)):
                yield {"messages": msgs}
    return gen("train"), gen("test")


def meld(rng, cap):
    d = RAW / "emotion" / "va6573__meld-text-data"
    qs = ["How is {sp} feeling in the last line?", "What emotion is {sp} expressing at the end?",
          "Which emotion best describes {sp}'s last line?"]
    def gen(fname):
        dialogs = defaultdict(list)
        for r in _csv(d / fname):
            dialogs[r["Dialogue_ID"]].append(r)
        for rows in dialogs.values():
            rows.sort(key=lambda r: int(r["Utterance_ID"]))
            for i, r in enumerate(rows):
                if r["Emotion"] == "neutral" and rng.random() < 0.8:      # neutral is ~47%; keep some
                    continue
                ctx = rows[max(0, i - 3): i + 1]
                fix = lambda s: s.replace("\x92", "'").replace("\x91", "'").replace("\x85", "...").replace("’", "'")
                script = "\n".join(f"{c['Speaker']}: {fix(c['Utterance'])}" for c in ctx)
                yield chat(U(f"{script}\n\n{pick(rng, qs).format(sp=r['Speaker'])}"),
                           A(f"{r['Speaker']} sounds {r['Emotion'].replace('joy', 'happy').replace('anger', 'angry').replace('sadness', 'sad').replace('fear', 'afraid').replace('disgust', 'disgusted').replace('surprise', 'surprised')}."))
    return gen("train_sent_emo.csv"), gen("test_sent_emo.csv")


# --------------------------------------------------------------------------- math / code / summaries
MATH_CFG = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]


def math_competition(rng, cap):
    def gen(split):
        for cfg in MATH_CFG:
            for ex in hf("EleutherAI/hendrycks_math", cfg, split):
                if "\\boxed" not in ex["solution"] or len(ex["solution"]) > 1800:
                    continue
                yield chat(U(ex["problem"].strip()), A(ex["solution"].strip()))
    return gen("train"), gen("test")


def codesearchnet(rng, cap):
    def gen(split):
        for ex in hf("claudios/code_search_net", "python", split):
            doc = (ex.get("func_documentation_string") or "").strip().split("\n\n")[0].strip()
            code = ex.get("whole_func_string") or ""
            if not (20 <= len(doc) <= 300) or not (80 <= len(code) <= 1500) or not doc[0].isalpha():
                continue
            if re.search(r"(?i)\b(todo|fixme|deprecated)\b", doc):
                continue
            yield chat(U(f"Write a Python function that does the following: {doc}"), A(code.strip()))
    return gen("train"), gen("test")


def cnn_dailymail(rng, cap):
    qs = ["Summarize this article in a few sentences:\n\n{a}", "Give me the key points of this news story:\n\n{a}",
          "{a}\n\nTL;DR?"]
    def gen(split):
        for ex in hf("abisee/cnn_dailymail", "3.0.0", split):
            art = re.sub(r"^.*?\(CNN\)\s*--\s*", "", ex["article"].strip())[:6000]
            if len(art) > 1800 or len(art) < 400:            # model context is 512 tokens
                continue
            yield chat(U(pick(rng, qs).format(a=art)), A(re.sub(r"\s*\n\s*", " ", ex["highlights"].strip())))
    return gen("train"), gen("test")


def samsum(rng, cap):
    qs = ["Summarize this conversation:\n\n{d}", "{d}\n\nWhat was this chat about?",
          "Here's a chat log:\n{d}\n\nGive me a one-line summary."]
    def gen(split):
        for ex in hf("knkarthick/samsum", split=split):
            dlg, s = (ex.get("dialogue") or "").strip(), (ex.get("summary") or "").strip()
            if dlg and s and len(dlg) < 1800:
                yield chat(U(pick(rng, qs).format(d=dlg)), A(s))
    return gen("train"), gen("test")


# --------------------------------------------------------------------------- local copies the generic adapter missed
def _held_out(key: str, frac: float) -> bool:
    """Deterministic split by id: the same record is always on the same side."""
    return int(hashlib.blake2b(key.encode(), digest_size=4).hexdigest(), 16) / 2 ** 32 < frac


# Other assistants' self-descriptions ("I am Vicuna, trained by LMSYS") contradict FriendLM's identity.
_FOREIGN_ID = re.compile(r"(?i)\b(chat ?gpt|openai|gpt-?[34]|vicuna|lmsys|koala|alpaca|llama|claude|anthropic|bard|"
                         r"palm|chatglm|tsinghua|dolly|databricks|stablelm|stability ai|oasst|open ?assistant|"
                         r"fastchat|mosaicml|rwkv|large model systems)\b")


def chatbot_arena(rng, cap):
    """The human-preferred side of each Chatbot Arena battle (ties / both-bad skipped). The file is JSONL despite
    its .json name, which is why the generic adapter produced 0 records."""
    p = RAW / "friendly" / "lmsysorg__chatbot-arena-conversations" / "chatbot_arena_conversations.json"

    def gen(want_eval):
        with open(p, encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                if ex.get("language") != "English" or ex.get("winner") not in ("model_a", "model_b"):
                    continue
                if (ex.get("openai_moderation") or {}).get("flagged"):
                    continue
                if _held_out(ex["question_id"], 0.03) != want_eval:
                    continue
                conv = ex["conversation_a" if ex["winner"] == "model_a" else "conversation_b"]
                msgs = [{"role": m["role"], "content": (m.get("content") or "").strip()} for m in conv]
                if sum(len(m["content"]) for m in msgs) > 2400:       # beyond the 512-token window
                    continue
                if any(m["role"] == "assistant" and _FOREIGN_ID.search(m["content"]) for m in msgs):
                    continue
                yield {"messages": msgs}
    return gen(False), gen(True)


def _detok(s: str) -> str:
    """MathQA text is lower-cased and space-tokenised ("rs . 36 , what ' s"): undo the spacing."""
    s = re.sub(r"\s+([.,?!%:;)])", r"\1", s.strip().strip('"'))
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", s)
    s = re.sub(r"(\d)\s*\.\s+(\d)", r"\1.\2", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s[:1].upper() + s[1:]


def mathqa(rng, cap):
    d = RAW / "math" / "thedevastator__dataset-for-solving-math-word-problems"

    def gen(fname):
        for r in _csv(d / fname):
            prob, rat, opts, cor = r.get("Problem", ""), r.get("Rationale", ""), r.get("options", ""), r.get("correct", "")
            # mangled symbols: U+FFFD, or mojibake (UTF-8 read as cp1252: "â€™", "ã—"); × − √ ⇒ are kept
            if re.search("[�âã€]", prob + rat + opts) or not (prob and rat and cor):
                continue
            found = dict(re.findall(r"([a-e])\s*\)\s*(.*?)(?=\s*,\s*[a-e]\s*\)|$)", opts.strip().strip("'[]")))
            if cor not in found or len(found) < 4:
                continue
            rat = re.sub(r"(?i)^\s*\"?\s*explanation\s*:\s*", "", rat)
            options = "\n".join(f"{k}) {_detok(v)}" for k, v in sorted(found.items()))
            yield chat(U(f"{_detok(prob)}\n{options}"), A(f"{_detok(rat)}\nAnswer: {cor}) {_detok(found[cor])}"))
    return gen("train.csv"), gen("test.csv")


def leetcode_topics(rng, cap):
    """Problem statement -> its LeetCode topic tags and difficulty (real labels; there are no solutions in this
    copy, so no code is generated for it)."""
    p = RAW / "dsa" / "jaydeepagravat94583__leetcode" / "leetcode.csv"
    qs = ["Which data structures or techniques does this problem need, and how hard is it?",
          "What topics does this coding problem involve? How difficult is it?",
          "Classify this problem by topic and difficulty."]

    def gen(want_eval):
        for r in _csv(p):
            desc = (r.get("problem_description") or "").replace("\xa0", " ").strip()
            tags = [t.strip(" '\"") for t in (r.get("topic_tags") or "").split(",") if t.strip(" '\"")]
            if len(desc) < 40 or not tags or r.get("difficulty") not in ("Easy", "Medium", "Hard"):
                continue
            if _held_out(r.get("id", desc), 0.05) != want_eval:
                continue
            title = re.sub(r"^\d+\.\s*", "", r.get("title", "")).strip()
            yield chat(U(f"{title}: {desc}\n\n{pick(rng, qs)}"),
                       A(f"Topics: {', '.join(tags)}. Difficulty: {r['difficulty']}."))
    return gen(False), gen(True)


# --------------------------------------------------------------------------- registry
# name: (category, builder, train cap, eval cap, provenance, license, notes)
SOURCES = {
    "snli": ("semantic", snli, 50_000, 2000, "local Kaggle stanfordu/stanford-natural-language-inference-corpus",
             "CC BY-SA 4.0", "replaces broken generic conversion (README became a chat record)"),
    "multinli": ("semantic", mnli, 50_000, 2000, "local Kaggle ceshine/multinli-nyu",
                 "OANC/CC BY-SA 3.0 mix (see README)", "replaces TSV-read-as-text (parse trees were trained on)"),
    "stsb": ("semantic", stsb, 10_000, 1379, "local Kaggle ayan78/stsbenchmark", "mixed (see LICENSE.txt)",
             "headerless TSV; generic adapter produced 0 pairs"),
    "wic": ("semantic", wic, 10_000, 638, "HF aps/super_glue:wic", "CC BY-NC 4.0 (non-commercial)", ""),
    "wordnet_synonyms": ("concepts", lambda r, c: _wordnet("synonyms", r, c), 30_000, 0,
                         "local Kaggle duketemon/wordnet-synonyms", "WordNet license (permissive)", "was 0 records"),
    "wordnet_antonyms": ("concepts", lambda r, c: _wordnet("antonyms", r, c), 10_000, 0,
                         "local Kaggle duketemon/antonyms-wordnet", "WordNet license (permissive)", "was 0 records"),
    "wordnet_hypernyms": ("concepts", lambda r, c: _wordnet("hypernyms", r, c), 30_000, 0,
                          "local Kaggle duketemon/hypernyms-wordnet", "WordNet license (permissive)", "was 0 records"),
    "conceptnet": ("concepts", conceptnet, 60_000, 0, "HF openworld-domains/conceptnet-full-en-essentials",
                   "CC BY-SA 4.0 (ConceptNet 5)", "English-only, 16 relations, grouped by (concept, relation)"),
    "wikidata": ("concepts", wikidata, 60_000, 0, "HF RJZ/wikidata_triple_en", "CC0 1.0 (Wikidata)",
                 "English labelled triples, ~50 relations with natural questions, grouped by (entity, relation)"),
    "proofwriter": ("reasoning", proofwriter, 30_000, 1000, "local Kaggle mathurinache/proofwriter OWA depth-3",
                    "CC BY 4.0", "was 0 records; up to 4 questions per theory as one multi-turn record"),
    "prontoqa": ("reasoning", prontoqa, 20_000, 500, "HF longface/prontoqa-train (train), renma/ProntoQA (eval)",
                 "unspecified (train copy) / MIT", "chain-of-thought answers"),
    "clutrr": ("reasoning", clutrr, 15_000, 1000, "HF CLUTRR/v1 refs/convert/parquet", "CC BY-NC 4.0 (non-commercial)",
               "kinship reasoning with fact chain"),
    "copa": ("reasoning", copa, 5_000, 500, "HF pkavumba/balanced-copa", "CC BY 4.0", ""),
    "social_iqa": ("reasoning", siqa, 40_000, 1954, "HF allenai/social_i_qa", "CC BY 4.0",
                   "replaces Kaggle copy that produced 0 records"),
    "blended_skill_talk": ("friendly", blended_skill_talk, 10_000, 980, "HF ParlAI/blended_skill_talk",
                           "MIT (ParlAI)", "multi-turn persona+knowledge+empathy"),
    "multiwoz": ("friendly", multiwoz, 10_000, 1000, "HF pfb30/multi_woz_v22", "Apache-2.0", "task-oriented"),
    "meld": ("emotion", meld, 10_000, 1500, "local Kaggle va6573/meld-text-data", "GPL-3.0",
             "emotion recognition in dialogue; replaces cross-speaker pairing"),
    "math_competition": ("math", math_competition, 10_000, 1000, "HF EleutherAI/hendrycks_math", "MIT",
                         "solutions <= 1800 chars"),
    "codesearchnet_python": ("code", codesearchnet, 25_000, 1000, "HF claudios/code_search_net:python",
                             "per-repo OSS licenses (CodeSearchNet)", "docstring -> function"),
    "cnn_dailymail": ("information", cnn_dailymail, 15_000, 500, "HF abisee/cnn_dailymail:3.0.0", "Apache-2.0",
                      "articles 400-1800 chars (512-token context)"),
    "samsum": ("information", samsum, 15_000, 819, "HF knkarthick/samsum",
               "CC BY-NC-ND 4.0 (non-commercial, no-derivatives: research only)", ""),
    "chatbot_arena": ("friendly", chatbot_arena, 15_000, 500, "local Kaggle lmsysorg/chatbot-arena-conversations",
                      "CC BY 4.0 (conversations) / per-model terms for outputs",
                      "was 0 records (JSONL named .json); human-preferred reply, English, no foreign identities"),
    "mathqa": ("math", mathqa, 15_000, 1000, "local Kaggle thedevastator/dataset-for-solving-math-word-problems",
               "Apache-2.0 (MathQA)", "was 0 records; rationale + option, detokenised, mangled-symbol rows dropped"),
    "leetcode_topics": ("dsa", leetcode_topics, 3_000, 100, "local Kaggle jaydeepagravat94583/leetcode",
                        "scraped problem statements (see dataset page)", "was 0 records; topic + difficulty labels"),
}


def _norm_key(rec):
    return hashlib.blake2b(re.sub(r"\W+", "", json.dumps(rec["messages"]).lower()).encode(),
                           digest_size=12).hexdigest()


def _valid(rec, stats):
    msgs = rec.get("messages") or []
    if len(msgs) < 2:
        stats["reject_short"] += 1
        return False
    for i, m in enumerate(msgs):
        if m["role"] != ("user" if i % 2 == 0 else "assistant"):
            stats["reject_role_order"] += 1
            return False
        if not m["content"] or not m["content"].strip():
            stats["reject_empty_turn"] += 1
            return False
        c = m["content"]
        latex = "\\" in c or "$" in c          # \frac{a}{b} is math, not an unfilled template slot
        if (not latex and re.search(r"\{[a-z_]+\}", c)) or re.search(r"number\d\b|\[MASK\]|<unk>", c):
            stats["reject_placeholder"] += 1
            return False
    if msgs[-1]["role"] != "assistant":
        stats["reject_no_target"] += 1
        return False
    return True


def build(name, force=False):
    cat, fn, cap, ecap, prov, lic, notes = SOURCES[name]
    out = RAW / cat / f"cog__{name}"
    if (out / ".done").exists() and not force:
        print(f"[skip] {name} already built")
        return json.loads((out / ".done").read_text())
    from krishna.data.cleaning import MinHashDeduper
    rng = random.Random(f"cog-v1-{name}")
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    print(f"[start] {name} ({prov})", flush=True)
    try:
        train_it, eval_it = fn(rng, cap)
        eval_keys = set()
        eval_n = 0
        with open(EVAL / f"{name}.jsonl", "w", encoding="utf-8") as fe:
            for rec in eval_it:
                if eval_n >= ecap:
                    break
                if _valid(rec, Counter()):
                    eval_keys.add(_norm_key({"messages": rec["messages"][:1]}))
                    fe.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    eval_n += 1
        dedup = MinHashDeduper()
        seen = set()
        n = chars_asst = 0
        with open(out / "part_0000.jsonl", "w", encoding="utf-8") as fo:
            for rec in train_it:
                stats["seen"] += 1
                if not _valid(rec, stats):
                    continue
                if _norm_key({"messages": rec["messages"][:1]}) in eval_keys:
                    stats["reject_eval_overlap"] += 1
                    continue
                k = _norm_key(rec)
                if k in seen:
                    stats["dup_exact"] += 1
                    continue
                seen.add(k)
                if dedup.is_duplicate("\n".join(m["content"] for m in rec["messages"])):
                    stats["dup_near_prepare_would_drop"] += 1
                    continue
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                chars_asst += sum(len(m["content"]) for m in rec["messages"] if m["role"] == "assistant")
                if n >= cap:
                    break
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return {"name": name, "status": "FAILED", "error": f"{type(e).__name__}: {str(e)[:300]}"}
    info = {"name": name, "status": "ok" if n else "EMPTY", "category": cat, "dir": str(out.relative_to(ROOT)),
            "provenance": prov, "license": lic, "notes": notes, "train_records": n, "eval_records": eval_n,
            "eval_file": str((EVAL / f"{name}.jsonl").relative_to(ROOT)), "assistant_chars": chars_asst,
            "est_assistant_tokens": int(chars_asst / 3.8), "filter": dict(stats), "seconds": round(time.time() - t0)}
    (out / ".done").write_text(json.dumps(info))
    print(f"[done] {name}: {n:,} train / {eval_n:,} eval  ~{info['est_assistant_tokens']:,} target tok  "
          f"{dict(stats)}", flush=True)
    return info


def main(argv):
    force = "--force" in argv
    names = [a for a in argv if not a.startswith("--")] or list(SOURCES)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"version": "cognitive_v1", "sources": {}}
    for nm in names:
        manifest["sources"][nm] = build(nm, force)
        manifest["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=2))
    bad = [k for k, v in manifest["sources"].items() if v.get("status") != "ok"]
    print("FAILED/EMPTY:", bad or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
