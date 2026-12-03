"""Supervised data for two measured failures of knb-tiny (audit 2026-12-04):

1. "What is X?" answered with extractive fragments ("RVS III", "Bronze Age"): 22% of the information SFT data
   is SQuAD/HotpotQA/TriviaQA, whose answers are 85-99% <= 4-word spans copied from a passage, and there were
   almost no plain definition examples. -> definitions from REAL Wikipedia leads: "What is <subject>?" ->
   the article's own first one-two sentences (only the question is templated; the answer is never written here).
2. Identity ("What is your name?" -> "My name is Jim Cameron" with the fallback disabled): almost no identity
   supervision. -> identity Q&A from identity.json facts in varied phrasings (synthetic, labelled as such),
   so identity is LEARNED through normal SFT instead of the runtime fallback.

Output (read by `friendlm dataset prepare`, chat format):
    datasets/raw/information/def__wikipedia_lead/part_0000.jsonl
    datasets/raw/friendly/id__assistant_identity/part_0000.jsonl
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LEAD = re.compile(r"^(?P<subj>[A-Z][\w'\-\. ]{1,50}?)\s+(?:\([^)]{0,200}\)\s+)?(?P<verb>is|are|was|were)\s+(?P<rest>(?:a|an|the|one)\b.+)$")
Q_TEMPLATES = ["What is {s}?", "What is {s}", "Tell me about {s}.", "Explain {s}.", "What does {s} mean?",
               "Can you tell me what {s} is?", "Who or what is {s}?", "Define {s}."]
Q_PLURAL = ["What are {s}?", "Tell me about {s}.", "Explain {s}."]
Q_PAST = ["Who was {s}?", "What was {s}?", "Tell me about {s}."]


_PRONOUN = {"a", "an", "he", "she", "it", "they", "this", "these", "those", "there", "the", "we", "i", "you", "his", "her", "its"}
_CLAUSE = {"and", "but", "or", "who", "which", "that", "went", "had", "has", "was", "said", "also", "then", "when"}


def good_subject(subj: str) -> bool:
    """A lead subject must be a name/term, not a clause ('He went home and' is rejected)."""
    w = subj.split()
    return (0 < len(w) <= 6 and w[0].lower() not in _PRONOUN
            and not any(x.lower() in _CLAUSE for x in w[1:]))


def _sentences(text: str, n: int = 2) -> str:
    text = re.sub(r"\s*\([^)]{0,200}\)", "", text)              # drop pronunciation / date parentheticals
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return " ".join(parts[:n]).strip()


def definitions(limit: int = 30000, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out, seen = [], set()
    for f in sorted((ROOT / "datasets" / "raw" / "pretrain" / "hf__wikipedia").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            text = json.loads(line).get("text", "")
            first = text.split("\n", 1)[0].strip()
            m = LEAD.match(_sentences(first, 1))
            if not m:
                continue
            subj = m.group("subj").strip()
            if not good_subject(subj) or subj.lower() in seen:
                continue
            ans = _sentences(first, 2)
            if not 8 <= len(ans.split()) <= 90:
                continue
            seen.add(subj.lower())
            tmpl = {"are": Q_PLURAL, "were": Q_PAST, "was": Q_PAST}.get(m.group("verb"), Q_TEMPLATES)
            out.append({"task": "information", "source": "wikipedia_lead",
                        "messages": [{"role": "user", "content": rng.choice(tmpl).format(s=subj)},
                                     {"role": "assistant", "content": ans}]})
            if len(out) >= limit:
                return out
    return out


def identity_examples(n: int = 600, seed: int = 0) -> list[dict]:
    from krishna.identity import load_identity
    ident = load_identity()
    rng = random.Random(seed)
    name, model, creator = ident.name, ident.model, ident.creator
    purposes = ident.purpose
    qa = {
        "name": (["What is your name?", "what's your name", "Who are you?", "who r u", "Tell me your name.",
                  "What should I call you?", "Do you have a name?", "Introduce yourself.", "hi, who am I talking to?"],
                 [f"I'm {name}, an AI assistant powered by the {model} language model.", f"My name is {name}.",
                  f"I'm {name}! I'm an AI assistant built on {model}.", f"You can call me {name}."]),
        "nature": (["Are you human?", "Are you a real person?", "Are you a robot?", "Are you an AI?",
                    "Are you ChatGPT?", "Is this a bot?"],
                   [f"I'm an AI, not a human. I'm {name}, running on the {model} language model.",
                    f"No, I'm not a person. I'm {name}, an AI assistant.",
                    f"I'm an AI assistant called {name}, not ChatGPT. I run on {model}, a small model trained from scratch."]),
        "creator": (["Who made you?", "Who created you?", "Who built you?", "Who trained you?"],
                    [f"I was built by {creator}. My language model, {model}, was trained from scratch.",
                     f"{model} was created by {creator}, and I'm the assistant that runs on it."]),
        "abilities": (["What can you do?", "How can you help me?", "What are you good at?"],
                      [f"I can help with {', '.join(purposes[:-1])} and {purposes[-1]}.",
                       f"I'm good at {purposes[0]} and {purposes[1]}, and I can also help with {purposes[2]}."]),
        "age": (["What is your age?", "How old are you?", "When were you born?"],
                [f"I don't have an age like a person does. I'm {name}, an AI assistant.",
                 "I'm an AI, so I don't have a birthday or an age."]),
    }
    out = []
    keys = list(qa)
    for i in range(n):
        qs, ans = qa[keys[i % len(keys)]]
        q = rng.choice(qs)
        if rng.random() < 0.3:
            q = q.lower().rstrip("?") + rng.choice(["?", "", " ?"])
        out.append({"task": "friendly", "source": "assistant_identity_synthetic",
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": rng.choice(ans)}]})
    return out


def write(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")


if __name__ == "__main__":
    d = definitions()
    write(d, ROOT / "datasets" / "raw" / "information" / "def__wikipedia_lead" / "part_0000.jsonl")
    i = identity_examples()
    write(i, ROOT / "datasets" / "raw" / "friendly" / "id__assistant_identity" / "part_0000.jsonl")
    print(f"definitions: {len(d)}  identity: {len(i)}")
    for r in d[:3] + i[:2]:
        print("  ", r["messages"][0]["content"], "->", r["messages"][1]["content"][:110])
