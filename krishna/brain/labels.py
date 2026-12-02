"""Supervision for the cognitive heads (HCCE section 1, 5, 6). Every label is either a real dataset label or a
DOCUMENTED deterministic labelling function of the data (weak supervision). Nothing here is an answer the
model gives to users; these are training targets for small classification heads.

    intent          the record's task (friendly / information / reasoning / math / code / dsa)  - dataset label
    emotion         GoEmotions human annotations (28 labels -> 8 HCCE classes)                  - dataset label
    dialogue act    act of the REFERENCE reply (what a good reply did), from its surface form   - weak label
    length          reference reply length bucket                                             - exact
    follow_up       reference reply asks a question                                           - exact
    clarify         reference reply asks for clarification                                     - weak label
    complexity      task + prompt length                                                       - weak label
The planner learns to predict the reply's act/length/follow-up from the CONTEXT alone, then the decoder is
conditioned on that plan: deciding what to communicate is separated from generating the sentence.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from krishna.config import RAW_DIR, TASKS

INTENTS = TASKS
EMOTIONS = ["neutral", "happiness", "excitement", "sadness", "anger", "frustration", "confusion", "fear"]
ACTS = ["greeting", "question", "inform", "empathy", "thanks", "apology", "suggestion", "agreement",
        "farewell", "clarification"]
LENGTHS = ["short", "medium", "long"]
COMPLEXITY = ["simple", "moderate", "complex"]

GOEMO_28 = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
            "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
            "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
            "remorse", "sadness", "surprise", "neutral"]
GOEMO_TO_8 = {
    **{k: "happiness" for k in ("joy", "amusement", "approval", "gratitude", "love", "optimism", "relief", "pride",
                                 "admiration", "caring", "desire")},
    "excitement": "excitement", "surprise": "excitement",
    **{k: "sadness" for k in ("sadness", "disappointment", "grief", "remorse", "embarrassment")},
    "anger": "anger", "disgust": "anger",
    "annoyance": "frustration", "disapproval": "frustration",
    "confusion": "confusion",
    "fear": "fear", "nervousness": "fear",
    "neutral": "neutral", "curiosity": "neutral", "realization": "neutral",
}

_GREET = re.compile(r"^\W*(hi|hello|hey|good (morning|afternoon|evening)|greetings|namaste|howdy)\b", re.I)
_FAREWELL = re.compile(r"\b(bye|goodbye|see you|take care|good night|talk (to you )?later)\b", re.I)
_THANKS = re.compile(r"\b(thank you|thanks|thank u|appreciate it)\b", re.I)
_APOLOGY = re.compile(r"\b(i'?m sorry|i apologi[sz]e|my apologies|sorry about)\b(?! to hear)", re.I)
_EMPATHY = re.compile(r"\b(sorry to hear|that must (be|have been)|i understand|i can imagine|that sounds (hard|tough|"
                      r"awful|terrible|difficult|scary|stressful)|congratulations|congrats|i'?m (so )?(happy|glad) "
                      r"for you|that'?s (great|awesome|wonderful|amazing|terrible|awful) (news)?)\b", re.I)
_SUGGEST = re.compile(r"\b(you (should|could|might|may want to)|try (to|using)?|i (would|'d) (suggest|recommend)|"
                      r"how about|why don'?t you|consider)\b", re.I)
_AGREE = re.compile(r"^\W*(yes|yeah|yep|sure|of course|absolutely|agreed|i agree|exactly|right|ok(ay)?)\b", re.I)
_CLARIFY = re.compile(r"\b(what do you mean|could you (clarify|explain|be more specific)|can you tell me more|"
                      r"which (one|part)|do you mean)\b", re.I)


def dialogue_act(reply: str) -> str:
    """Act of a reply from its surface form (first matching rule wins; order = specificity)."""
    t = reply.strip()
    if _CLARIFY.search(t):
        return "clarification"
    if _GREET.search(t) and len(t.split()) <= 25:
        return "greeting"
    if _FAREWELL.search(t) and len(t.split()) <= 25:
        return "farewell"
    if _THANKS.search(t) and len(t.split()) <= 20:
        return "thanks"
    if _APOLOGY.search(t):
        return "apology"
    if _EMPATHY.search(t):
        return "empathy"
    if _SUGGEST.search(t):
        return "suggestion"
    if _AGREE.search(t) and len(t.split()) <= 12:
        return "agreement"
    if t.endswith("?") and len(t.split()) <= 30:
        return "question"
    return "inform"


def length_bucket(reply: str) -> str:
    n = len(reply.split())
    return "short" if n < 10 else "medium" if n < 40 else "long"


def complexity(task: str, user: str) -> str:
    n = len(user.split())
    if task in ("reasoning", "math", "dsa") or (task == "code" and n > 15):
        return "complex"
    if task in ("information", "code") or n > 30:
        return "moderate"
    return "simple"


def record_labels(r: dict) -> dict[str, int]:
    """Weak labels for one chat record (last exchange). -100 = no label (ignored by the loss)."""
    msgs = r.get("messages", [])
    reply = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""
    user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    task = r.get("task", "friendly")
    return {"intent": INTENTS.index(task) if task in INTENTS else -100,
            "act": ACTS.index(dialogue_act(reply)) if reply else -100,
            "length": LENGTHS.index(length_bucket(reply)) if reply else -100,
            "follow_up": int("?" in reply) if reply else -100,
            "clarify": int(dialogue_act(reply) == "clarification") if reply else -100,
            "complexity": COMPLEXITY.index(complexity(task, user)),
            "emotion": -100}


def goemotions(split: str = "train", root: Path | None = None) -> list[tuple[str, int]]:
    """(text, 8-class emotion id) from the official GoEmotions split (first annotated label)."""
    split = {"val": "dev"}.get(split, split)
    p = (root or RAW_DIR / "emotion" / "debarshichanda__goemotions" / "data") / f"{split}.tsv"
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 2 or not row[1]:
                continue
            first = int(row[1].split(",")[0])
            out.append((row[0], EMOTIONS.index(GOEMO_TO_8[GOEMO_28[first]])))
    return out
