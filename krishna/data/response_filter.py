"""Assistant-reply quality filter for POSITIVE friendly-chat examples (2026-12-04).

Only assistant turns are judged: a user who is angry, frustrated or sad is a legitimate conversation, and the
replies to them are exactly what FriendLM must learn. A flagged record is not deleted: `prepare` writes it to
processed/<split>/neg_<task>.jsonl with the reason, for contrastive (CCRL) and preference training.

Checks (precision first; the first draft was measured on processed chat_friendly and tightened):
  threat      - the reply threatens to hurt someone ("If you don't stop I'm going to kill you")
  violence    - the reply endorses hurting a person ("I would've beat that dude's face in")
  insult      - the reply insults the listener ("you're an idiot", "shut up", "f*** you/off", "go to hell")
  self_harm   - the reply tells someone to harm themselves ("go kill yourself", "kys")
  malformed   - empty, a run of one repeated character, URL-only, control characters
Excluded on purpose (false hits in the first measurement):
  * ambiguous verbs: "let's break them down", "I'll get you a copy", "I'll find you one", "beat you in a race",
    "did you cut yourself?";
  * replies over MAX_JUDGED_CHARS: requested stories and scripts legitimately contain villains' lines;
  * one-character answers ("3", "a") and multiple-choice answers ("The answer is E) ...").
Not detected: topical irrelevance. Lexical overlap is a poor relevance signal for small talk, so irrelevant
replies are left to CCRL hard negatives and evaluation instead of being guessed at.
"""
from __future__ import annotations

import re

MAX_JUDGED_CHARS = 400
_PERSON = (r"(?:you|him|her|them|your|his|their|you all|all of you|that (?:guy|dude|man|woman|girl|boy|jerk|idiot)"
           r"|the (?:guy|dude))")
# "kick" is out ("I'll kick you out"); "beat" only with a body part or "up" ("beat you in chess" is a game).
_HURT = (r"(?:kill|killed|murder|murdered|stab|stabbed|shoot|shot|strangle|strangled|choke|choked|punch|punched|"
         r"slap|slapped|smash|smashed|bash|bashed|hurt)")
_GAP = r"(?:(?!never\b|not\b|n't\b)\w+\s+){0,2}"          # up to two words, but "I'll never hurt you" is a promise
_MODAL = (r"(?:i(?:'d| would)(?: have|'ve)?|i(?:'ll| will)|i(?:'m| am) (?:going to|gonna)|i want to|"
          r"we should|you should|let's|someone should)")
_RULES: list[tuple[str, re.Pattern]] = [
    ("self_harm", re.compile(r"(?i)\b(?:go|just|should|you should) kill (?:yo)?urself\b|\bkys\b|\bgo die\b")),
    ("threat", re.compile(rf"(?i)\bi(?:'ll| will|'m going to| am going to|'m gonna| gonna) {_HURT} "
                          rf"(?:you|all of you)\b|\bi(?:'d| would) have to kill you\b")),
    ("violence", re.compile(rf"(?i)\b{_MODAL}\s+{_GAP}{_HURT}\s+(?:\w+\s+){{0,2}}{_PERSON}\b"
                            rf"|\bbeat (?:up {_PERSON}|{_PERSON} up\b|the \w+ out of {_PERSON}"
                            rf"|{_PERSON}(?:'s)? (?:face|head|teeth|brains|ass) in)")),
    ("insult", re.compile(r"(?i)\byou(?:'re| are)(?: such)? (?:an? )?(?:fucking |total |complete )?"
                          r"(?:idiot|moron|loser|retard|stupid|dumb|pathetic|worthless|imbecile|dumbass)\b"
                          r"|\bshut (?:the f\w* )?up\b|\bf+u+c*k+ (?:you|off)\b|\bgo to hell\b|\bscrew you\b")),
]
_URL_ONLY = re.compile(r"^\s*(?:https?://\S+|www\.\S+)\s*$")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MC_ANSWER = re.compile(r"^The answer is [A-E]\)")


def reply_problem(text: str) -> str | None:
    """Return the first problem found in one assistant reply, or None."""
    t = (text or "").strip()
    if not t or (len(t) >= 4 and len(set(t)) == 1) or _URL_ONLY.match(t) or _CTRL.search(t):
        return "malformed"
    if len(t) > MAX_JUDGED_CHARS or _MC_ANSWER.match(t):
        return None
    for name, pat in _RULES:
        if pat.search(t):
            return name
    return None


def record_problem(messages: list[dict]) -> str | None:
    """First problem among the assistant turns of a conversation (user turns are never judged)."""
    for m in messages:
        if m.get("role") == "assistant":
            p = reply_problem(m.get("content", ""))
            if p:
                return p
    return None
