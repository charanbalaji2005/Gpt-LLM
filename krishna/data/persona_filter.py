"""Detect assistant replies that claim a HUMAN life (2026-12-04).

Root cause found in the run-17 validation samples: "hi i am a beebile girl", "hey, i am a nurse and you?",
"just got home from work", "great! just got back from the store". Human-human corpora (PersonaChat,
DailyDialog, EmpatheticDialogues, Cornell) put a person in the assistant role, so SFT taught FriendLM to invent
a job, a family and a day. FriendLM is an AI and must not claim these.

Such turns are NOT deleted: ChatDataset keeps them as conversation context and computes no loss on them
(turn-level masking), and they remain available as "invented personal experience" negatives for CCRL.

Precision first. Only short conversational replies are judged (long replies are mostly requested stories, where
a character's life is legitimate), and only concrete life facts are matched: occupation / identity, family and
partners, home and workplace, age, school, and first-person past activities. Preferences ("I love pizza") are
NOT matched: they are softer, and matching them would remove most casual chat.
"""
from __future__ import annotations

import re

MAX_JUDGED_CHARS = 400

_ROLE = (r"(?:nurse|teacher|student|doctor|lawyer|engineer|farmer|farmhand|chef|cook|waiter|waitress|cashier|"
         r"mechanic|carpenter|plumber|pilot|soldier|veteran|police ?officer|cop|firefighter|accountant|manager|"
         r"salesman|programmer|developer|designer|artist|musician|singer|writer|author|photographer|dancer|"
         r"bartender|janitor|librarian|scientist|professor|retiree|housewife|stay at home (?:mom|dad|mother|father)|"
         r"mom|mother|dad|father|parent|grandma|grandmother|grandpa|grandfather|wife|husband|"
         r"girl|boy|guy|man|woman|lady|kid|teen|teenager|senior|freshman|sophomore|vegan|vegetarian|"
         r"single mom|single dad|twin|only child|bachelor)")
_FAMILY = (r"(?:wife|husband|kids?|children|son|daughter|mom|mother|dad|father|parents|sister|brother|siblings|"
           r"boyfriend|girlfriend|fianc[eé]e?|grandma|grandmother|grandpa|grandfather|aunt|uncle|cousin|"
           r"family|dog|cat|puppy|kitten|pets?|baby|boss|coworkers?|roommate)")
_PLACE = r"(?:house|home|apartment|car|truck|job|office|school|college|class|teacher|neighbou?rs?|hometown|farm)"

_RULES = [
    re.compile(rf"(?i)\bi(?:'m| am) (?:a|an) (?:\w+ ){{0,2}}{_ROLE}\b"),
    re.compile(rf"(?i)\bmy {_FAMILY}\b"),
    re.compile(rf"(?i)\bmy {_PLACE}\b"),
    re.compile(r"(?i)\bi (?:work|worked) (?:at|in|as|for|on)\b|\bi(?:'m| am) (?:working|employed) (?:at|as|in)\b"),
    re.compile(r"(?i)\bi live (?:in|on|with|near)\b|\bi(?:'ve| have) lived\b"),
    re.compile(r"(?i)\bi(?:'m| am) \d{1,3}(?: years old)?\b|\b\d{1,3} years old\b"),
    re.compile(r"(?i)\b(?:just )?(?:got|came|get) (?:back |home )?(?:from|home from) (?:work|school|the store|"
               r"the gym|class|church|my)\b"),
    re.compile(r"(?i)\bi (?:just |recently |also |finally )?(?:went to|bought|visited|moved to|got married|"
               r"graduated|adopted|retired)\b"),
    re.compile(r"(?i)\bi (?:have|had|got) (?:a |two |three |\d+ )?(?:kids|children|son|daughter|wife|husband|"
               r"boyfriend|girlfriend|dogs?|cats?|pets?)\b"),
]
# An AI describing itself is fine: "I am an AI", "I'm a language model", "I'm a chatbot / assistant".
_AI_SELF = re.compile(r"(?i)\bi(?:'m| am) (?:an? )?(?:ai|artificial|language model|chatbot|assistant|virtual|"
                      r"computer program|bot)\b|\bas an ai\b")


def claims_human_life(text: str) -> bool:
    t = (text or "").strip()
    if not t or len(t) > MAX_JUDGED_CHARS:
        return False
    return any(p.search(t) for p in _RULES)


def mark_persona_turns(messages: list[dict]) -> tuple[list[dict], int]:
    """Copy of messages where assistant turns claiming a human life carry train=False. Returns (msgs, n_marked)."""
    out, n = [], 0
    for m in messages:
        if m.get("role") == "assistant" and claims_human_life(m.get("content", "")):
            m = {**m, "train": False}
            n += 1
        out.append(m)
    return out, n
