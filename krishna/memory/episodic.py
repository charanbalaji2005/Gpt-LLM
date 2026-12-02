"""Episodic (explicit, long-term) memory in SQLite.

Two memories work together:
  * LSTM state  - implicit, compressed "feel" of the current conversation
  * Episodic DB - exact facts ("my name is Krishna", "my project uses CUDA")
Facts are scored for the prompt as:
    score = w_rel * relevance + w_imp * importance + w_rec * exp(-age_days / tau)
and packed into a small token budget (ACCMO-style adaptive context selection).
Contradictions: a new fact with the same key (e.g. "name") replaces the old one.
The user can always list / delete memories.
"""
from __future__ import annotations

import io
import math
import re
import time
from dataclasses import dataclass

from krishna.rag.bm25 import terms
from krishna.tracking import db

PATTERNS = [  # (regex, key, importance)
    (r"\bmy name is ([\w'-]+(?: [\w'-]+){0,2})", "name", 1.0),
    (r"\bcall me ([\w'-]+(?: [\w'-]+){0,1})", "name", 1.0),
    (r"\bi(?: am|'m) (?:a |an )?(student|developer|engineer|teacher|researcher|doctor)\b[^.!?]{0,60}", "role", 0.8),
    (r"\bi (?:study|am studying) ([^.!?]{3,60})", "study", 0.8),
    (r"\bi(?: am|'m) working on ([^.!?]{3,80})", "project", 0.9),
    (r"\bmy project (?:is|uses) ([^.!?]{3,80})", "project", 0.9),
    (r"\bi (?:really )?(?:like|love|enjoy) ([^.!?]{3,60})", None, 0.6),
    (r"\bi (?:hate|dislike|don't like) ([^.!?]{3,60})", None, 0.6),
    (r"\bi live in ([^.!?]{2,40})", "location", 0.8),
    (r"\bmy favou?rite ([\w ]{2,20}) is ([^.!?]{2,40})", "fav", 0.7),
    (r"\bremember (?:that )?([^!?]{3,160})", None, 0.95),
]


@dataclass
class Memory:
    id: int
    text: str
    key: str | None
    importance: float
    created: float
    last_used: float
    uses: int
    score: float = 0.0


class EpisodicMemory:
    def __init__(self, user: str = "default", w_rel=0.6, w_imp=0.25, w_rec=0.15, tau_days=30.0):
        self.user, self.w = user, (w_rel, w_imp, w_rec)
        self.tau = tau_days
        with db() as c:
            c.execute("CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, user TEXT, text TEXT, "
                      "key TEXT, importance REAL, created REAL, last_used REAL, uses INTEGER)")
            c.execute("CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, user TEXT, state BLOB, "
                      "turns INTEGER, updated REAL)")
            # exact transcript (provenance: who said it, and whether a reply was model text, tool text or a
            # fallback). Used for exact recall; generated text is NEVER promoted to a trusted fact.
            c.execute("CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, user TEXT, session TEXT, "
                      "role TEXT, content TEXT, source TEXT, created REAL)")

    # ------------------------------------------------------------ write
    @staticmethod
    def _trim(v: str) -> str:
        """Cut a captured value at the next clause: 'Krishna and I am ...' -> 'Krishna'."""
        return re.split(r"\s+(?:and|but|so|because|who|which|from|i|i'm|im)\b|[,;]", v, maxsplit=1, flags=re.I)[0].strip(" .")

    def extract_and_store(self, utterance: str) -> list[str]:
        stored = []
        for sentence in re.split(r"(?<=[.!?])\s+", utterance):
            if sentence.rstrip().endswith("?"):      # questions are requests, not facts
                continue
            stored += self._extract(sentence)
        return stored

    def _extract(self, utterance: str) -> list[str]:
        stored = []
        for pat, key, imp in PATTERNS:
            for m in re.finditer(pat, utterance, re.I):
                groups = [g for g in m.groups() if g]
                trim = key in ("name", "location", "role")
                fact_val = " ".join([self._trim(groups[0])] + groups[1:] if trim else groups).strip(" .")
                if key == "fav":
                    key = f"fav:{m.group(1).strip().lower()}"
                prefix = m.group(0)[: m.start(1) - m.start(0)]
                text = {"name": f"User's name is {fact_val}", "location": f"User lives in {fact_val}"}.get(
                    key, (prefix + fact_val).strip() if key is None or not key.startswith("fav") else m.group(0).strip())
                if key is None and pat.startswith(r"\bremember"):
                    text = fact_val
                stored.append(self.add(text, key, imp))
        return [s for s in stored if s]

    def add(self, text: str, key: str | None = None, importance: float = 0.7) -> str:
        now = time.time()
        with db() as c:
            if key:                                    # contradiction handling: newest value wins
                c.execute("DELETE FROM memories WHERE user=? AND key=?", (self.user, key))
            dup = c.execute("SELECT id FROM memories WHERE user=? AND lower(text)=lower(?)", (self.user, text)).fetchone()
            if dup:
                c.execute("UPDATE memories SET last_used=? WHERE id=?", (now, dup[0]))
                return ""
            c.execute("INSERT INTO memories(user,text,key,importance,created,last_used,uses) VALUES(?,?,?,?,?,?,0)",
                      (self.user, text, key, importance, now, now))
        return text

    def forget(self, mem_id: int | None = None, everything: bool = False) -> int:
        with db() as c:
            if everything:
                return c.execute("DELETE FROM memories WHERE user=?", (self.user,)).rowcount
            return c.execute("DELETE FROM memories WHERE user=? AND id=?", (self.user, mem_id)).rowcount

    # ------------------------------------------------------------ read
    def all(self) -> list[Memory]:
        with db() as c:
            rows = c.execute("SELECT id,text,key,importance,created,last_used,uses FROM memories WHERE user=? "
                             "ORDER BY created DESC", (self.user,)).fetchall()
        return [Memory(*r) for r in rows]

    def retrieve(self, query: str, k: int = 4, min_score: float = 0.2) -> list[Memory]:
        t0 = time.time()
        q = set(terms(query))
        recall_intent = bool(re.search(r"(?i)\b(remember|my name|who am i|about me|my project|previous|last time)\b", query))
        out = []
        for m in self.all():
            mt = set(terms(m.text))
            rel = len(q & mt) / max(1, len(q)) if q else 0.0
            if recall_intent:   # "what's my name?" -> the memory whose key the query names wins
                rel = max(rel, 1.0 if m.key and m.key.split(":")[0] in q else 0.3)
            age = (t0 - m.created) / 86400
            m.score = self.w[0] * rel + self.w[1] * m.importance + self.w[2] * math.exp(-age / self.tau)
            if rel > 0 or recall_intent or m.importance >= 0.95:
                out.append(m)
        out = [m for m in sorted(out, key=lambda m: -m.score) if m.score >= min_score][:k]
        if out:
            with db() as c:
                c.executemany("UPDATE memories SET last_used=?, uses=uses+1 WHERE id=?", [(t0, m.id) for m in out])
        return out

    # ------------------------------------------------------------ LSTM session state
    def save_state(self, session: str, state, turns: int):
        import torch
        buf = io.BytesIO()
        torch.save([s.cpu() for s in state], buf)
        with db() as c:
            c.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?,?)", (session, self.user, buf.getvalue(),
                                                                         turns, time.time()))

    def load_state(self, session: str, device="cpu"):
        import torch
        with db() as c:
            row = c.execute("SELECT state, turns FROM sessions WHERE id=? AND user=?", (session, self.user)).fetchone()
        if not row:
            return None, 0
        st = torch.load(io.BytesIO(row[0]), map_location=device)
        return (st[0].to(device), st[1].to(device)), row[1]

    def reset_session(self, session: str):
        with db() as c:
            c.execute("DELETE FROM sessions WHERE id=?", (session,))
            c.execute("DELETE FROM messages WHERE user=? AND session=?", (self.user, session))

    # ------------------------------------------------------------ exact transcript (session-isolated)
    def log_message(self, session: str, role: str, content: str, source: str = "user") -> None:
        with db() as c:
            c.execute("INSERT INTO messages(user,session,role,content,source,created) VALUES(?,?,?,?,?,?)",
                      (self.user, session, role, content, source, time.time()))

    def messages(self, session: str, limit: int = 20) -> list[dict]:
        """Most recent messages of THIS user's THIS session, oldest first."""
        with db() as c:
            rows = c.execute("SELECT role, content, source, created FROM messages WHERE user=? AND session=? "
                             "ORDER BY id DESC LIMIT ?", (self.user, session, limit)).fetchall()
        return [{"role": r, "content": t, "source": s, "created": ts} for r, t, s, ts in reversed(rows)]

    def clear_messages(self, session: str | None = None) -> int:
        with db() as c:
            if session is None:
                return c.execute("DELETE FROM messages WHERE user=?", (self.user,)).rowcount
            return c.execute("DELETE FROM messages WHERE user=? AND session=?", (self.user, session)).rowcount
