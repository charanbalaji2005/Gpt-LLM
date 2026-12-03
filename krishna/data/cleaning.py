"""Text cleaning, privacy filtering, deduplication and contamination checks.

Design rule: keep informal language (slang, emojis, code-mixed Hindi/Telugu),
because FriendLM should talk like a friend. Only remove things that are
broken, private, or duplicated.
"""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata

_TAG = re.compile(r"<[^>]{1,200}>")
_WS = re.compile(r"[ \t\u00a0]+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{8,13}\d)(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")


_PERSON_TAG = re.compile(r"#Person(\d)#:?")


def fix_placeholders(text: str) -> str:
    """Undo dataset-specific encodings that otherwise leak into model replies verbatim.
    Applied in normalize() AND again when pretrain.bin is built (defence against stale processed files)."""
    if "_comma_" in text:
        text = text.replace("_comma_", ",")           # EmpatheticDialogues encodes commas as _comma_
    if "__eou__" in text:
        text = text.replace("__eou__", " ")           # DailyDialog end-of-utterance marker
    if "#Person" in text:
        text = _PERSON_TAG.sub(lambda m: f"Person {m.group(1)}:", text)   # DialogSum speaker tags
    return text


# Dataset encodings that survive normalisation and make a record unusable for training.
UNRESOLVED_PLACEHOLDER = re.compile(r"\bnumber\d+\b|_comma_|\*comma\*|__eou__|#Person\d#|\bN_\d+\b")


def has_placeholder(text: str) -> bool:
    return bool(UNRESOLVED_PLACEHOLDER.search(text))


# DailyDialog / Cornell / PersonaChat ship PRE-TOKENISED text: "hello , how are you ? i ' m fine ."
# The model copied that spacing ("That ’ s great !"). Only prose with several such artefacts is touched,
# never code (code legitimately contains " , " and " . ").
_TOK_ARTEFACT = re.compile(r" [,.!?;:] | ['’] (?:s|m|re|ve|ll|d|t)\b| n['’]t\b")
_CODE_HINT = re.compile(r"(\bdef |\bclass |\breturn\b|[{};]\s*$|^\s{4,}\S|\bimport\b|==|=>)", re.M)


def fix_tokenized_spacing(text: str) -> str:
    if len(_TOK_ARTEFACT.findall(text + " ")) < 2 or _CODE_HINT.search(text):
        return text
    text = re.sub(r" n(['’])t\b", r"n\1t", text)                 # do n't -> don't
    text = re.sub(r" (['’]) ?(s|m|re|ve|ll|d|t)\b", r"\1\2", text)   # that ’ s -> that’s
    text = re.sub(r" ([,.!?;:])(?=\s|$)", r"\1", text)              # hello , -> hello,
    return re.sub(r"\s{2,}", " ", text).strip()


def normalize(text: str, keep_newlines: bool = True) -> str:
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFC", text)       # NFC keeps Indic scripts intact
    text = fix_placeholders(text)
    text = _TAG.sub(" ", text) if "<" in text and ">" in text and "</" in text else text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    if not keep_newlines:
        text = text.replace("\n", " ")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def scrub_pii(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _CARD.sub("[NUMBER]", text)
    text = _AADHAAR.sub("[ID]", text)
    return _PHONE.sub("[PHONE]", text)


def detect_script(text: str) -> str:
    """Cheap language guess from Unicode script: en / hi / te / mixed / other."""
    counts = {"latin": 0, "deva": 0, "telu": 0}
    for ch in text[:2000]:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            counts["deva"] += 1
        elif 0x0C00 <= o <= 0x0C7F:
            counts["telu"] += 1
        elif ch.isascii() and ch.isalpha():
            counts["latin"] += 1
    total = sum(counts.values()) or 1
    top = max(counts, key=counts.get)
    if counts[top] / total < 0.7:
        return "mixed"
    return {"latin": "en", "deva": "hi", "telu": "te"}[top] if counts[top] else "other"


def quality_score(text: str) -> float:
    """0..1 heuristic. Penalises spam, gibberish and repetition, not informality."""
    if not text or len(text) < 2:
        return 0.0
    words = text.split()
    if not words:
        return 0.0
    uniq = len(set(words)) / len(words)
    alpha = sum(c.isalpha() for c in text) / len(text)
    longest_run = max((len(m.group()) for m in re.finditer(r"(.)\1*", text)), default=1)
    score = 1.0
    if len(words) > 20 and uniq < 0.3:
        score -= 0.5                     # "lol lol lol lol ..."
    if alpha < 0.25 and not re.search(r"[=+\-*/(){};]", text):
        score -= 0.4                     # mostly symbols, and not code/math
    if longest_run > 30:
        score -= 0.3
    if re.search(r"(?i)(buy now|click here|free money|subscribe to my)", text):
        score -= 0.5
    return max(0.0, score)


def content_hash(text: str) -> str:
    key = re.sub(r"\W+", "", text.lower())
    return hashlib.blake2b(key.encode(), digest_size=12).hexdigest()


# ---------------------------------------------------------------- near-duplicates
class MinHashDeduper:
    """MinHash + LSH banding with VERIFICATION. Detects near-duplicates (e.g. same chat with typos) in roughly O(n).

    Audit 2026-12-03: the previous version (character 5-gram shingles, 16 bands x 4 rows, and ANY single band
    collision counted as a duplicate) flagged 71% of PersonaChat as duplicates although the flagged dialogues
    were different conversations; small talk shares most character 5-grams. Now:
      * word 3-gram shingles (near-duplicates share word sequences, unrelated chats rarely do)
      * 16 bands x 4 rows: a band collision only nominates a CANDIDATE (LSH threshold ~0.5)
      * a candidate is a duplicate only if the estimated Jaccard (fraction of equal MinHash values) >= 0.6
    Measured: two different PersonaChat dialogues 0.00 (old method: 'duplicate'), a lightly edited dialogue 0.92,
    a one-word change in a short repeated sentence 0.64.
    Signatures of kept documents are stored compactly (uint32) so candidates can be verified."""

    def __init__(self, num_perm: int = 64, bands: int = 16, shingle: int = 3, threshold: float = 0.6):
        self.num_perm, self.bands, self.rows, self.k = num_perm, bands, num_perm // bands, shingle
        self.threshold = threshold
        self.seen_exact: set[str] = set()
        self.buckets: dict[tuple[int, int], list[int]] = {}
        self.sigs: list = []
        self.dup_count = 0

    _PRIME = (1 << 61) - 1

    def _signature(self, text: str):
        import numpy as np
        if not hasattr(self, "_a"):
            rng = np.random.default_rng(42)
            self._a = rng.integers(1, 1 << 31, self.num_perm, dtype=np.uint64)
            self._b = rng.integers(0, 1 << 31, self.num_perm, dtype=np.uint64)
        w = re.findall(r"\w+", text.lower())
        sh = {" ".join(w[i:i + self.k]) for i in range(max(1, len(w) - self.k + 1))}
        x = np.fromiter((int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little")
                         for s in sh), dtype=np.uint64)
        perm = (x[:, None] * self._a[None, :] + self._b[None, :]) % np.uint64(self._PRIME)
        return (perm.min(axis=0) & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    def similarity(self, a: str, b: str) -> float:
        return float((self._signature(a[:3000]) == self._signature(b[:3000])).mean())

    def is_duplicate(self, text: str) -> bool:
        h = content_hash(text)
        if h in self.seen_exact:
            self.dup_count += 1
            return True
        self.seen_exact.add(h)
        if len(text) < 200:          # short chats: exact dedup only (MinHash is costly & noisy here)
            return False
        sig = self._signature(text[:3000])
        keys = [(b, hash(sig[b * self.rows:(b + 1) * self.rows].tobytes())) for b in range(self.bands)]
        checked = set()
        for k in keys:
            for j in self.buckets.get(k, ()):
                if j in checked:
                    continue
                checked.add(j)
                if float((self.sigs[j] == sig).mean()) >= self.threshold:
                    self.dup_count += 1
                    return True
        idx = len(self.sigs)
        self.sigs.append(sig)
        for k in keys:
            self.buckets.setdefault(k, []).append(idx)
        return False


# ---------------------------------------------------------------- contamination
def ngrams(text: str, n: int = 13) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


class ContaminationChecker:
    """Flags training text that shares a 13-gram with evaluation text
    (the standard check used by GPT-3 / LLaMA papers)."""

    def __init__(self, eval_texts, n: int = 13):
        self.n = n
        self.index: set[int] = set()
        for t in eval_texts:
            self.index |= ngrams(t, n)

    def contaminated(self, text: str) -> bool:
        return bool(self.index) and not ngrams(text, self.n).isdisjoint(self.index)
