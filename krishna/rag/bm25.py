"""BM25 lexical retrieval over an inverted index (no external libraries).

score(q, d) = sum_t idf(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# \w alone splits Hindi/Telugu words at vowel signs, so include those blocks explicitly
WORD = re.compile(r"[\w\u0900-\u097F\u0C00-\u0C7F]+", re.UNICODE)
STOP = set("a an the is are was were be been of to in on for and or but with as at by it this that "
           "what which who how why when where do does did can could i you me my your we our".split())


def terms(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1 or w.isdigit()]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        for i, d in enumerate(docs):
            tf = Counter(terms(d))
            self.doc_len.append(sum(tf.values()))
            for t, c in tf.items():
                self.postings[t].append((i, c))
        self.N = len(docs)
        self.avgdl = sum(self.doc_len) / max(1, self.N)
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(terms(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1))
                scores[i] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
