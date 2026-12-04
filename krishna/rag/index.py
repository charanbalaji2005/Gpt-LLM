"""Knowledge index: ingest -> chunk -> BM25 + dense vectors -> hybrid search.

Hybrid search = Reciprocal Rank Fusion of the two rankings:
    RRF(d) = sum_r 1 / (k + rank_r(d)),  k = 60
RRF only uses ranks, so BM25 scores and cosine similarities never need to be
put on the same scale. Then a light reranker (term coverage + fused score)
and near-duplicate removal, then a token budget for the prompt.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from krishna.config import CKPT_DIR, KNOWLEDGE_DIR
from krishna.rag.bm25 import BM25, terms

INDEX_DIR = CKPT_DIR / "rag_index"
DOC_EXT = {".txt", ".md", ".pdf", ".py", ".c", ".cpp", ".h", ".java", ".js", ".json", ".csv", ".rst"}


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    title: str
    position: int


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    coverage: float
    wcoverage: float = -1.0          # IDF-weighted query-term coverage (-1: not computed)
    salient: bool = True             # matched query terms are central to the chunk (lead or repeated)
    n_query_terms: int = 0


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    """Structure-aware: split on headings/blank lines first, then pack paragraphs
    into ~max_words windows with overlap so an answer isn't cut in half."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?=\n#{1,6} )", text) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        if p.lstrip().startswith("#") and cur:          # a heading always starts a new chunk
            chunks.append("\n".join(cur))
            cur = []
        words = p.split()
        if len(words) > max_words:                       # very long paragraph -> sliding window
            for i in range(0, len(words), max_words - overlap):
                chunks.append(" ".join(words[i:i + max_words]))
            continue
        if sum(len(c.split()) for c in cur) + len(words) > max_words and cur:
            chunks.append("\n".join(cur))
            cur = [" ".join(" ".join(cur).split()[-overlap:])]
        cur.append(p)
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if len(c.split()) >= 5]



class KnowledgeIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks]) if chunks else None
        self.emb = embeddings
        self._faiss = None
        if embeddings is not None and len(embeddings):
            try:
                import faiss
                self._faiss = faiss.IndexFlatIP(embeddings.shape[1])
                self._faiss.add(embeddings.astype("float32"))
            except ImportError:
                pass  # numpy fallback below

    # ------------------------------------------------------------ build / persist
    @classmethod
    def build(cls, folder: Path = KNOWLEDGE_DIR, extra_texts: list[tuple[str, str]] | None = None,
              tok=None, encoder=None, device="cpu", log=print) -> "KnowledgeIndex":
        chunks: list[Chunk] = []
        files = [p for p in sorted(Path(folder).rglob("*")) if p.is_file() and p.suffix.lower() in DOC_EXT]
        for f in files:
            try:
                text = read_document(f)
            except Exception as e:
                log(f"[yellow]skip {f}: {e}[/yellow]")
                continue
            for j, c in enumerate(chunk_text(text)):
                chunks.append(Chunk(len(chunks), c, str(f), f.stem, j))
        seen = set()
        for title, text in extra_texts or []:
            if text in seen:
                continue
            seen.add(text)
            for j, c in enumerate(chunk_text(text)):
                chunks.append(Chunk(len(chunks), c, f"dataset:{title}", title, j))
        log(f"indexed {len(files)} files + {len(seen)} dataset passages -> {len(chunks)} chunks")
        emb = None
        if encoder is not None and tok is not None and chunks:
            from krishna.rag.encoder import batch_encode
            emb = batch_encode(encoder, tok, [c.text for c in chunks], device).numpy()
        idx = cls(chunks, emb)
        idx.save()
        return idx

    def save(self, d: Path = INDEX_DIR):
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        if self.emb is not None:
            np.save(d / "embeddings.npy", self.emb)
        elif (d / "embeddings.npy").exists():
            (d / "embeddings.npy").unlink()

    @classmethod
    def load(cls, d: Path = INDEX_DIR) -> "KnowledgeIndex | None":
        if not (d / "chunks.jsonl").exists():
            return None
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(l)) for l in f]
        emb = np.load(d / "embeddings.npy") if (d / "embeddings.npy").exists() else None
        return cls(chunks, emb)

    # ------------------------------------------------------------ search
    def _dense(self, q_emb: np.ndarray, k: int) -> list[int]:
        if self._faiss is not None:
            _, I = self._faiss.search(q_emb[None].astype("float32"), k)
            return [int(i) for i in I[0] if i >= 0]
        sims = self.emb @ q_emb
        return list(np.argsort(-sims)[:k])

    def search(self, query: str, k: int = 5, q_emb: np.ndarray | None = None, rrf_k: int = 60,
               mode: str = "hybrid") -> list[Hit]:
        if not self.chunks:
            return []
        bm = [i for i, _ in self.bm25.search(query, 50)] if mode in ("hybrid", "bm25") else []
        dn = self._dense(q_emb, 50) if (q_emb is not None and self.emb is not None and mode in ("hybrid", "dense")) else []
        fused: dict[int, float] = {}
        for ranking in (bm, dn):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
        q_terms = set(terms(query))
        idf = getattr(self.bm25, "idf", {}) or {}
        max_idf = max(idf.values(), default=1.0)
        w = {t: idf.get(t, max_idf) for t in q_terms}       # a term absent from the corpus weighs the most
        hits = []
        for i, s in fused.items():
            c = self.chunks[i]
            ct = terms(c.text)
            cset = set(ct)
            matched = q_terms & cset
            cov = len(matched) / max(1, len(q_terms))
            wcov = sum(w[t] for t in matched) / max(1e-9, sum(w.values()))
            lead = set(ct[:5])                             # a definition / lead names its subject first
            salient = bool(matched) and all(t in lead or ct.count(t) >= 2 for t in matched)
            rerank = s * (0.5 + wcov)                      # light reranker: reward IDF-weighted coverage
            hits.append(Hit(c, rerank, bm.index(i) if i in bm else None, dn.index(i) if i in dn else None, cov,
                            wcov, salient, len(q_terms)))
        hits.sort(key=lambda h: -h.score)
        out: list[Hit] = []
        for h in hits:                                     # near-duplicate passage removal
            tw = set(terms(h.chunk.text))
            if any(len(tw & set(terms(o.chunk.text))) / max(1, len(tw | set(terms(o.chunk.text)))) > 0.8 for o in out):
                continue
            out.append(h)
            if len(out) >= k:
                break
        return out


def confidence(hits: list[Hit]) -> float:
    """0..1 retrieval confidence used by the AHMRR controller.

    Audit 2026-12-04: the old score was plain term coverage * agreement + 0.1 for having hits. "What is RAG?" has
    ONE content term, so any passage containing "rag" anywhere had coverage 1.0 -> 0.70, and unrelated HotpotQA
    passages were injected as evidence. Now:
      * IDF-weighted coverage (rare query terms matter, a term the corpus never contains counts against it)
      * salience: matched terms must be central to the passage (among its first 5 content terms or
        repeated); a passing mention is scaled by 0.35
      * single-term queries are ambiguous by construction: capped at 0.5 unless BM25 and dense agree
      * no bonus for merely returning hits."""
    if not hits:
        return 0.0
    top = hits[0]
    cov = top.wcoverage if top.wcoverage >= 0 else top.coverage
    if cov <= 0:
        return 0.0
    both = top.bm25_rank is not None and top.dense_rank is not None
    c = cov * (1.0 if both else 0.6)
    if not top.salient:
        c *= 0.35
    if top.n_query_terms == 1 and not both:
        c = min(c, 0.5)
    return round(min(1.0, c), 3)


def budget_context(hits: list[Hit], tok, max_tokens: int = 220) -> tuple[str, list[Hit]]:
    """Greedy pack the best chunks into the prompt's token budget, numbered for citation."""
    parts, used, kept = [], 0, []
    for h in hits:
        ids = tok.encode(h.chunk.text) if tok else h.chunk.text.split()
        room = max_tokens - used
        if room <= 20:
            break
        text = tok.decode(ids[:room]) if tok and len(ids) > room else h.chunk.text
        parts.append(f"[{len(kept) + 1}] {text}")
        used += min(len(ids), room)
        kept.append(h)
    return "\n".join(parts), kept
