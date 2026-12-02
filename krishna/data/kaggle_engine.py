"""Kaggle dataset engine: discover -> review -> approve -> download -> verify.

Why a manifest? For a research paper you must be able to say exactly which
datasets (and which versions/licenses) went into training. The manifest is
that record. Nothing is downloaded unless it is marked "approved".

Credentials: put kaggle.json in ~/.kaggle/ (Windows: C:\\Users\\<you>\\.kaggle\\)
or set KAGGLE_USERNAME / KAGGLE_KEY. They are never written by this code.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from krishna.config import MANIFEST_DIR, RAW_DIR

MANIFEST_PATH = MANIFEST_DIR / "manifest.json"

# Search queries per category. Discovery returns REAL Kaggle ids for these;
# we never hard-code ids we have not seen returned by the API.
DISCOVERY_QUERIES: dict[str, list[str]] = {
    "pretrain": ["TinyStories", "WikiText-103", "WikiText-2", "OpenWebText",
                 "Project Gutenberg books text", "English Wikipedia text"],
    "friendly": ["DailyDialog", "PersonaChat", "EmpatheticDialogues",
                 "Human Conversation Training Data", "Cornell Movie Dialogs",
                 "OpenAssistant oasst1", "SODA dialogue", "Blended Skill Talk"],
    "information": ["SQuAD", "Natural Questions", "TriviaQA", "HotpotQA", "MS MARCO"],
    "math": ["GSM8K", "MATH dataset competition", "MathQA", "SVAMP", "ASDiv", "MAWPS"],
    "code": ["CodeSearchNet", "MBPP", "Python code instructions", "code alpaca"],
    "dsa": ["APPS programming", "CodeContests", "leetcode problems solutions",
            "data structures algorithms questions"],
    "reasoning": ["ARC AI2 reasoning", "CommonsenseQA", "StrategyQA", "OpenBookQA"],
    "emotion": ["GoEmotions", "MELD emotion"],
    "instruction": ["Alpaca", "Dolly 15k"],
    "multilingual": ["Telugu conversations", "Hindi conversations",
                     "Hindi English code mixed", "Telugu text corpus"],
}

# Benchmarks whose test splits must never be trained on (evaluation only).
EVAL_ONLY_HINTS = ["gsm8k", "mbpp", "humaneval", "svamp", "arc", "commonsenseqa"]


@dataclass
class DatasetEntry:
    ref: str
    title: str
    category: str
    query: str
    size_bytes: int = 0
    license: str = "unknown"
    owner: str = ""
    votes: int = 0
    url: str = ""
    status: str = "discovered"          # discovered | approved | downloaded | failed | rejected
    downloaded_at: str = ""
    sha256: str = ""
    files: int = 0
    error: str = ""


def _api():
    """Authenticate lazily so the rest of the CLI works without Kaggle creds."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Install the Kaggle library: pip install kaggle") from e
    api = KaggleApi()
    api.authenticate()
    return api


def _attr(obj, *names, default=None):
    """Kaggle changed attribute names between versions (totalBytes -> total_bytes)."""
    for n in names:
        v = getattr(obj, n, None)
        if v not in (None, ""):
            return v
    return default


# ---------------------------------------------------------------- manifest I/O
def load_manifest() -> dict[str, DatasetEntry]:
    if not MANIFEST_PATH.exists():
        return {}
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {k: DatasetEntry(**v) for k, v in raw.items()}


def save_manifest(m: dict[str, DatasetEntry]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: asdict(v) for k, v in m.items()}, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)  # atomic: a crash never leaves a half-written manifest


# ---------------------------------------------------------------- discovery
def discover(categories: list[str] | None = None, per_query: int = 3,
             log=print) -> list[DatasetEntry]:
    api = _api()
    manifest = load_manifest()
    found: list[DatasetEntry] = []
    cats = categories or list(DISCOVERY_QUERIES)
    for cat in cats:
        for q in DISCOVERY_QUERIES.get(cat, [cat]):
            try:
                results = api.dataset_list(search=q, sort_by="votes") or []
            except Exception as e:  # network/rate limit: keep going
                log(f"[yellow]search failed for {q!r}: {e}[/yellow]")
                continue
            for d in list(results)[:per_query]:
                ref = str(_attr(d, "ref"))
                entry = DatasetEntry(
                    ref=ref, title=str(_attr(d, "title", default=ref)), category=cat, query=q,
                    size_bytes=int(_attr(d, "total_bytes", "totalBytes", default=0) or 0),
                    license=str(_attr(d, "license_name", "licenseName", default="unknown")),
                    owner=str(_attr(d, "owner_name", "ownerName", "creator_name", default="")),
                    votes=int(_attr(d, "vote_count", "voteCount", default=0) or 0),
                    url=f"https://www.kaggle.com/datasets/{ref}",
                )
                if ref in manifest:            # keep existing status (approved etc.)
                    entry.status = manifest[ref].status
                    entry.sha256 = manifest[ref].sha256
                    entry.downloaded_at = manifest[ref].downloaded_at
                manifest[ref] = entry
                found.append(entry)
            time.sleep(0.3)  # be polite to the API
    save_manifest(manifest)
    return found


def approve(refs: list[str] | None = None, top_per_query: int = 0,
            max_mb: float = 2048) -> list[str]:
    """Approve explicit refs, or auto-approve the top result per query under max_mb."""
    m = load_manifest()
    approved = []
    if refs:
        for r in refs:
            if r in m:
                m[r].status = "approved"
                approved.append(r)
    if top_per_query:
        by_query: dict[str, list[DatasetEntry]] = {}
        for e in m.values():
            by_query.setdefault(e.query, []).append(e)
        for entries in by_query.values():
            ok = [e for e in sorted(entries, key=lambda e: -e.votes)
                  if 0 < e.size_bytes <= max_mb * 1e6 and e.status == "discovered"]
            for e in ok[:top_per_query]:
                e.status = "approved"
                approved.append(e.ref)
    save_manifest(m)
    return approved


def _sha256_dir(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        n += 1
    return h.hexdigest(), n


def download_approved(storage_budget_gb: float = 40.0, log=print) -> None:
    api = _api()
    m = load_manifest()
    todo = [e for e in m.values() if e.status == "approved"]
    used = sum(e.size_bytes for e in m.values() if e.status == "downloaded")
    free = shutil.disk_usage(RAW_DIR.parent if RAW_DIR.parent.exists() else ".").free
    for e in todo:
        if used + e.size_bytes > storage_budget_gb * 1e9:
            log(f"[yellow]skip {e.ref}: storage budget {storage_budget_gb} GB reached[/yellow]")
            continue
        if e.size_bytes * 2.5 > free:  # zip + unzipped copy
            log(f"[red]skip {e.ref}: not enough free disk[/red]")
            continue
        dest = RAW_DIR / e.category / e.ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        log(f"[cyan]downloading[/cyan] {e.ref} ({e.size_bytes/1e6:.1f} MB, {e.license})")
        try:
            api.dataset_download_files(e.ref, path=str(dest), unzip=True, quiet=False)
            e.sha256, e.files = _sha256_dir(dest)
            e.status, e.downloaded_at, e.error = "downloaded", time.strftime("%Y-%m-%d %H:%M:%S"), ""
            used += e.size_bytes
        except Exception as ex:
            e.status, e.error = "failed", str(ex)[:300]
            log(f"[red]failed {e.ref}: {ex}[/red]")
        save_manifest(m)  # save after every dataset so a crash loses nothing


def is_eval_only(ref: str) -> bool:
    r = ref.lower()
    return any(h in r for h in EVAL_ONLY_HINTS)
