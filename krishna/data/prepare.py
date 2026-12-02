"""raw/ -> processed/{train,val,test}/*.jsonl

Steps per record: adapt -> normalize -> PII scrub -> quality filter ->
language tag -> global dedup -> deterministic hash split. Then a final
13-gram contamination pass removes training records that overlap the test set.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from krishna.config import PROCESSED_DIR, RAW_DIR
from krishna.data.adapters import iter_dataset_files, iter_file_records
from krishna.data.cleaning import (ContaminationChecker, MinHashDeduper, detect_script, has_placeholder,
                                   normalize,
                                   quality_score, scrub_pii)
from krishna.data.kaggle_engine import is_eval_only

CATEGORY_TO_TASK = {"pretrain": "pretrain", "friendly": "friendly", "information": "information",
                    "instruction": "information", "math": "math", "code": "code", "dsa": "dsa",
                    "reasoning": "reasoning", "multilingual": "friendly", "emotion": "friendly"}


def _split_for(key: str, val_frac=0.01, test_frac=0.01) -> str:
    b = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if b < test_frac else "val" if b < test_frac + val_frac else "train"


def _clean_record(rec: dict) -> dict | None:
    if rec["type"] == "chat":
        msgs = []
        for m in rec["messages"]:
            c = scrub_pii(normalize(m["content"]))
            if not c:
                return None
            msgs.append({"role": m["role"], "content": c[:4000]})
        if not msgs or quality_score(" ".join(m["content"] for m in msgs)) < 0.5:
            return None
        if any(has_placeholder(m["content"]) for m in msgs):     # e.g. SVAMP 'number0' left unresolved
            return None
        rec["messages"] = msgs
        if rec.get("context"):
            rec["context"] = scrub_pii(normalize(rec["context"]))[:6000]
        return rec
    text = scrub_pii(normalize(rec["text"]))
    if len(text) < 20 and rec["type"] == "text":
        return None
    if quality_score(text) < 0.5:
        return None
    rec["text"] = text
    return rec


def _record_text(rec: dict) -> str:
    if rec["type"] == "chat":
        return "\n".join(m["content"] for m in rec["messages"]) + "\n" + rec.get("context", "")
    return rec["text"]


def prepare(max_records_per_file: int | None = None, log=print, only: list[str] | None = None,
            append: bool = False) -> dict:
    """only: dataset refs ("owner/name") to process; append: add to the existing processed files
    instead of rewriting them (use with `only` to add newly supported datasets without a full rerun)."""
    out_files: dict[tuple[str, str], object] = {}
    stats: dict = {"records": Counter(), "dropped": Counter(), "lang": Counter(), "chars": Counter(),
                   "per_source": defaultdict(int)}
    dedup = MinHashDeduper()

    def writer(split: str, name: str):
        key = (split, name)
        if key not in out_files:
            p = PROCESSED_DIR / split / f"{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            out_files[key] = open(p, "a" if append else "w", encoding="utf-8")
        return out_files[key]

    if not RAW_DIR.exists():
        raise FileNotFoundError("No raw data. Run `friendlm dataset download` or `friendlm dataset demo`.")
    for cat_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        category = cat_dir.name
        task = CATEGORY_TO_TASK.get(category, "friendly")
        for ds_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            source = ds_dir.name.replace("__", "/")
            if only and source not in only:
                continue
            for f in iter_dataset_files(ds_dir):
                eval_file = is_eval_only(source) and "test" in f.name.lower()
                log(f"  {category:12s} {source} :: {f.name}{'  [held-out test]' if eval_file else ''}")
                for rec in iter_file_records(f, category, limit=max_records_per_file):
                    rec = _clean_record(rec)
                    if rec is None:
                        stats["dropped"]["quality"] += 1
                        continue
                    text = _record_text(rec)
                    if dedup.is_duplicate(text):
                        stats["dropped"]["duplicate"] += 1
                        continue
                    rec["source"], rec["lang"] = source, detect_script(text)
                    split = "test" if eval_file else _split_for(text)
                    if rec["type"] == "label":
                        name = "aux_emotion"
                    elif rec["type"] == "text" or task == "pretrain":
                        if rec["type"] == "chat":   # chat inside a pretrain dataset -> plain text
                            rec = {"type": "text", "text": text, "source": source, "lang": rec["lang"]}
                        name = "pretrain"
                    else:
                        rec["task"] = task
                        name = f"chat_{task}"
                    writer(split, name).write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["records"][f"{split}/{name}"] += 1
                    stats["lang"][rec["lang"]] += 1
                    stats["chars"][name] += len(text)
                    stats["per_source"][source] += 1
    for fh in out_files.values():
        fh.close()

    removed = remove_contamination(log)
    stats["dropped"]["contaminated"] = removed
    stats["est_tokens"] = {k: int(v / 3.8) for k, v in stats["chars"].items()}  # rough, before tokenizer
    stats = {k: dict(v) if isinstance(v, (Counter, defaultdict)) else v for k, v in stats.items()}
    (PROCESSED_DIR / ("stats_append.json" if append else "stats.json")).write_text(json.dumps(stats, indent=2),
                                                                                 encoding="utf-8")
    return stats


def remove_contamination(log=print) -> int:
    test_dir = PROCESSED_DIR / "test"
    if not test_dir.exists():
        return 0
    texts = []
    for f in test_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            texts.extend(_record_text(json.loads(l)) for l in fh)
    checker = ContaminationChecker(texts)
    removed = 0
    for f in (PROCESSED_DIR / "train").glob("*.jsonl"):
        tmp = f.with_suffix(".tmp")
        with open(f, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
            for line in src:
                if checker.contaminated(_record_text(json.loads(line))):
                    removed += 1
                else:
                    dst.write(line)
        tmp.replace(f)
    log(f"  contamination filter removed {removed} training records")
    return removed


def iter_processed(split: str, prefix: str = ""):
    d = PROCESSED_DIR / split
    for f in sorted(d.glob(f"{prefix}*.jsonl")) if d.exists() else []:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def tokenizer_corpus(max_chars: int = 200_000_000):
    """Text stream for tokenizer training (all tasks, so code/math/Indic get merges)."""
    seen = 0
    for rec in iter_processed("train"):
        t = _record_text(rec)
        seen += len(t)
        yield t
        if seen > max_chars:
            return
