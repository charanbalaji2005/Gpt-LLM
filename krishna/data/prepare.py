"""raw/ -> processed/{train,val,test}/*.jsonl

Steps per record: adapt -> normalize -> PII scrub -> quality filter ->
language tag -> global dedup -> deterministic hash split. Then a final
13-gram contamination pass removes training records that overlap the test set.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

from krishna.config import PROCESSED_DIR, RAW_DIR
from krishna.data.adapters import iter_dataset_files, iter_file_records
from krishna.data.cleaning import (ContaminationChecker, MinHashDeduper, detect_script, fix_tokenized_spacing,
                                   has_placeholder,
                                   normalize,
                                   quality_score, scrub_pii)
from krishna.data.kaggle_engine import is_eval_only
from krishna.data.response_filter import record_problem

CATEGORY_TO_TASK = {"pretrain": "pretrain", "friendly": "friendly", "information": "information",
                    "instruction": "information", "math": "math", "code": "code", "dsa": "dsa",
                    "reasoning": "reasoning", "multilingual": "friendly", "emotion": "friendly",
                    # 2026-12-04: these fell through to "friendly" before; NLI/WiC/STS and WordNet/ConceptNet
                    # questions are semantic reasoning, not small talk.
                    "semantic": "reasoning", "concepts": "reasoning"}

# Generic conversion of these raw copies was broken (audit 2026-12-04); scripts/build_cognitive_data.py converts
# them into datasets/raw/<category>/cog__<name>/ instead, so the originals are excluded here (never deleted).
_REPLACED_BY_COG = {
    "stanfordu/stanford-natural-language-inference-corpus": "cog/snli (README was ingested as a chat record)",
    "ceshine/multinli-nyu": "cog/multinli (TSV read as plain text: parse trees were trained on)",
    "ayan78/stsbenchmark": "cog/stsb (headerless TSV -> 0 pairs; LICENSE ingested as text)",
    "duketemon/wordnet-synonyms": "cog/wordnet_synonyms (0 records)",
    "duketemon/antonyms-wordnet": "cog/wordnet_antonyms (0 records)",
    "duketemon/hypernyms-wordnet": "cog/wordnet_hypernyms (0 records)",
    "mathurinache/proofwriter": "cog/proofwriter (0 records)",
    "va6573/meld-text-data": "cog/meld (adjacent utterances of different speakers paired as user/assistant)",
    "thedevastator/social-i-qa-a-dataset-for-social-inquiry-questio": "cog/social_iqa (0 records)",
    # Raw parquet copies downloaded in parallel by scripts/download_extra_datasets.py: same corpora as the
    # cog__ conversions, so reading both would double-count them (and the generic adapter does not know
    # MultiWOZ's nested turns or CLUTRR's [name] markup).
    "hf/blended_skill_talk": "cog/blended_skill_talk (same corpus)",
    "hf/multiwoz_v22": "cog/multiwoz (same corpus)",
    "hf/hendrycks_math": "cog/math_competition (same corpus)",
    "hf/clutrr": "cog/clutrr (same corpus)",
    "hf/prontoqa": "cog/prontoqa (same corpus)",
    "hf/codesearchnet_python": "cog/codesearchnet_python (same corpus)",
    "hf/conceptnet_en": "cog/conceptnet (same corpus)",
    "lmsysorg/chatbot-arena-conversations": "cog/chatbot_arena (0 records: JSONL named .json)",
    "thedevastator/dataset-for-solving-math-word-problems": "cog/mathqa (0 records: MathQA columns not recognised)",
    "jaydeepagravat94583/leetcode": "cog/leetcode_topics (0 records: no solution column)",
}


# Per-source decisions from the 2026-12-02 data audit (200+ sampled records per file). Raw data is never
# deleted; a source is excluded or re-labelled here so the decision is visible, reversible and versioned.
SOURCE_POLICY: dict[str, dict] = {
    "marawanxmamdouh/dialogsum": {"exclude": "dialogue -> third-person summary; not a conversation"},
    "mikedoes/open-pii-masking-500k-ai4privacy": {"exclude": "PII-masking task, not conversation"},
    # EmpatheticDialogues was 37% of friendly turns and the knb-tiny model collapsed onto its stock replies
    # ("I'm sorry to hear that"). Speaker roles were checked (storyteller = user, listener = assistant, grouped by
    # speaker_idx), so the source is CAPPED rather than excluded: emotional conversations stay represented.
    "marvelsamuel/empathetic-dialogues": {"max_records": 5000, "why": "dominance cap (was 37% of friendly)"},
    "atharvjairath/empathetic-dialogues-facebook-ai": {"max_records": 3000, "why": "same corpus, single-turn copy"},
    "Cornell-University/movie-dialog-corpus": {"max_records": 12000, "why": "movie scripts: casual but noisy"},
    # Extractive QA (answers are <=4-word spans copied from a passage) taught "What is X?" -> fragment answers
    # ("RVS III", "Bronze Age") when no passage is present (knb-tiny audit 2026-12-04). Kept, but capped, so the
    # explanatory definition data (def/wikipedia_lead) defines how open questions are answered.
    "stanfordu/stanford-question-answering-dataset": {"max_records": 3000, "why": "extractive spans: cap"},
    "jeromeblanchet/hotpotqa-question-answering-dataset": {"max_records": 2000, "why": "extractive spans: cap"},
    "vissarionmoutafis/triviaqatosquad": {"max_records": 1500, "why": "extractive spans: cap"},
    # SmolTalk / Tulu-3 instruction SFT (downloaded 2026-12-04 by scripts/hf_download.py; raw/instruction ->
    # information task). Capped so they complement, not replace, the rest of the information mix (147k records);
    # keep_lang drops non-Latin-script rows (Tulu-3 is multilingual; Latin-script non-English is NOT detected).
    "hf/smoltalk_magpie": {"max_records": 25000, "keep_lang": ["en"], "why": "large: cap"},
    "hf/tulu3_sft": {"max_records": 25000, "keep_lang": ["en"], "why": "large, multilingual: cap + English"},
    "hf/smoltalk2_if": {"max_records": 10000, "keep_lang": ["en"], "why": "instruction following: cap"},
    # smol-smoltalk (880 MB, ~460k rows) is a re-mix of the same SmolTalk subsets as smoltalk_magpie/everyday:
    # uncapped it alone would be ~3x the whole information task.
    "hf/smol_smoltalk": {"max_records": 25000, "keep_lang": ["en"], "why": "large, overlaps smoltalk: cap"},
    "seerror/seerie-scam-safety-conversations-india": {
        "exclude": "helpline scripts were 13% of friendly SFT and pulled replies toward 'scam' topics"},
    "thedevastator/alpaca-instructions-word-level-classification": {
        "task": "information", "why": "general Alpaca instructions, mis-filed under code"},
    "elindbergs/python-train": {"user_prefix": "Write a Python function for this description:\n",
                                "why": "user turn is a bare docstring; without an instruction the router and "
                                       "model learned that any short phrase is a code request"},
    "elindbergs/python-test": {"user_prefix": "Write a Python function for this description:\n"},
    **{src: {"exclude": f"replaced by {why}"} for src, why in _REPLACED_BY_COG.items()},
}


def _apply_policy(rec: dict, source: str, task: str) -> tuple[dict | None, str]:
    pol = SOURCE_POLICY.get(source, {})
    if "exclude" in pol:
        return None, task
    if rec.get("type") == "chat" and pol.get("user_prefix") and rec["messages"] \
            and rec["messages"][0]["role"] == "user":
        rec["messages"][0]["content"] = pol["user_prefix"] + rec["messages"][0]["content"]
    return rec, pol.get("task", task)


_ONLY_PUNCT = re.compile(r"^[\W_]*$")


def _split_for(key: str, val_frac=0.01, test_frac=0.01) -> str:
    b = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if b < test_frac else "val" if b < test_frac + val_frac else "train"


def _clean_record(rec: dict) -> dict | None:
    if rec["type"] == "chat":
        msgs = []
        for m in rec["messages"]:
            c = fix_tokenized_spacing(scrub_pii(normalize(m["content"])))
            if not c:
                return None
            msgs.append({"role": m["role"], "content": c[:4000]})
        if not msgs or quality_score(" ".join(m["content"] for m in msgs)) < 0.5:
            return None
        if any(has_placeholder(m["content"]) for m in msgs):     # e.g. SVAMP 'number0' left unresolved
            return None
        if any(m["role"] == "assistant" and _ONLY_PUNCT.match(m["content"]) for m in msgs):
            return None                                           # '.', '...', '?' are not replies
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
    import shutil
    out_files: dict[tuple[str, str], object] = {}
    stats: dict = {"records": Counter(), "dropped": Counter(), "lang": Counter(), "chars": Counter(),
                   "per_source": defaultdict(int)}
    dedup = MinHashDeduper()
    # A full run writes to a staging directory and swaps it in only when complete: training and
    # diagnostics never see half-written files (audit 2026-12-02: a reader hit a truncated JSON line).
    out_dir = PROCESSED_DIR if append else PROCESSED_DIR.with_name(PROCESSED_DIR.name + ".staging")
    if not append and out_dir.exists():
        shutil.rmtree(out_dir)

    def writer(split: str, name: str):
        key = (split, name)
        if key not in out_files:
            p = out_dir / split / f"{name}.jsonl"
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
            if "exclude" in SOURCE_POLICY.get(source, {}):
                log(f"  {category:12s} {source}  (excluded: {SOURCE_POLICY[source]['exclude']})")   # [..] is rich markup
                continue
            for f in iter_dataset_files(ds_dir):
                eval_file = is_eval_only(source) and "test" in f.name.lower()
                log(f"  {category:12s} {source} :: {f.name}{'  [held-out test]' if eval_file else ''}")
                for rec in iter_file_records(f, category, limit=max_records_per_file):
                    rec, rec_task = _apply_policy(rec, source, task)
                    if rec is None:
                        stats["dropped"]["excluded_source"] += 1
                        continue
                    cap = SOURCE_POLICY.get(source, {}).get("max_records")
                    if cap is not None and stats["per_source"][source] >= cap:
                        stats["dropped"]["source_cap"] += 1   # cap reached: stop reading this file (smol-smoltalk
                        break                                 # is 460k rows; reading past a 25k cap cost hours)
                    rec = _clean_record(rec)
                    if rec is None:
                        stats["dropped"]["quality"] += 1
                        continue
                    text = _record_text(rec)
                    if dedup.is_duplicate(text):
                        stats["dropped"]["duplicate"] += 1
                        continue
                    rec["source"], rec["lang"] = source, detect_script(text)
                    keep = SOURCE_POLICY.get(source, {}).get("keep_lang")
                    if keep and rec["lang"] not in keep:
                        stats["dropped"]["language"] += 1
                        continue
                    split = "test" if eval_file else _split_for(text)
                    if rec["type"] == "label":
                        name = "aux_emotion"
                    elif rec["type"] == "text" or rec_task == "pretrain":
                        if rec["type"] == "chat":   # chat inside a pretrain dataset -> plain text
                            rec = {"type": "text", "text": text, "source": source, "lang": rec["lang"]}
                        name = "pretrain"
                    else:
                        rec["task"] = rec_task
                        name = f"chat_{rec_task}"
                        # Aggressive / threatening / insulting / malformed ASSISTANT replies are not positive
                        # friendly examples; they are kept as negatives for CCRL and preference training.
                        problem = record_problem(rec["messages"]) if rec_task == "friendly" else None
                        if problem:
                            rec["filter_reason"] = problem
                            name = f"neg_{rec_task}"
                            stats["dropped"][f"reply_filter_{problem}"] += 1
                    writer(split, name).write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["records"][f"{split}/{name}"] += 1
                    stats["lang"][rec["lang"]] += 1
                    stats["chars"][name] += len(text)
                    stats["per_source"][source] += 1
    for fh in out_files.values():
        fh.close()

    removed = remove_contamination(log, out_dir)
    stats["dropped"]["contaminated"] = removed
    stats["est_tokens"] = {k: int(v / 3.8) for k, v in stats["chars"].items()}  # rough, before tokenizer
    stats["source_policy"] = SOURCE_POLICY
    stats["max_records_per_file"] = max_records_per_file
    stats = {k: dict(v) if isinstance(v, (Counter, defaultdict)) else v for k, v in stats.items()}
    (out_dir / ("stats_append.json" if append else "stats.json")).write_text(json.dumps(stats, indent=2),
                                                                           encoding="utf-8")
    if not append:                     # swap in the finished data; keep exactly one previous version
        prev = PROCESSED_DIR.with_name(PROCESSED_DIR.name + ".prev")
        if prev.exists():
            shutil.rmtree(prev)
        if PROCESSED_DIR.exists():
            PROCESSED_DIR.rename(prev)
        out_dir.rename(PROCESSED_DIR)
        log(f"  processed data swapped in; previous version kept at {prev}")
    return stats


def remove_contamination(log=print, base: Path | None = None) -> int:
    base = base or PROCESSED_DIR
    test_dir = base / "test"
    if not test_dir.exists():
        return 0
    texts = []
    for f in test_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            texts.extend(_record_text(json.loads(l)) for l in fh)
    checker = ContaminationChecker(texts)
    removed = 0
    for f in (base / "train").glob("*.jsonl"):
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


def apply_source_caps(split: str = "train", log=print) -> dict:
    """Apply SOURCE_POLICY max_records to ALREADY processed files (deterministic: keeps the first N per source in
    file order) so a policy change does not need a full re-prepare. Only files where a cap actually removes
    records are rewritten. Do NOT run while a training process has the processed files open."""
    removed: Counter = Counter()
    for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
        counts: Counter = Counter()
        with open(f, encoding="utf-8") as src:
            for line in src:
                counts[json.loads(line).get("source", "")] += 1
        over = {s_: n - SOURCE_POLICY[s_]["max_records"] for s_, n in counts.items()
                if SOURCE_POLICY.get(s_, {}).get("max_records") is not None and n > SOURCE_POLICY[s_]["max_records"]}
        if not over:
            continue
        kept: Counter = Counter()
        tmp = f.with_name(f.name + ".capping")
        with open(f, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
            for line in src:
                s_ = json.loads(line).get("source", "")
                if s_ in over and kept[s_] >= SOURCE_POLICY[s_]["max_records"]:
                    continue
                kept[s_] += 1
                dst.write(line)
        try:
            tmp.replace(f)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{f} is in use (training running?); caps NOT applied") from None
        removed.update(over)
    log(f"source caps applied to {split}: removed {dict(removed)}")
    return dict(removed)
