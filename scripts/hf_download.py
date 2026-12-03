"""Stream capped samples of Hugging Face datasets into datasets/raw/<category>/hf__<name>/.

Output is JSONL shards of <= SHARD records ({"text": ...} or {"messages": [...]}) so
`friendlm dataset prepare --max-per-file 50000` reads every record. Resumable: finished
datasets (with a .done marker) are skipped.

    python scripts/hf_download.py                 # all
    python scripts/hf_download.py fineweb_edu wiki
    python scripts/hf_download.py --scale 0.25    # quick, 1/4 of the budgets
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

RAW = Path(__file__).resolve().parents[1] / "datasets" / "raw"
_RND = __import__("random").Random(0)
SHARD = 40_000
MAX_DOC_CHARS = 20_000

# name: (category, repo, config, split, budget_MB_of_text, kind)
PLAN = {
    "fineweb_edu":  ("pretrain", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 300, "text"),
    "fineweb":      ("pretrain", "HuggingFaceFW/fineweb", "sample-10BT", "train", 150, "text"),
    "wikipedia":    ("pretrain", "wikimedia/wikipedia", "20231101.en", "train", 200, "text"),
    "tinystories":  ("pretrain", "roneneldan/TinyStories", None, "train", 100, "text"),
    "cosmopedia":   ("pretrain", "HuggingFaceTB/cosmopedia", "web_samples_v2", "train", 150, "text"),
    "openwebmath":  ("math", "open-web-math/open-web-math", None, "train", 100, "math_text"),
    "finemath":     ("math", "HuggingFaceTB/finemath", "finemath-4plus", "train", 100, "math_text"),
    # The Stack is read per language (data_dir); whole-repo streaming is alphabetical -> all assembly.
    "the_stack_python":     ("code", "bigcode/the-stack-smol", "data/python", "train", 40, "code_text"),
    "the_stack_cpp":        ("code", "bigcode/the-stack-smol", "data/c++", "train", 15, "code_text"),
    "the_stack_java":       ("code", "bigcode/the-stack-smol", "data/java", "train", 15, "code_text"),
    "the_stack_javascript": ("code", "bigcode/the-stack-smol", "data/javascript", "train", 15, "code_text"),
    "the_stack_c":          ("code", "bigcode/the-stack-smol", "data/c", "train", 10, "code_text"),
    "ultrachat":    ("friendly", "HuggingFaceH4/ultrachat_200k", None, "train_sft", 250, "messages"),
    "oasst":        ("friendly", "OpenAssistant/oasst_top1_2023-08-25", None, "train", 60, "chatml"),
    "gsm8k":        ("math", "openai/gsm8k", "main", "train", 10, "gsm8k"),
    "flan_slimorca": ("information", "Open-Orca/SlimOrca", None, "train", 150, "sharegpt"),
    # DailyDialog / PersonaChat: HF copies are legacy script datasets (unloadable); use the Kaggle copies.
    # ---- added 2026-12-04 (user request). Capped samples: C: had 14 GB free. Shuffled streams (buffer + shard
    # order) because these repos are concatenated by source and the first N rows would be one source only.
    # Licences: SmolTalk / SmolTalk2 Apache-2.0, smollm-corpus ODC-By, Tulu-3 SFT mixture ODC-By (it contains
    # subsets with their own terms), UltraFeedback MIT. All are partly SYNTHETIC (written by other LLMs): training
    # on them uses no external weights or APIs, but say so in the paper.
    "smoltalk_everyday":   ("friendly", "HuggingFaceTB/smoltalk", "everyday-conversations", "train", 50, "messages"),
    "smoltalk_magpie":     ("instruction", "HuggingFaceTB/smoltalk", "smol-magpie-ultra", "train", 250, "messages",
                            True),
    "smoltalk2_everyday":  ("friendly", "HuggingFaceTB/smoltalk2", "SFT",
                            "smoltalk_smollm3_everyday_conversations_no_think", 50, "messages"),
    "smoltalk2_if":        ("instruction", "HuggingFaceTB/smoltalk2", "SFT",
                            "tulu_3_sft_personas_instruction_following_no_think", 100, "messages", True),
    "smollm_cosmopedia2":  ("pretrain", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 300, "text", True),
    "smollm_fineweb_edu":  ("pretrain", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", 300, "text",
                            True),
    # python-edu is not downloadable this way: it stores Software-Heritage blob ids, not code.
    "tulu3_sft":           ("instruction", "allenai/tulu-3-sft-mixture", None, "train", 300, "messages", True),
    # preference pairs -> datasets/preference/ (NOT raw/: prepare would treat them as plain SFT chats).
    # Format read by `friendlm train preference --pairs`: {"prompt", "chosen", "rejected"}.
    "ultrafeedback":       ("@preference", "openbmb/UltraFeedback", None, "train", 100, "ultrafeedback", True),
}

CHATML = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", re.S)
THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _ultrafeedback(ex: dict, rnd) -> dict | None:
    """UltraFeedback binarisation (Zephyr recipe): chosen = highest overall_score, rejected = a random completion
    with a strictly lower score. Ties / missing scores -> skipped."""
    comps = [(c.get("overall_score"), (c.get("response") or "").strip()) for c in ex.get("completions") or []]
    comps = [(s, r) for s, r in comps if isinstance(s, (int, float)) and r]
    prompt = (ex.get("instruction") or "").strip()
    if len(comps) < 2 or not prompt:
        return None
    best = max(comps, key=lambda c: c[0])
    lower = [c for c in comps if c[0] < best[0] and c[1] != best[1]]
    if not lower:
        return None
    rej = rnd.choice(lower)
    return {"prompt": prompt, "chosen": best[1], "rejected": rej[1], "chosen_score": best[0],
            "rejected_score": rej[0], "source": ex.get("source")}


def to_record(kind: str, ex: dict) -> dict | None:
    if kind in ("text", "math_text"):
        t = ex.get("text") or ""
        return {"text": t[:MAX_DOC_CHARS]} if len(t) > 200 else None
    if kind == "code_text":
        t = ex.get("content") or ""
        return {"text": t[:MAX_DOC_CHARS]} if 100 < len(t) else None
    if kind == "messages":
        msgs = [{"role": m["role"], "content": THINK.sub("", m.get("content") or "").strip()}
                for m in ex.get("messages", []) if m.get("role") in ("user", "assistant")]
        if any(not m["content"] for m in msgs):            # e.g. a reply that was only a reasoning trace
            return None
        return {"messages": msgs} if len(msgs) >= 2 else None
    if kind == "ultrafeedback":
        return _ultrafeedback(ex, _RND)
    if kind == "gsm8k":
        steps, _, final = (ex.get("answer") or "").partition("####")
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()          # drop calculator annotations
        if not final.strip():
            return None
        return {"messages": [{"role": "user", "content": ex["question"].strip()},
                             {"role": "assistant", "content": f"{steps}\nThe answer is {final.strip()}."}]}
    if kind == "sharegpt":
        role = {"human": "user", "gpt": "assistant"}
        msgs = [{"role": role[m["from"]], "content": m["value"].strip()}
                for m in ex.get("conversations", []) if m.get("from") in role]
        return {"messages": msgs} if len(msgs) >= 2 else None
    if kind == "chatml":
        msgs = [{"role": r, "content": c.strip()} for r, c in CHATML.findall(ex.get("text", ""))]
        return {"messages": msgs} if len(msgs) >= 2 else None
    if kind == "dialog":
        turns = [t.strip() for t in ex.get("dialog", []) if t.strip()]
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]
        return {"messages": msgs} if len(msgs) >= 2 else None
    if kind == "persona":
        hist = [h.strip() for h in ex.get("history", []) if h.strip()]
        cands = ex.get("candidates") or []
        if not hist or not cands:
            return None
        turns = hist + [cands[-1]]          # last candidate is the gold reply
        if len(turns) % 2:                  # make the gold reply an assistant turn
            turns = turns[1:]
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]
        return {"messages": msgs} if len(msgs) >= 2 else None
    return None


def download(name: str, scale: float) -> None:
    cat, repo, cfg, split, mb, kind = PLAN[name][:6]
    shuffle = len(PLAN[name]) > 6 and PLAN[name][6]
    out = (RAW.parent / cat[1:] if cat.startswith("@") else RAW / cat) / f"hf__{name}"
    if (out / ".done").exists():
        print(f"[skip] {name} already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jsonl"):
        old.unlink()
    budget = int(mb * scale * 1_000_000)
    print(f"[start] {name}: {repo} ({cfg or '-'}) -> {out}  budget {budget/1e6:.0f} MB", flush=True)
    try:
        if cfg and cfg.startswith("data/"):
            ds = load_dataset(repo, data_dir=cfg, split=split, streaming=True)
        else:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
        if shuffle:
            ds = ds.shuffle(seed=0, buffer_size=10_000)
    except Exception as e:  # gated / renamed / offline
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return
    used = n = shard = 0
    fh = open(out / f"part_{shard:04d}.jsonl", "w", encoding="utf-8")
    try:
        for ex in ds:
            rec = to_record(kind, ex)
            if rec is None:
                continue
            line = json.dumps(rec, ensure_ascii=False)
            fh.write(line + "\n")
            used += len(line)
            n += 1
            if n % SHARD == 0:
                fh.close()
                shard += 1
                fh = open(out / f"part_{shard:04d}.jsonl", "w", encoding="utf-8")
                print(f"  {name}: {n:,} records, {used/1e6:.0f} MB", flush=True)
            if used >= budget:
                break
    except Exception as e:
        print(f"[FAIL] {name} mid-stream after {n:,}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        fh.close()
        return
    fh.close()
    (out / ".done").write_text(f"{n} records {used} bytes\n")
    print(f"[done] {name}: {n:,} records, {used/1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    scale = 1.0
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    for name in args or list(PLAN):
        download(name, scale)
