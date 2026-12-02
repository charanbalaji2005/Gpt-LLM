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
}

CHATML = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", re.S)


def to_record(kind: str, ex: dict) -> dict | None:
    if kind in ("text", "math_text"):
        t = ex.get("text") or ""
        return {"text": t[:MAX_DOC_CHARS]} if len(t) > 200 else None
    if kind == "code_text":
        t = ex.get("content") or ""
        return {"text": t[:MAX_DOC_CHARS]} if 100 < len(t) else None
    if kind == "messages":
        msgs = [{"role": m["role"], "content": m["content"]} for m in ex.get("messages", []) if m.get("role") in ("user", "assistant")]
        return {"messages": msgs} if len(msgs) >= 2 else None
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
    cat, repo, cfg, split, mb, kind = PLAN[name]
    out = RAW / cat / f"hf__{name}"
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
