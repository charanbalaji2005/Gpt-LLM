"""Stage 0 diagnostics: measure WHY a checkpoint talks badly instead of guessing.

Every check here runs on the REAL tokenizer, the REAL processed data and the REAL
checkpoints on disk (unit tests in tests/ cover the same invariants on random models).

  data      : records, loss-token coverage after truncation, reply lengths, placeholders
  pipeline  : label shift, assistant-only mask, causal mask, KV-cache equivalence (on the checkpoint)
  checkpoint: per-task held-out assistant loss, first-token stop probability (premature EOS),
              empty-reply rate, distinct-2, sample replies to fixed probes and to held-out prompts

`friendlm diagnose` prints the report and writes experiments/diagnostics/<time>.json.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch

from krishna.config import CKPT_DIR, PROCESSED_DIR, ROOT
from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX

# Placeholders left behind by dataset encodings (EmpatheticDialogues `_comma_`, SVAMP/MathQA `number0`, ...)
PLACEHOLDER_RE = re.compile(r"(_comma_|\*comma\*|_period_|\*period\*|\bnumber\d+\b|\bN_\d+\b|<unk>|\[UNK\])",
                            re.I)
PROBES = ["hi", "hello, how are you?", "soap", "youtube", "yes", "what is the capital of France?",
          "can you help me with my homework?", "i feel sad today", "tell me a short story",
          "what is a list in python?"]


# ---------------------------------------------------------------- data
def data_report(tok, split: str = "train", seq_len: int = 384, per_file: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    out = {}
    for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            lines = fh.readlines()
        if not lines:
            continue
        samp = rng.sample(lines, min(per_file, len(lines)))
        zero = short = ph = 0
        loss_toks, src = [], Counter()
        for line in samp:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            src[r.get("source", "?")] += 1
            ids, mask = tok.encode_chat(r["messages"], task=r.get("task"), context=r.get("context"),
                                        system=SYSTEM_PROMPT)
            k = sum(mask[1:seq_len + 1])
            loss_toks.append(k)
            zero += k == 0
            reply = r["messages"][-1]["content"] if r["messages"] else ""
            short += len(reply.split()) <= 2
            ph += any(PLACEHOLDER_RE.search(m["content"]) for m in r["messages"])
        loss_toks.sort()
        n = max(1, len(loss_toks))
        out[f.stem] = {"records": len(lines), "sampled": n, "zero_loss_frac": round(zero / n, 4),
                       "median_loss_tokens": loss_toks[n // 2] if loss_toks else 0,
                       "short_reply_frac": round(short / n, 4), "placeholder_frac": round(ph / n, 4),
                       "est_loss_tokens": int(sum(loss_toks) / n * len(lines)),
                       "top_sources": src.most_common(4)}
    meta = PROCESSED_DIR / split / "pretrain.meta.json"
    src_jsonl = PROCESSED_DIR / split / "pretrain.jsonl"
    if meta.exists():
        m = json.loads(meta.read_text())
        bin_p = PROCESSED_DIR / split / "pretrain.bin"
        out["_pretrain_bin"] = {"tokens": m["tokens"],
                                "stale": src_jsonl.exists() and bin_p.exists()
                                and src_jsonl.stat().st_mtime > bin_p.stat().st_mtime}
    return out


# ---------------------------------------------------------------- pipeline invariants on a real checkpoint
@torch.no_grad()
def pipeline_checks(model, tok, device) -> dict:
    res = {}
    msgs = [{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "Hello! How can I help?"}]
    ids, mask = tok.encode_chat(msgs, task="friendly", system=SYSTEM_PROMPT)
    S = tok.special
    a = ids.index(S["<ASSISTANT>"])
    trained = [i for i, m in enumerate(mask) if m]
    # mask covers exactly: reply tokens + END_TURN, nothing before <ASSISTANT><TASK>
    res["mask_only_assistant"] = bool(trained) and trained[0] == a + 2 and ids[trained[-1]] == tok.end_turn_id
    res["reply_roundtrip"] = tok.decode([ids[i] for i in trained]).strip() == "Hello! How can I help?"
    # label shift as used by ChatDataset: targets[t] = ids[t+1], loss_mask[t] = mask[t+1]
    from krishna.training.data import ChatDataset
    ds = ChatDataset.__new__(ChatDataset)
    ds.tok, ds.seq_len, ds.use_task_tokens = tok, 64, True
    ds.read = lambda i: {"messages": msgs, "task": "friendly"}
    item = ds[0]
    x, y, m = item["input_ids"].tolist(), item["targets"].tolist(), item["loss_mask"].tolist()
    res["label_shift"] = x[1:] == y[:-1] and x[0] == tok.bos_id and \
        all(m[t] == (mask[t + 1] if t + 1 < len(mask) else 0) for t in range(len(m)))
    # causal: changing a future token must not change earlier logits
    model.eval()
    t = torch.tensor(ids, device=device)[None]
    t2 = t.clone()
    t2[0, -2] = (t2[0, -2] + 7) % tok.vocab_size
    l1, l2 = model(t)["logits"].float(), model(t2)["logits"].float()
    res["causal_max_diff"] = float((l1[0, :-2] - l2[0, :-2]).abs().max())
    res["causal_ok"] = res["causal_max_diff"] < 1e-3
    # KV cache: incremental decoding must reproduce full-forward logits
    cache = [(None, None)] * model.cfg.n_layers
    out = model(t[:, :5], kv_cache=cache, start_pos=0)
    inc = [out["logits"][0, -1].float()]
    for p in range(5, t.shape[1]):
        out = model(t[:, p:p + 1], kv_cache=out["kv_cache"], start_pos=p)
        inc.append(out["logits"][0, -1].float())
    full = l1[0, 4:]
    res["kv_cache_max_diff"] = float((torch.stack(inc) - full).abs().max())
    res["kv_cache_ok"] = res["kv_cache_max_diff"] < 2e-2
    return res


# ---------------------------------------------------------------- checkpoint behaviour
@torch.no_grad()
def task_losses(model, tok, device, split="val", seq_len=384, per_task=150, seed=0) -> dict:
    rng = random.Random(seed)
    model.eval()
    res = {}
    for f in sorted((PROCESSED_DIR / split).glob("chat_*.jsonl")):
        lines = f.read_text(encoding="utf-8").splitlines()
        tot, n = 0.0, 0
        for line in rng.sample(lines, min(per_task, len(lines))):
            try:
                r = json.loads(line)
            except ValueError:          # a file being rewritten by `dataset prepare`
                continue
            task = r.get("task", "friendly")
            ids, mask = tok.encode_chat(r["messages"], task=task, context=r.get("context"), system=SYSTEM_PROMPT)
            ids, mask = ids[:seq_len + 1], mask[:seq_len + 1]
            if sum(mask[1:]) == 0:
                continue
            x = torch.tensor(ids[:-1], device=device)[None]
            y = torch.tensor(ids[1:], device=device)[None]
            m = torch.tensor(mask[1:], device=device)[None]
            out = model(x, targets=y, loss_mask=m, task_ids=torch.tensor([TASK_INDEX.get(task, 0)], device=device))
            k = int(m.sum())
            tot += out["loss"].item() * k
            n += k
        if n:
            res[f.stem.replace("chat_", "")] = round(tot / n, 4)
    return res


def _distinct2(texts: list[str]) -> float:
    grams = [tuple(t.split()[i:i + 2]) for t in texts for i in range(max(0, len(t.split()) - 1))]
    return len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def behaviour(model, tok, device, prompts: list[str], task="friendly", seed=0, temperature=0.7) -> dict:
    from krishna.inference.generate import GenConfig, generate
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    rows, empties, p_stop = [], 0, []
    for i, q in enumerate(prompts):
        ids, _ = tok.encode_chat([{"role": "user", "content": q}], task=task, system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        tid = torch.tensor([TASK_INDEX[task]], device=device)
        logits = model(torch.tensor(ids, device=device)[None], task_ids=tid)["logits"][0, -1].float()
        probs = torch.softmax(logits, -1)
        p_stop.append(float(sum(probs[s] for s in stop)))
        g = GenConfig(max_new_tokens=60, temperature=temperature, seed=seed + i, min_new_tokens=0)
        new, _ = generate(model, ids, stop, g, TASK_INDEX[task], None, None, banned)
        text = tok.decode(new).strip()
        empties += not text
        rows.append({"prompt": q, "reply": text})
    return {"empty_rate": round(empties / max(1, len(prompts)), 3),
            "mean_first_token_stop_prob": round(sum(p_stop) / max(1, len(p_stop)), 4),
            "max_first_token_stop_prob": round(max(p_stop, default=0), 4),
            "distinct2": round(_distinct2([r["reply"] for r in rows]), 3), "samples": rows}


def heldout_prompts(split="test", task_file="chat_friendly", n=20, seed=0) -> list[str]:
    p = PROCESSED_DIR / split / f"{task_file}.jsonl"
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    rng = random.Random(seed)
    return [json.loads(l)["messages"][0]["content"][:300] for l in rng.sample(lines, min(n, len(lines)))]


def find_stage_checkpoints(size: str | None = None) -> dict[str, Path]:
    out = {}
    for d in sorted(CKPT_DIR.glob("*_*")):
        if (d / "best.pt").exists() and (size is None or d.name.startswith(size + "_")):
            out[d.name] = d / "best.pt"
    return out


def run(size: str | None = None, device: str = "auto", log=print, with_data: bool = True) -> dict:
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    tok = KrishnaTokenizer.load()
    report: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tokenizer_vocab": tok.vocab_size,
                    "checkpoints": {}}
    if with_data:
        log("· data report (train split)")
        report["data"] = data_report(tok)
    held = heldout_prompts()
    for name, path in find_stage_checkpoints(size).items():
        log(f"· checkpoint {name}")
        model, extra = FriendLM.load(path, dev)
        entry: dict = {"path": str(path), "params": model.num_params(), "vocab": model.cfg.vocab_size,
                       "extra": extra}
        if model.cfg.vocab_size != tok.vocab_size:
            entry["error"] = "vocab mismatch with current tokenizer"
            report["checkpoints"][name] = entry
            continue
        entry["pipeline"] = pipeline_checks(model, tok, dev)
        entry["task_loss_val"] = task_losses(model, tok, dev)
        entry["probes"] = behaviour(model, tok, dev, PROBES)
        if held:
            entry["heldout"] = behaviour(model, tok, dev, held, seed=100)
        report["checkpoints"][name] = entry
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    out = ROOT / "experiments" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"diag_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report["_path"] = str(path)
    return report
