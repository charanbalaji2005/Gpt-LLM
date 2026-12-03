"""Stage-0 diagnostics: find out WHICH part of FriendLM is broken, with measurements, not guesses.

Merged 2026-12-02 from two independent implementations (friendlm-14: data / pretrain.bin / mechanics /
LSTM influence / checkpoint comparison; friendlm-2e: generation behaviour on probes and held-out prompts).

    audit_chat_data      random records per chat file: role order, placeholders/artifacts, truncation of the
                         supervised reply, prompt/reply lengths, opening-phrase mode collapse
    audit_pretrain_bin   is pretrain.bin stale / contaminated relative to the processed JSONL?
    audit_model          tokenizer compatibility, label shift, assistant-only mask, causal + padding masks,
                         KV-cache equivalence - on a REAL checkpoint and REAL records
    lstm_influence       how much the LSTM state changes next-token distributions; gate openness
    sft_val_loss         held-out assistant-token loss per task (same numbers for every checkpoint)
    behaviour            raw-model replies to probes / held-out prompts: empty rate, first-token stop prob,
                         distinct-2, artifacts
    run                  everything above -> experiments/diagnostics/diag_<time>.json (`friendlm diagnose`)

Every function returns a plain dict. Component ablations live in krishna/evaluation/ablation.py.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import torch

from krishna.config import PROCESSED_DIR

# Dataset artefacts that must never reach a model reply (or a training target).
ARTIFACT_PATTERNS = {
    "_comma_": r"_comma_",
    "__eou__": r"__eou__",
    "#PersonN#": r"#Person\d#",
    "pii_placeholder": r"\[(?:EMAIL|PHONE|NUMBER|ID)\]",
    "twitter_handle": r"(?:^|\s)@\w{3,}",
    "replacement_char": "�",
    "html_entity": r"&(?:amp|lt|gt|quot|nbsp|#\d+);",
    "speaker_prefix": r"(?m)^\s*(?:Human|Assistant|User|Bot|Person ?\d|Speaker ?\d)\s*\d?\s*:",
}
_ARTIFACT_RE = {k: re.compile(v) for k, v in ARTIFACT_PATTERNS.items()}


def find_artifacts(text: str, skip: tuple[str, ...] = ()) -> list[str]:
    return [k for k, rx in _ARTIFACT_RE.items() if k not in skip and rx.search(text)]


# ====================================================================== data
def _line_offsets(path: Path) -> list[int]:
    offs, off = [], 0
    with open(path, "rb") as fh:
        for line in fh:
            offs.append(off)
            off += len(line)
    return offs


def _read_at(path: Path, off: int) -> dict | None:
    with open(path, "rb") as fh:
        fh.seek(off)
        try:
            return json.loads(fh.readline())
        except json.JSONDecodeError:
            return None


def _opening(text: str, n: int = 5) -> str:
    return " ".join(re.findall(r"[\w']+", text.lower())[:n])


def audit_chat_data(tok, split: str = "train", n: int = 200, seq_len: int = 384, seed: int = 0,
                    data_dir: Path | None = None, system: str | None = None, samples_out: Path | None = None,
                    opening_scan: int = 20000) -> dict:
    """Randomly inspects `n` records per chat file and measures what training will actually see."""
    from krishna.training.data import SYSTEM_PROMPT
    system = SYSTEM_PROMPT if system is None else system
    d = (data_dir or PROCESSED_DIR) / split
    rnd = random.Random(seed)
    report: dict = {"split": split, "seq_len": seq_len, "files": {}}
    sample_lines: list[str] = []
    for f in sorted(d.glob("chat_*.jsonl")):
        offs = _line_offsets(f)
        if not offs:
            continue
        pick = rnd.sample(offs, min(n, len(offs)))
        r = {"records": len(offs), "sampled": 0, "bad_json": 0, "bad_roles": 0, "empty_turn": 0,
             "user_equals_assistant": 0, "artifacts": Counter(), "zero_target_after_trunc": 0,
             "partially_truncated_target": 0, "kept_target_frac": [], "prompt_tokens": [],
             "reply_tokens": [], "sources": Counter(), "multi_turn": 0, "has_context": 0}
        for off in pick:
            rec = _read_at(f, off)
            if rec is None:
                r["bad_json"] += 1
                continue
            r["sampled"] += 1
            msgs = rec.get("messages", [])
            r["sources"][rec.get("source", "?")] += 1
            roles = [m.get("role") for m in msgs]
            if not msgs or roles[0] != "user" or roles[-1] != "assistant" or any(
                    a == b for a, b in zip(roles, roles[1:])):
                r["bad_roles"] += 1
            if any(not str(m.get("content", "")).strip() for m in msgs):
                r["empty_turn"] += 1
            if len(msgs) >= 2 and msgs[0]["content"].strip().lower() == msgs[1]["content"].strip().lower():
                r["user_equals_assistant"] += 1
            r["multi_turn"] += sum(x == "assistant" for x in roles) >= 2
            r["has_context"] += bool(rec.get("context"))
            skip = ("speaker_prefix",) if f.stem == "chat_code" else ()
            for m in msgs:
                for a in find_artifacts(m["content"], skip):
                    r["artifacts"][f"{m['role']}:{a}"] += 1
            # what the SFT loader really trains on (same template, same truncation)
            ids, mask = tok.encode_chat(msgs, task=rec.get("task"), context=rec.get("context"), system=system)
            full = sum(mask)
            kept = sum(mask[: seq_len + 1])
            first_reply = mask.index(1) if 1 in mask else len(mask)
            r["prompt_tokens"].append(first_reply)
            r["reply_tokens"].append(full)
            r["kept_target_frac"].append(kept / full if full else 0.0)
            if kept == 0:
                r["zero_target_after_trunc"] += 1
            elif kept < full:
                r["partially_truncated_target"] += 1
            if len(sample_lines) < 10_000:
                u = msgs[0]["content"][:300].replace("\n", " ⏎ ") if msgs else ""
                a = msgs[1]["content"][:300].replace("\n", " ⏎ ") if len(msgs) > 1 else ""
                sample_lines.append(f"| {f.stem} | {rec.get('source', '?')} | {u} | {a} |")
        # mode collapse: how often the FIRST assistant reply opens with the same words
        openings = Counter()
        for off in offs[:opening_scan] if len(offs) <= opening_scan else rnd.sample(offs, opening_scan):
            rec = _read_at(f, off)
            if rec:
                for m in rec.get("messages", []):
                    if m["role"] == "assistant":
                        openings[_opening(m["content"])] += 1
                        break
        tot = sum(openings.values()) or 1
        s = r["sampled"] or 1
        kt = sorted(r.pop("kept_target_frac"))
        pt, rt = sorted(r.pop("prompt_tokens")), sorted(r.pop("reply_tokens"))
        med = lambda v: v[len(v) // 2] if v else 0  # noqa: E731
        r.update({
            "artifacts": dict(r["artifacts"]), "sources": dict(r["sources"].most_common(8)),
            "zero_target_rate": r["zero_target_after_trunc"] / s,
            "truncated_target_rate": r["partially_truncated_target"] / s,
            "median_kept_target_frac": med(kt), "median_prompt_tokens": med(pt), "median_reply_tokens": med(rt),
            "p90_prompt_tokens": pt[int(0.9 * (len(pt) - 1))] if pt else 0,
            "top_openings": [(o, c, round(c / tot, 4)) for o, c in openings.most_common(10)],
            "top10_opening_share": round(sum(c for _, c in openings.most_common(10)) / tot, 4),
        })
        report["files"][f.stem] = r
    if samples_out:
        samples_out.parent.mkdir(parents=True, exist_ok=True)
        samples_out.write_text("| file | source | user | assistant |\n|---|---|---|---|\n" + "\n".join(sample_lines),
                               encoding="utf-8")
        report["samples_file"] = str(samples_out)
    return report


def audit_pretrain_bin(tok, split: str = "train", data_dir: Path | None = None, windows: int = 400,
                       seed: int = 0) -> dict:
    """Stale-cache and contamination check for the flat token file used by pretraining."""
    import numpy as np
    from krishna.config import TOKENIZER_PATH
    from krishna.training.data import pretrain_bin_is_stale
    d = (data_dir or PROCESSED_DIR) / split
    binf, meta = d / "pretrain.bin", d / "pretrain.meta.json"
    if not binf.exists():
        return {"exists": False}
    m = json.loads(meta.read_text()) if meta.exists() else {}
    stale, why = pretrain_bin_is_stale(split, data_dir)
    data = np.memmap(binf, dtype=m.get("dtype", "uint16"), mode="r")
    out = {"exists": True, "tokens": int(len(data)), "stale": stale, "stale_reasons": why,
           "tokenizer_newer_than_bin": TOKENIZER_PATH.exists() and TOKENIZER_PATH.stat().st_mtime > binf.stat().st_mtime,
           "max_token_id": int(data[: min(len(data), 50_000_000)].max()), "vocab_size": tok.vocab_size}
    rnd = random.Random(seed)
    arts = Counter()
    for _ in range(windows):
        j = rnd.randint(0, max(0, len(data) - 512))
        for a in find_artifacts(tok.decode([int(x) for x in data[j:j + 512]])):
            arts[a] += 1
    out["artifact_windows"] = dict(arts)
    out["windows_checked"] = windows
    # exact count of the `_comma_` placeholder (the one users actually saw in replies)
    pat = np.array(tok.encode("_comma_"), dtype=data.dtype)
    cnt, step = 0, 20_000_000
    for s in range(0, len(data), step):
        a = np.asarray(data[s:s + step + len(pat) - 1])
        if len(a) < len(pat):
            break
        hit = np.ones(len(a) - len(pat) + 1, bool)
        for k, v in enumerate(pat):
            hit &= a[k:len(a) - len(pat) + 1 + k] == v
        cnt += int(hit.sum())
    out["_comma_occurrences"] = cnt
    return out


# ====================================================================== model mechanics
@torch.no_grad()
def audit_model(model, tok, split: str = "val", seq_len: int = 128, data_dir: Path | None = None) -> dict:
    """Mechanical correctness checks on a real checkpoint and real data."""
    from krishna.training.data import ChatDataset, SYSTEM_PROMPT, collate
    dev = next(model.parameters()).device
    model.eval()
    res: dict = {}
    # 1. tokenizer compatibility
    res["vocab_match"] = model.cfg.vocab_size == tok.vocab_size
    res["special_ids_in_range"] = all(0 <= i < model.cfg.vocab_size for i in tok.special.values())
    emb = model.backbone.tok_emb.weight.float()
    norms = emb.norm(dim=-1)
    sp = {k: round(float(norms[v]), 3) for k, v in tok.special.items()}
    res["special_token_emb_norm"] = sp
    res["mean_token_emb_norm"] = round(float(norms.mean()), 3)
    init_norm = 0.02 * math.sqrt(model.cfg.d_model)
    res["untrained_special_tokens"] = [k for k, v in sp.items() if abs(v - init_norm) < 0.15 * init_norm]

    # 2. label shift + assistant-only mask on real records
    ds = ChatDataset(tok, split, seq_len, data_dir=data_dir)
    shift_ok, mask_ok, checked = True, True, 0
    for i in random.Random(0).sample(range(len(ds)), min(32, len(ds))):
        # The record actually used: __getitem__ swaps in another record of the same task when this one has
        # no supervised tokens, so comparing against ds.read(i) reported a false masking failure.
        item, rec = ds.item_with_record(i)
        ids, mask = ds.encode_fit(rec)
        x, y, lm = item["input_ids"].tolist(), item["targets"].tolist(), item["loss_mask"].tolist()
        shift_ok &= x[1:len(ids) - 1] == y[: len(ids) - 2] and y[: len(ids) - 1] == ids[1:]
        trained = tok.decode([t for t, m in zip(y, lm) if m], skip_special=False)
        expected = tok.decode([t for t, m in zip(ids[1:], mask[1:]) if m], skip_special=False)
        mask_ok &= trained == expected and all(m == 0 for t, m in zip(y, lm) if t == tok.pad_id)
        # every trained span must come from an assistant message
        replies = [m["content"] for m in rec["messages"] if m["role"] == "assistant"]
        for seg in trained.split("<END_TURN>"):
            # Truncation at seq_len can split a multi-byte character (byte-level BPE); the decoded half
            # character is U+FFFD, which made a correct prefix of the reply fail startswith (audit 2026-12-04:
            # the only failure in 64 records was a Korean-commented python-train function).
            seg = seg.strip().rstrip("�").strip()
            if seg and not any(seg in tok.decode(tok.encode(r)) or tok.decode(tok.encode(r)).startswith(seg)
                               for r in replies):
                mask_ok = False
        checked += 1
    res["label_shift_ok"], res["assistant_only_mask_ok"], res["records_checked"] = shift_ok, mask_ok, checked

    # 3. causal mask: changing a future token must not change earlier logits
    b = collate([ds[0]])
    x = b["input_ids"][:, :64].to(dev)
    l1 = model(x)["logits"].float()
    x2 = x.clone()
    x2[0, 40:] = (x2[0, 40:] + 7) % model.cfg.vocab_size
    l2 = model(x2)["logits"].float()
    res["causal_max_diff_before_change"] = float((l1[0, :40] - l2[0, :40]).abs().max())
    # 4. right padding must not change logits of the real tokens
    xp = torch.cat([x, torch.full((1, 16), tok.pad_id, device=dev)], 1)
    lp = model(xp)["logits"].float()
    res["padding_max_diff"] = float((lp[0, :64] - l1[0]).abs().max())

    # 5. KV cache vs full forward, token by token, on the actual chat template
    ids, _ = tok.encode_chat([{"role": "user", "content": "hello, how are you today?"}], task="friendly",
                             system=SYSTEM_PROMPT, add_generation_prompt=True)
    full = torch.tensor(ids, device=dev)[None]
    tid = torch.tensor([0], device=dev)
    ref = model(full, task_ids=tid)["logits"].float()[0]
    cache = model.empty_cache()
    split_at = len(ids) // 2
    o = model(full[:, :split_at], task_ids=tid, kv_cache=cache, start_pos=0)
    outs = [o["logits"].float()[0]]
    cache = o["kv_cache"]
    for p in range(split_at, len(ids)):
        o = model(full[:, p:p + 1], task_ids=tid, kv_cache=cache, start_pos=p)
        cache = o["kv_cache"]
        outs.append(o["logits"].float()[0])
    res["kv_cache_max_diff"] = float((torch.cat(outs) - ref).abs().max())
    return res


@torch.no_grad()
def lstm_influence(model, tok, prompts: list[str], history_turns: int = 3) -> dict:
    """How much the LSTM state changes next-token distributions (KL) and how strongly the gate opens."""
    from krishna.training.data import SYSTEM_PROMPT
    if model.memory is None:
        return {"lstm": False}
    dev = next(model.parameters()).device
    st = model.memory.init_state(1, dev)
    convo = [("hi", "Hello! How are you?"), ("i am fine, just tired", "Sorry to hear that. Long day?"),
             ("yes, lots of exams", "Good luck with your exams!")][:history_turns]
    for u, a in convo:
        ids, _ = tok.encode_chat([{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                                 task="friendly", system=SYSTEM_PROMPT)
        x = torch.tensor(ids, device=dev)[None]
        o = model(x, task_ids=torch.tensor([0], device=dev), mem_state=st, return_hidden=True)
        st = model.memory.update(o["hidden"].float(), torch.ones_like(x, dtype=torch.bool), st)
    kls, gates = [], []
    for q in prompts:
        ids, _ = tok.encode_chat([{"role": "user", "content": q}], task="friendly", system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        x = torch.tensor(ids, device=dev)[None]
        tid = torch.tensor([0], device=dev)
        p0 = model(x, task_ids=tid)["logits"][0, -1].float().log_softmax(-1)
        p1 = model(x, task_ids=tid, mem_state=st)["logits"][0, -1].float().log_softmax(-1)
        kls.append(float((p1.exp() * (p1 - p0)).sum()))
        if hasattr(model.memory, "gate_value"):                     # cross-attention memory: tanh(alpha)
            gates.append(model.memory.gate_value())
        else:                                                       # legacy additive memory
            e = model.backbone.embed(x, tid)
            m = model.memory.proj(st[0])[:, None, :].expand_as(e)
            gates.append(float(torch.sigmoid(model.memory.gate(torch.cat([e, m], -1))).mean()))
    return {"lstm": True, "state_norm": float(st[0].norm()), "mean_gate": sum(gates) / len(gates),
            "mean_kl_nats": sum(kls) / len(kls), "max_kl_nats": max(kls)}


@torch.no_grad()
def sft_val_loss(model, tok, split: str = "val", seq_len: int = 384, max_batches: int = 40, bs: int = 8,
                 data_dir: Path | None = None, tasks: list[str] | None = None) -> dict:
    """Assistant-token loss on held-out chats, per task (same numbers for every checkpoint)."""
    from krishna.training.data import ChatDataset, collate
    dev = next(model.parameters()).device
    model.eval()
    out = {}
    ds = ChatDataset(tok, split, seq_len, data_dir=data_dir)
    by_task: dict[str, list[int]] = {}
    for i, (_, _, t) in enumerate(ds.index):
        by_task.setdefault(t, []).append(i)
    for t, idx in sorted(by_task.items()):
        if tasks and t not in tasks:
            continue
        idx = idx[: max_batches * bs]
        tot, n = 0.0, 0.0
        for s in range(0, len(idx), bs):
            b = collate([ds[i] for i in idx[s:s + bs]])
            o = model(b["input_ids"].to(dev), targets=b["targets"].to(dev), loss_mask=b["loss_mask"].to(dev),
                      task_ids=b["task_ids"].to(dev) if b["task_ids"] is not None else None)
            k = float(b["loss_mask"].sum())
            tot += float(o["loss"]) * k
            n += k
        out[t] = round(tot / max(n, 1), 4)
    out["mean"] = round(sum(v for k, v in out.items()) / max(1, len(out)), 4)
    return out


def compare_checkpoints(paths: list[Path], tok, device, data_dir: Path | None = None) -> dict:
    from krishna.model.friendlm import FriendLM
    rows = {}
    for p in paths:
        if not Path(p).exists():
            continue
        m, extra = FriendLM.load(p, device)
        if m.cfg.vocab_size != tok.vocab_size:
            rows[str(p)] = {"error": f"vocab {m.cfg.vocab_size} != tokenizer {tok.vocab_size}"}
            continue
        rows[str(p)] = {"stage": extra.get("stage"), "step": extra.get("step"),
                        "params_M": round(m.num_params() / 1e6, 2),
                        "sft_val_loss": sft_val_loss(m, tok, data_dir=data_dir)}
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return rows


# ====================================================================== behaviour (generation)
# Fixed probes: the prompts users actually reported, plus one per task. They are DIAGNOSTICS, not training
# data and not hard-coded answers.
PROBES = ["hi", "hello, how are you?", "yes", "no", "who", "why", "soap", "youtube", "tell me a joke",
          "I failed my exam today", "i feel sad today", "what is the capital of France?",
          "who wrote Romeo and Juliet?", "what is 12 plus 7?", "can you help me with my homework?",
          "write a python function to reverse a string", "what is a linked list?", "tell me a short story"]


def _distinct2(texts: list[str]) -> float:
    grams = [tuple(t.split()[i:i + 2]) for t in texts for i in range(max(0, len(t.split()) - 1))]
    return len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def behaviour(model, tok, prompts: list[str], task: str = "friendly", seed: int = 0, temperature: float = 0.7,
              max_new_tokens: int = 60) -> dict:
    """Raw model only (no router, RAG, memory, tools, grounding). Measures premature EOS (probability of a
    stop token as the FIRST token), empty replies under the old decoder (min_new_tokens=0), artifacts,
    lexical diversity, and keeps every reply for human reading."""
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    dev = next(model.parameters()).device
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    rows, empties, p_stop, arts = [], 0, [], Counter()
    for i, q in enumerate(prompts):
        ids, _ = tok.encode_chat([{"role": "user", "content": q}], task=task, system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        tid = torch.tensor([TASK_INDEX[task]], device=dev)
        logits = model(torch.tensor(ids, device=dev)[None], task_ids=tid)["logits"][0, -1].float()
        probs = torch.softmax(logits, -1)
        p_stop.append(float(sum(probs[s] for s in stop)))
        g = GenConfig(max_new_tokens=max_new_tokens, temperature=temperature, seed=seed + i, min_new_tokens=0)
        new, _ = generate(model, ids, stop, g, TASK_INDEX[task], None, None, banned)
        text = tok.decode(new).strip()
        empties += not text
        for a in find_artifacts(text, ("speaker_prefix",)):
            arts[a] += 1
        rows.append({"prompt": q, "reply": text})
    n = max(1, len(prompts))
    return {"empty_rate": round(empties / n, 3), "mean_first_token_stop_prob": round(sum(p_stop) / n, 4),
            "max_first_token_stop_prob": round(max(p_stop, default=0), 4),
            "distinct2": round(_distinct2([r["reply"] for r in rows]), 3), "artifacts": dict(arts),
            "samples": rows}


def heldout_prompts(split: str = "test", task_file: str = "chat_friendly", n: int = 20, seed: int = 0) -> list[str]:
    p = PROCESSED_DIR / split / f"{task_file}.jsonl"
    if not p.exists():
        return []
    offs = _line_offsets(p)
    out = []
    for off in random.Random(seed).sample(offs, min(n, len(offs))):
        rec = _read_at(p, off)
        if rec and rec.get("messages"):
            out.append(rec["messages"][0]["content"][:300])
    return out


def find_stage_checkpoints(size: str | None = None) -> dict[str, Path]:
    from krishna.config import CKPT_DIR
    out = {}
    for d in sorted(CKPT_DIR.glob("*_*")):
        if (d / "best.pt").exists() and (size is None or d.name.startswith(size + "_")):
            out[d.name] = d / "best.pt"
    return out


def run(size: str | None = None, device: str = "auto", log=print, with_data: bool = True,
        checkpoints: dict[str, Path] | None = None, data_samples: int = 200) -> dict:
    """Full Stage-0 report: data audit, pretrain.bin audit, and per checkpoint mechanics, held-out
    per-task loss, LSTM influence and generation behaviour. Written to experiments/diagnostics/."""
    import time
    from krishna.config import ROOT
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    tok = KrishnaTokenizer.load()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "experiments" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tokenizer_vocab": tok.vocab_size,
                    "checkpoints": {}}
    if with_data:
        log("· chat data audit")
        report["data"] = audit_chat_data(tok, n=data_samples, samples_out=out_dir / f"samples_{stamp}.md")
        log("· pretrain.bin audit")
        report["pretrain_bin"] = audit_pretrain_bin(tok)
    held = heldout_prompts()
    for name, path in (checkpoints or find_stage_checkpoints(size)).items():
        log(f"· checkpoint {name}")
        model, extra = FriendLM.load(path, dev)
        entry: dict = {"path": str(path), "params": model.num_params(), "vocab": model.cfg.vocab_size,
                       "extra": extra}
        if model.cfg.vocab_size != tok.vocab_size:
            entry["error"] = f"vocab {model.cfg.vocab_size} != tokenizer {tok.vocab_size}"
            report["checkpoints"][name] = entry
            continue
        entry["mechanics"] = audit_model(model, tok)
        entry["sft_val_loss"] = sft_val_loss(model, tok, max_batches=10)
        entry["lstm"] = lstm_influence(model, tok, PROBES[:6])
        entry["probes"] = behaviour(model, tok, PROBES)
        if held:
            entry["heldout"] = behaviour(model, tok, held, seed=100)
        report["checkpoints"][name] = entry
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    path = out_dir / f"diag_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report["_path"] = str(path)
    return report
