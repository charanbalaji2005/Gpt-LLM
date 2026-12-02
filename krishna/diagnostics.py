"""Diagnostics: find out WHICH part of FriendLM is broken, with measurements, not guesses.

    audit_chat_data      random user/assistant pairs: pairing, placeholders, truncation, mode collapse
    audit_pretrain_bin   is pretrain.bin stale / contaminated relative to the processed JSONL?
    audit_model          label shift, assistant-only mask, causal + padding masks, KV-cache equivalence,
                         tokenizer compatibility, EOS behaviour, LSTM influence
    compare_checkpoints  same held-out SFT loss for pretrain / sft / memory (catastrophic forgetting)
    component_ablation   identical prompts, greedy decoding, one component switched on at a time

Every function returns a plain dict so results can be written to reports/ as JSON.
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
        item = ds[i]
        rec = ds.read(i)
        ids, mask = ds.encode_fit(rec)
        x, y, lm = item["input_ids"].tolist(), item["targets"].tolist(), item["loss_mask"].tolist()
        shift_ok &= x[1:len(ids) - 1] == y[: len(ids) - 2] and y[: len(ids) - 1] == ids[1:]
        trained = tok.decode([t for t, m in zip(y, lm) if m], skip_special=False)
        expected = tok.decode([t for t, m in zip(ids[1:], mask[1:]) if m], skip_special=False)
        mask_ok &= trained == expected and all(m == 0 for t, m in zip(y, lm) if t == tok.pad_id)
        # every trained span must come from an assistant message
        replies = [m["content"] for m in rec["messages"] if m["role"] == "assistant"]
        for seg in trained.split("<END_TURN>"):
            seg = seg.strip()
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
    cache = [(None, None)] * model.cfg.n_layers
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


# ====================================================================== component ablation
DIAG_PROMPTS = ["hi", "yes", "soap", "youtube", "who", "how are you?", "tell me a joke",
                "what is the capital of France?", "who wrote Romeo and Juliet?", "what is 12 plus 7?",
                "I failed my exam today", "can you recommend a movie?",
                "write a python function to reverse a string", "what is a linked list?"]

MODES = {
    # name: engine component switches
    "transformer":        dict(lstm=False, rag=False, web=False, memory=False, tools=False, grounding=False),
    "transformer+lstm":   dict(lstm=True, rag=False, web=False, memory=False, tools=False, grounding=False),
    "transformer+rag":    dict(lstm=False, rag=True, web=False, memory=False, tools=False, grounding=False),
    "transformer+web":    dict(lstm=False, rag=False, web=True, memory=False, tools=False, grounding=False),
    "transformer+tools":  dict(lstm=False, rag=False, web=False, memory=False, tools=True, grounding=True),
    "full":               dict(lstm=True, rag=True, web=True, memory=True, tools=True, grounding=True),
}


def reply_quality(engine, query: str, text: str, task: str) -> dict:
    from krishna import grounding as G
    rel = engine.relevance(query, text, task) if text.strip() and engine.model is not None else None
    return {"empty": not text.strip(), "repetition": round(G.repetition_score(text), 3),
            "artifacts": find_artifacts(text, ("speaker_prefix",) if task in ("code", "dsa") else ()),
            "relevance_pmi": None if rel is None else round(rel, 3)}


def component_ablation(checkpoint: Path | None, prompts: list[str] | None = None, modes: list[str] | None = None,
                       multi_turn: bool = True, device: str = "auto") -> dict:
    """Identical prompts, greedy decoding, each component mode in a fresh engine.
    multi_turn=True feeds the prompts as ONE conversation (history + LSTM state accumulate), which is
    where memory-related degradation shows up; False resets before every prompt."""
    from krishna.engine import Components, KrishnaEngine
    from krishna.inference.generate import GenConfig
    prompts = prompts or DIAG_PROMPTS
    out: dict = {"multi_turn": multi_turn, "modes": {}}
    for name in modes or list(MODES):
        comp = Components(**MODES[name])
        eng = KrishnaEngine(checkpoint, device=device, online=comp.web, components=comp,
                            gen=GenConfig(temperature=0.0, repetition_penalty=1.0, max_new_tokens=64, seed=0),
                            session=f"diag-{name}")
        eng.reset()
        rows = []
        for q in prompts:
            if not multi_turn:
                eng.reset()
            try:
                r = eng.respond(q)
                rows.append({"q": q, "task": r.task, "strategy": r.strategy, "raw": r.raw_model_text,
                             "shown": r.text, "source": r.source, **reply_quality(eng, q, r.raw_model_text, r.task)})
            except Exception as e:  # a crash is a finding, not a reason to stop the ablation
                rows.append({"q": q, "error": f"{type(e).__name__}: {e}"})
        eng.reset()
        n = len(rows)
        ok = [r for r in rows if "error" not in r]
        rel = [r["relevance_pmi"] for r in ok if r.get("relevance_pmi") is not None]
        out["modes"][name] = {
            "rows": rows,
            "summary": {"n": n, "errors": n - len(ok), "empty": sum(r["empty"] for r in ok),
                        "looping": sum(r["repetition"] >= 0.35 for r in ok),
                        "artifacts": sum(bool(r["artifacts"]) for r in ok),
                        "mean_relevance_pmi": round(sum(rel) / len(rel), 3) if rel else None,
                        "irrelevant(pmi<0.1)": sum(x < 0.1 for x in rel),
                        "distinct_replies": len({r["raw"] for r in ok})}}
        del eng
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out
