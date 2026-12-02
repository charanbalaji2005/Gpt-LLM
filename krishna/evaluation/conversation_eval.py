"""Phase-4 validation of the RAW language model (no router, RAG, web, memory store, tools or grounding).

Three measurements, all automatic and reproducible:

1. Contextual relevance ranking (held-out test split). For each conversation the true final reply competes
   with K-1 replies taken from OTHER test conversations of the same task. Score = PMI
       log p(reply | conversation) - log p(reply | empty conversation)
   so a reply wins by fitting THIS input, not by being generically likely. Accuracy@1 (chance = 1/K)
   measures whether generation is conditioned on the user's message at all - the core failure of the old
   checkpoints.
2. Probe suite (krishna/evaluation/suites/conversation_v1.json, written before retraining): greetings,
   casual, multi-turn, context-dependent short messages, emotional, math, programming, knowledge, memory
   recall, ambiguous. Lenient lexical rubrics + generic checks (non-empty, no dataset artifacts, no loops,
   no code in non-programming replies). Several sampled replies per item.
3. All replies are written to Markdown for human reading (the automatic checks are proxies, not a judge).

GATE thresholds are fixed here, before training, and must not be tuned to results. Categories marked
`report` are measured but not gated: a 6-30M model is not expected to know facts or do arithmetic
reliably by itself - that is what the verified tools are for (reported separately as system accuracy).
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

from krishna.config import PROCESSED_DIR, ROOT

SUITE_DIR = Path(__file__).parent / "suites"

GATE = {
    "first_token_stop_prob_max": 0.5,      # mean P(stop) as first token, with min_new_tokens=0 semantics
    "artifact_rate_max": 0.02,
    "loop_rate_max": 0.05,
    "code_leak_rate_max": 0.05,            # code-like replies to non-programming prompts
    "ranking_acc_min": {"friendly": 0.40},  # chance = 0.10 with K=10
    "suite_pass_min": {"greeting": 0.75, "casual": 0.50, "multi_turn": 0.50, "context_dependent": 0.40,
                       "emotional": 0.60, "ambiguous": 0.33},
    "report_only": ["math", "programming", "knowledge", "memory_recall"],
}

_CODE_RE = re.compile(r"(\bdef \w+\(|\breturn\b|\bimport \w+|\bself\.|[{};]\s*$|^\s{4}\S.*\(|==|\bprint\()", re.M)


_CHAR_LOOP = re.compile(r"(.{2,12}?)\1{5,}", re.S)        # 'menmenmenmen...', '!?!?!?!?...'


def _loop(text: str) -> bool:
    from krishna import grounding as G
    return G.repetition_score(text) > 0.3 or bool(_CHAR_LOOP.search(text))


def _check(text: str, chk: dict) -> bool:
    low = text.lower()
    if "contains_any" in chk:
        return any(v.lower() in low for v in chk["contains_any"])
    if "not_contains_any" in chk:
        return not any(v.lower() in low for v in chk["not_contains_any"])
    if "max_words" in chk:
        return len(text.split()) <= chk["max_words"]
    if "min_words" in chk:
        return len(text.split()) >= chk["min_words"]
    raise ValueError(f"unknown check {chk}")


def _messages(item: dict) -> list[dict]:
    msgs = []
    for u, a in item.get("history", []):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": item["user"]}]


@torch.no_grad()
def history_state(model, tok, history: list, task: str = "friendly"):
    """LSTM state after the fixed history turns, computed exactly like the engine (_update_lstm)."""
    from krishna.training.data import TASK_INDEX, fit_chat
    if model.memory is None or not history:
        return None
    dev = next(model.parameters()).device
    st = model.memory.init_state(1, dev)
    tid = torch.tensor([TASK_INDEX.get(task, 0)], device=dev)
    for u, a in history:
        ids, _ = fit_chat(tok, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], task, None,
                          model.cfg.max_seq_len - 1)
        x = torch.tensor(ids[:-1], device=dev)[None]
        o = model(x, task_ids=tid, mem_state=st, return_hidden=True)
        st = model.memory.update(o["hidden"].float(), torch.ones_like(x, dtype=torch.bool), st)
    return st


@torch.no_grad()
def run_suite(model, tok, suite: str = "conversation_v1", samples: int = 3, temperature: float = 0.7,
              task: str = "friendly", max_new_tokens: int = 64, brain: bool = False, memory: bool = False) -> dict:
    """brain=True: generate through the brain runtime (understand -> plan -> generate) with ONE candidate, so
    configurations differ only in the components, not in reranking budget. memory=True: LSTM state from history."""
    from krishna.evaluation.diagnostics import find_artifacts
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    data = json.loads((SUITE_DIR / f"{suite}.json").read_text(encoding="utf-8"))
    dev = next(model.parameters()).device
    model.eval()
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    rows, by_cat = [], defaultdict(list)
    gen_counts = {"n": 0, "artifact": 0, "loop": 0, "code_leak": 0, "empty": 0}
    p_stop = []
    for item in data["items"]:
        ids, _ = tok.encode_chat(_messages(item), task=task, system=SYSTEM_PROMPT, add_generation_prompt=True)
        tid = torch.tensor([TASK_INDEX[task]], device=dev)
        logits = model(torch.tensor(ids, device=dev)[None], task_ids=tid)["logits"][0, -1].float()
        p_stop.append(float(torch.softmax(logits, -1)[list(stop)].sum()))
        replies = []
        mem = history_state(model, tok, item.get("history", []), task) if memory else None
        for s in range(samples):
            g = GenConfig(max_new_tokens=max_new_tokens, temperature=temperature if s else 0.0, seed=1000 + s)
            if brain and getattr(model, "brain", None) is not None:
                from krishna.brain.runtime import BrainRuntime, MetaPolicy
                text = BrainRuntime(model, tok, MetaPolicy(candidates=(1, 1, 1))).respond(
                    ids, task, g, TASK_INDEX[task], mem, banned).text
            else:
                new, _ = generate(model, ids, stop, g, TASK_INDEX[task], mem, None, banned)
                text = tok.decode(new).strip()
            ok_rubric = all(_check(text, c) for c in item["checks"])
            arts = find_artifacts(text, ("speaker_prefix",))
            loop = _loop(text)
            code_leak = item["category"] != "programming" and bool(_CODE_RE.search(text))
            gen_counts["n"] += 1
            gen_counts["artifact"] += bool(arts)
            gen_counts["loop"] += loop
            gen_counts["code_leak"] += code_leak
            gen_counts["empty"] += not text
            passed = ok_rubric and bool(text) and not arts and not loop and not code_leak
            replies.append({"text": text, "pass": passed, "rubric": ok_rubric, "artifacts": arts, "loop": loop,
                            "code_leak": code_leak, "greedy": s == 0})
        rate = sum(r["pass"] for r in replies) / len(replies)
        by_cat[item["category"]].append(rate)
        rows.append({"id": item["id"], "category": item["category"], "history": item.get("history", []),
                     "user": item["user"], "pass_rate": rate, "replies": replies})
    n = max(1, gen_counts["n"])
    return {"suite": suite, "samples_per_item": samples, "temperature": temperature,
            "category_pass": {c: round(sum(v) / len(v), 3) for c, v in sorted(by_cat.items())},
            "artifact_rate": round(gen_counts["artifact"] / n, 4), "loop_rate": round(gen_counts["loop"] / n, 4),
            "code_leak_rate": round(gen_counts["code_leak"] / n, 4), "empty_rate": round(gen_counts["empty"] / n, 4),
            "first_token_stop_prob": round(sum(p_stop) / max(1, len(p_stop)), 4), "items": rows}


@torch.no_grad()
def _reply_logprob(model, tok, msgs: list[dict], reply: str, task: str, seq_len: int, brain: bool = False) -> float:
    from krishna.config import TASK_TO_TOKEN
    from krishna.training.data import TASK_INDEX, fit_chat
    dev = next(model.parameters()).device
    ids, mask = fit_chat(tok, msgs + [{"role": "assistant", "content": reply}], task, None, seq_len)
    if sum(mask[1:]) == 0:
        return float("-inf")
    x = torch.tensor(ids[:-1], device=dev)[None]
    y = torch.tensor(ids[1:], device=dev)[None]
    m = torch.tensor(mask[1:], device=dev, dtype=torch.float)[None]
    tid = torch.tensor([TASK_INDEX.get(task, 0)], device=dev)
    cond = None
    if brain and getattr(model, "brain", None) is not None:
        S = tok.special
        bnd = model.reply_boundary(x, S["<ASSISTANT>"], {S[t] for t in TASK_TO_TOKEN.values()})
        h_c, lg, _ = model.understand(x, bnd, tid)                 # h_c depends only on positions <= boundary
        cond = model.make_cond(h_c, lg, bnd)
    logp = torch.log_softmax(model(x, task_ids=tid, cond=cond)["logits"].float(), -1)
    tok_lp = logp.gather(-1, y[..., None])[..., 0]
    return float((tok_lp * m).sum())


@torch.no_grad()
def ranking_accuracy(model, tok, task: str = "friendly", split: str = "test", n: int = 200, k: int = 10,
                     seq_len: int = 256, seed: int = 0, brain: bool = False) -> dict:
    p = PROCESSED_DIR / split / f"chat_{task}.jsonl"
    if not p.exists():
        return {"error": f"{p} missing"}
    recs = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            m = r.get("messages", [])
            if len(m) >= 2 and m[-1]["role"] == "assistant" and 2 <= len(m[-1]["content"].split()) <= 60:
                recs.append(m)
    rng = random.Random(seed)
    rng.shuffle(recs)
    recs = recs[: n + k]
    if len(recs) < k + 1:
        return {"error": "not enough test records"}
    model.eval()
    null_ctx = [{"role": "user", "content": ""}]
    null_cache: dict[str, float] = {}
    hits, mrr, used = 0, 0.0, 0
    for i, msgs in enumerate(recs[:n]):
        ctx, true = msgs[:-1], msgs[-1]["content"]
        others = [r[-1]["content"] for j, r in enumerate(recs) if j != i]
        cands = [true] + rng.sample(others, k - 1)
        scores = []
        for c in cands:
            if c not in null_cache:
                null_cache[c] = _reply_logprob(model, tok, null_ctx, c, task, seq_len, brain)
            scores.append(_reply_logprob(model, tok, ctx, c, task, seq_len, brain) - null_cache[c])
        if scores[0] == float("-inf"):
            continue
        rank = 1 + sum(s > scores[0] for s in scores[1:])
        hits += rank == 1
        mrr += 1.0 / rank
        used += 1
    return {"task": task, "k": k, "n": used, "acc@1": round(hits / max(1, used), 4),
            "mrr": round(mrr / max(1, used), 4), "chance": round(1 / k, 4)}


def gate(result: dict) -> dict:
    """Apply the fixed GATE thresholds; returns per-criterion pass/fail and overall."""
    s = result["suite"]
    checks = {
        "first_token_stop_prob": s["first_token_stop_prob"] <= GATE["first_token_stop_prob_max"],
        "artifact_rate": s["artifact_rate"] <= GATE["artifact_rate_max"],
        "loop_rate": s["loop_rate"] <= GATE["loop_rate_max"],
        "code_leak_rate": s["code_leak_rate"] <= GATE["code_leak_rate_max"],
    }
    for t, thr in GATE["ranking_acc_min"].items():
        r = result["ranking"].get(t, {})
        checks[f"ranking_{t}"] = r.get("acc@1", 0) >= thr
    for c, thr in GATE["suite_pass_min"].items():
        checks[f"suite_{c}"] = s["category_pass"].get(c, 0) >= thr
    return {"checks": checks, "passed": all(checks.values())}


def write_markdown(result: dict, path: Path) -> None:
    s = result["suite"]
    lines = [f"# Conversation validation: {result['checkpoint']}", "",
             f"{result['time']} · raw model only · {s['samples_per_item']} samples/item (first greedy, "
             f"then T={s['temperature']})", "", "## Gate", ""]
    for k, v in result["gate"]["checks"].items():
        lines.append(f"- {'PASS' if v else 'FAIL'} {k}")
    lines += ["", f"**Overall: {'PASSED' if result['gate']['passed'] else 'FAILED'}**", "", "## Ranking", ""]
    for t, r in result["ranking"].items():
        lines.append(f"- {t}: {r}")
    lines += ["", "## Category pass rates", ""] + [f"- {c}: {v:.0%}" for c, v in s["category_pass"].items()]
    lines += ["", "## Every reply", ""]
    for it in s["items"]:
        lines.append(f"### {it['id']} ({it['category']}) pass {it['pass_rate']:.0%}")
        for u, a in it["history"]:
            lines += [f"- user: {u}", f"- assistant (fixed): {a}"]
        lines.append(f"- **user: {it['user']}**")
        for r in it["replies"]:
            flag = "ok" if r["pass"] else "x"
            lines.append(f"  - [{flag}] {r['text']!r}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_checkpoint(path: Path, device: str = "auto", ranking_n: int = 200, samples: int = 3,
                        tasks: tuple[str, ...] = ("friendly",), log=print) -> dict:
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    tok = KrishnaTokenizer.load()
    model, extra = FriendLM.load(path, dev)
    fp = extra.get("tokenizer_fp")
    if model.cfg.vocab_size != tok.vocab_size or (fp and tok.fingerprint and fp != tok.fingerprint):
        raise ValueError(f"{path} is not compatible with the current tokenizer")
    t0 = time.time()
    log(f"· probe suite ({path})")
    suite = run_suite(model, tok, samples=samples)
    ranking = {}
    for t in tasks:
        log(f"· ranking {t}")
        ranking[t] = ranking_accuracy(model, tok, task=t, n=ranking_n)
    result = {"checkpoint": str(path), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "params": model.num_params(),
              "suite": suite, "ranking": ranking, "seconds": round(time.time() - t0, 1)}
    result["gate"] = gate(result)
    out = ROOT / "experiments" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(path).parent.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    (out / f"{stem}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(result, out / f"{stem}.md")
    result["_paths"] = [str(out / f"{stem}.json"), str(out / f"{stem}.md")]
    return result
