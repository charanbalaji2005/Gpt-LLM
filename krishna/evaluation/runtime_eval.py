"""Runtime evaluation: does the CHAT RUNTIME help or hurt the trained model?

`evaluate conversation` tests the raw model. This module tests what `friendlm chat` actually does around it:
how many history turns go into the prompt, whether stored memories are injected, and what the model then
generates when its own replies become the history.

Two measurements on held-out multi-turn dialogues (test split, never trained on):

  teacher_forced(policy)  NLL of the TRUE reply under the prompt the runtime would build (true history).
                          Lower = the runtime's prompt supports the right reply better.
                          Context gain = NLL under a different dialogue's history minus NLL under its own:
                          > 0 means the reply really depends on this conversation.
  free_run(policy)        The engine chats through the user turns with ITS OWN replies as history, as in
                          `friendlm chat`. Reports copy-of-previous-reply rate, loops, empty replies, and
                          relevance = NLL(reply | other dialogue) - NLL(reply | own dialogue).

Policies differ only in runtime settings (history window, injected memory); the weights are identical.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from krishna.config import PROCESSED_DIR
from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX


@dataclass
class Policy:
    name: str
    history_turns: int = 3          # user+assistant PAIRS kept in the prompt (engine default: 3 pairs = 6 msgs)
    memory: str | None = None       # memory text injected into <MEMORY>, as the engine would


def load_dialogues(split: str = "test", n: int = 60, min_assistant: int = 3, seed: int = 0,
                   data_dir: Path | None = None) -> list[list[dict]]:
    f = (data_dir or PROCESSED_DIR) / split / "chat_friendly.jsonl"
    out = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            msgs = r.get("messages", [])
            if sum(m["role"] == "assistant" for m in msgs) >= min_assistant and msgs[0]["role"] == "user":
                out.append(msgs[: 2 * min_assistant + 2])
    random.Random(seed).shuffle(out)
    return out[:n]


def _prompt(tok, history: list[dict], query: str, pol: Policy) -> list[int]:
    hist = history[-2 * pol.history_turns:] if pol.history_turns > 0 else []
    return tok.encode_chat(hist + [{"role": "user", "content": query}], task="friendly", system=SYSTEM_PROMPT,
                           memory=pol.memory, add_generation_prompt=True)[0]


@torch.no_grad()
def reply_nll(model, tok, prompt_ids: list[int], reply: str) -> float:
    """Mean NLL per token of `reply` + <END_TURN> after the prompt."""
    dev = next(model.parameters()).device
    r = tok.encode(reply) + [tok.end_turn_id]
    ids = (prompt_ids + r)[-model.cfg.max_seq_len:]
    n_r = min(len(r), len(ids) - 1)
    x = torch.tensor(ids[:-1], device=dev)[None]
    y = torch.tensor(ids[1:], device=dev)[None]
    logits = model(x, task_ids=torch.tensor([TASK_INDEX["friendly"]], device=dev))["logits"][0].float()
    lp = torch.log_softmax(logits[-n_r:], -1).gather(-1, y[0, -n_r:, None])
    return float(-lp.mean())


def teacher_forced(model, tok, dialogues, pol: Policy) -> dict:
    own, swapped = [], []
    for d, msgs in enumerate(dialogues):
        other = dialogues[(d + 1) % len(dialogues)]
        for i in range(2, len(msgs) - 1, 2):              # assistant turns that HAVE earlier history
            if msgs[i]["role"] != "user" or msgs[i + 1]["role"] != "assistant":
                continue
            q, true = msgs[i]["content"], msgs[i + 1]["content"]
            own.append(reply_nll(model, tok, _prompt(tok, msgs[:i], q, pol), true))
            swapped.append(reply_nll(model, tok, _prompt(tok, other[:i], q, pol), true))
    n = len(own) or 1
    return {"items": len(own), "true_reply_nll": round(sum(own) / n, 4),
            "context_gain": round(sum(s - o for s, o in zip(swapped, own)) / n, 4),
            "context_gain_pos_frac": round(sum(s > o for s, o in zip(swapped, own)) / n, 3)}


def _ngrams(text: str, k: int = 3) -> set:
    w = re.findall(r"[\w']+", text.lower())
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)} or ({tuple(w)} if w else set())


def copies_previous(reply: str, previous: list[str], thr: float = 0.6) -> bool:
    """The reply repeats an earlier assistant reply (>= thr of its word 3-grams appear in one of them)."""
    g = _ngrams(reply)
    if not g:
        return False
    return any(len(g & _ngrams(p)) / len(g) >= thr for p in previous if p.strip())


def free_run(engine, model, tok, dialogues, pol: Policy, seed: int = 0) -> dict:
    """Engine replies with its own history (like `friendlm chat`), using this policy's runtime settings."""
    from krishna import grounding as G
    from krishna.diagnostics import find_artifacts
    rows, rel, copies, loops, empty, arts = [], [], 0, 0, 0, 0
    for d, msgs in enumerate(dialogues):
        engine.reset()
        engine.history_turns = pol.history_turns
        engine.forced_memory = pol.memory
        other = dialogues[(d + 1) % len(dialogues)]
        prev_replies: list[str] = []
        for i in range(0, len(msgs) - 1, 2):
            q = msgs[i]["content"]
            hist_before = list(engine.history)
            r = engine.respond(q)
            text = r.text
            if i >= 2:                                    # judge turns that have history
                empty += not text.strip()
                loops += G.repetition_score(text) >= 0.35
                copies += copies_previous(text, prev_replies)
                arts += bool(find_artifacts(text, ("speaker_prefix",)))
                if text.strip():
                    p_own = _prompt(tok, hist_before, q, pol)
                    p_other = _prompt(tok, other[:i], q, pol)
                    rel.append(reply_nll(model, tok, p_other, text) - reply_nll(model, tok, p_own, text))
                rows.append({"dialogue": d, "turn": i // 2, "user": q, "reply": text, "source": r.source})
            prev_replies.append(text)
    n = len(rows) or 1
    return {"turns_judged": len(rows), "copy_prev_rate": round(copies / n, 3), "loop_rate": round(loops / n, 3),
            "empty_rate": round(empty / n, 3), "artifact_rate": round(arts / n, 3),
            "relevance_gain": round(sum(rel) / max(1, len(rel)), 4),
            "relevant_frac": round(sum(x > 0 for x in rel) / max(1, len(rel)), 3),
            "distinct_replies": round(len({r["reply"] for r in rows}) / n, 3), "rows": rows}


DEFAULT_POLICIES = [
    Policy("history3_no_memory", 3, None),
    Policy("history3_with_memory", 3, "User's name is Ravi; I like cricket"),
    Policy("history2_no_memory", 2, None),
    Policy("history1_no_memory", 1, None),
]


def run(checkpoint: Path | None = None, n: int = 40, seed: int = 0, policies: list[Policy] | None = None,
        free: bool = True, data_dir: Path | None = None, log=print) -> dict:
    from krishna.engine import KrishnaEngine
    from krishna.inference.generate import GenConfig
    eng = KrishnaEngine(checkpoint, online=False, session=f"runtime-eval-{seed}", grounding=True,
                        gen=GenConfig(temperature=0.8, seed=seed))
    if eng.model is None:
        raise RuntimeError(f"no model loaded: {eng.load_error or 'no checkpoint'}")
    eng.memory_enabled = False                   # never read or write the user's real long-term memory
    dialogues = load_dialogues("test", n, seed=seed, data_dir=data_dir)
    out = {"checkpoint": str(eng.ckpt), "dialogues": len(dialogues), "seed": seed, "policies": {}}
    for pol in policies or DEFAULT_POLICIES:
        res = {"teacher_forced": teacher_forced(eng.model, eng.tok, dialogues, pol)}
        if free:
            res["free_run"] = free_run(eng, eng.model, eng.tok, dialogues, pol, seed)
        out["policies"][pol.name] = res
        fr = res.get("free_run", {})
        log(f"{pol.name:24s} TF nll {res['teacher_forced']['true_reply_nll']:.3f} "
            f"ctx_gain {res['teacher_forced']['context_gain']:+.3f} | free: copy {fr.get('copy_prev_rate')} "
            f"loop {fr.get('loop_rate')} relevant {fr.get('relevant_frac')} gain {fr.get('relevance_gain')}")
    eng.reset()
    return out
