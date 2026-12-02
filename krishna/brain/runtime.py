"""Brain runtime: understand -> metacognitive decision -> plan -> generate candidates -> verify -> select.

Every value in the returned `cognition` dict is a MEASURED model output (probabilities, routing weights,
halting depth, verifier scores, latencies). Nothing is a hand-written description of "thinking".

Metacognitive controller (KNB 6 / HCCE 7), bounded and explicit:
  * candidates      1 / 2 / 3 for predicted complexity simple / moderate / complex (bounded budget)
  * clarification   if P(clarify) > clarify_threshold, the PLAN is set to act=clarification and the model
                    itself writes the clarifying question (no hard-coded text)
  * selection       multi-criteria score (krishna.brain.hcce.score_candidate): verifier relevance + agreement
                    with the model's own plan + emotional fit - loops / repeats / parroting / artifacts /
                    contradicted facts; the per-criterion terms of every candidate are returned
  * context         a message that depends on earlier turns ("yes", "why?") gets one extra candidate (bounded)
  * confidence      verifier probability of the chosen reply; below abstain_threshold the engine's
                    existing grounding / abstention path takes over (KrishnaEngine)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from krishna.brain import labels as L
from krishna.config import TASK_TO_TOKEN


@dataclass
class MetaPolicy:
    candidates: tuple[int, int, int] = (1, 2, 3)       # by complexity: simple, moderate, complex
    clarify_threshold: float = 0.6
    abstain_threshold: float = 0.15
    min_reply_words: int = 1


@dataclass
class BrainTurn:
    text: str
    confidence: float
    cognition: dict = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)
    h_c: torch.Tensor | None = None                     # understanding state (for the cross-turn CognitiveState)


def _top(probs: torch.Tensor, names: list[str], k: int = 3) -> list[tuple[str, float]]:
    v, i = torch.topk(probs, min(k, len(names)))
    return [(names[j], round(float(p), 3)) for p, j in zip(v.tolist(), i.tolist())]


class BrainRuntime:
    def __init__(self, model, tok, policy: MetaPolicy | None = None, weights=None):
        assert model.brain is not None
        self.model, self.tok, self.policy = model, tok, policy or MetaPolicy()
        self.weights = weights                               # hcce.ScoreWeights (None = defaults)
        S = tok.special
        self.assistant = S["<ASSISTANT>"]
        self.task_tok = {S[t] for t in TASK_TO_TOKEN.values()}
        self.dev = next(model.parameters()).device

    @torch.no_grad()
    def respond(self, prompt_ids: list[int], task: str, g, task_id: int | None = None, mem_state=None,
                banned: set[int] | None = None, on_token=None, history: list[dict] | None = None, state=None,
                memory_texts: list[str] | None = None) -> BrainTurn:
        """history / state / memory_texts are optional (HCCE): earlier messages for repeat checks, the
        cross-turn CognitiveState (read only here; the caller updates it once per turn) and stored facts."""
        from krishna.brain.hcce import score_candidate
        from krishna.inference.generate import GenConfig, generate
        t0 = time.perf_counter()
        m, tok = self.model, self.tok
        m.eval()
        ids = prompt_ids[-(m.cfg.max_seq_len - g.max_new_tokens):]
        x = torch.tensor(ids, device=self.dev)[None]
        tid = torch.tensor([task_id], device=self.dev) if task_id is not None else None
        bnd = m.reply_boundary(x, self.assistant, self.task_tok)
        h_c, logits, o1 = m.understand(x, bnd, tid, mem_state)
        P = {k: torch.softmax(v.float(), -1)[0] for k, v in logits.items()}
        complexity = L.COMPLEXITY[int(P["complexity"].argmax())]
        n_cand = self.policy.candidates[L.COMPLEXITY.index(complexity)]
        if state is not None and state.context_dependent:
            n_cand = min(max(self.policy.candidates), n_cand + 1)
        clarify = float(P["clarify"][1]) > self.policy.clarify_threshold
        gold = None
        if clarify:                                              # plan a clarifying question; the model writes it
            gold = {"act": torch.tensor([L.ACTS.index("clarification")], device=self.dev)}
        cond = m.make_cond(h_c, logits, bnd, mem_state, gold=gold)
        t_understand = time.perf_counter() - t0
        stop = {tok.end_turn_id, tok.eos_id}
        cands = []
        for c in range(n_cand):
            gc = g if c == 0 else GenConfig(**{**g.__dict__, "seed": 7000 + c, "temperature": max(g.temperature, 0.7)})
            stream = on_token if (c == 0 and n_cand == 1) else None
            new, st = generate(m, ids, stop, gc, task_id, mem_state, stream, banned, cond=cond)
            text = tok.decode(new).strip()
            rep_ids = torch.tensor([[tok.bos_id] + tok.encode(text)[:63]], device=self.dev)
            prob = float(m.brain.verifier.prob(h_c, m.reply_representation(rep_ids, tok.pad_id))) if text else 0.0
            sc = score_candidate(text if len(text.split()) >= self.policy.min_reply_words else "", prob, P,
                                 history, memory_texts, self.weights)
            cands.append({"text": text, "verifier_prob": round(prob, 4), "score": sc["score"], "terms": sc["terms"],
                          "act": sc.get("act"), "tokens": st["tokens"], "reason_depth": st.get("reason_depth"),
                          "latency_ms": round(st["total_s"] * 1000, 1)})
        best = max(cands, key=lambda c: c["score"])
        anc = o1.get("ancf", {})
        cognition = {
            "intent": _top(P["intent"], L.INTENTS), "emotion": _top(P["emotion"], L.EMOTIONS, 2),
            "emotion_probs": {e: round(float(v), 4) for e, v in zip(L.EMOTIONS, P["emotion"].tolist())},
            "score": best["score"], "score_terms": best["terms"],
            "planned_act": "clarification" if clarify else L.ACTS[int(P["act"].argmax())],
            "act_probs": _top(P["act"], L.ACTS), "length": L.LENGTHS[int(P["length"].argmax())],
            "follow_up_prob": round(float(P["follow_up"][1]), 3), "clarify_prob": round(float(P["clarify"][1]), 3),
            "complexity": complexity, "candidates": n_cand,
            "ancf": dict(zip(anc.get("names", []), [round(a, 3) for a in anc.get("alpha_mean", [])])),
            "workspace_gate": round(m.brain.workspace.gate(), 4),
            "memory_gate": round(m.memory.gate_value(), 4) if hasattr(m.memory, "gate_value") else None,
            "reasoner_gate": round(m.reasoner.gate(), 4) if m.reasoner is not None else None,
            "reason_depth": best["reason_depth"], "verifier_prob": best["verifier_prob"],
            "decision": "clarify" if clarify else ("low_confidence" if best["verifier_prob"] < self.policy.abstain_threshold
                                                    else "answer"),
            "understand_ms": round(t_understand * 1000, 1), "total_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if self.dev.type == "cuda":
            cognition["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        return BrainTurn(best["text"], best["verifier_prob"], cognition, cands, h_c[0].detach().float().cpu())
