"""HCCE extensions to the Krishna Neural Brain (docs/HCCE_SPEC.md). Fills four parts of the spec that the
brain modules (krishna/brain/modules.py) did not cover:

  1. Context-dependent negatives for relevance training (spec 7, 10)
       PersonaChat ships 19 real distractor replies per turn (other dialogues). We add the HARDEST kind as
       well: replies from OTHER turns of the SAME dialogue (same speakers, same persona, same topic, wrong
       moment). The verifier is trained to rank the true reply above both kinds, plus in-batch replies:
           logits_i = s * [ cos(c_i, r_j)  for j in batch ] ++ [ cos(c_i, n_ik) for k in hard negatives ]
           L_rel    = CE(logits_i, i)
  2. Memory retrieval trained with positive and negative examples (spec 8)
       Memory items = the speaker's persona facts. Positive = the fact the gold reply actually draws on, by a
       DOCUMENTED weak label: unique maximum content-word overlap with the reply, >= 2 words (ties or weaker
       overlap -> no label, excluded). Negatives = the other persona facts + facts of other personas.
       A second dual encoder (BrainModules.mem_scorer) scores (context state h_c, fact); the context side
       never sees the persona or the reply, so it must infer relevance from the conversation alone.
       After training both scorers are Platt-calibrated on held-out dialogues (2 parameters each).
  3. Multi-criteria candidate scoring (spec 7)
       Relevance (verifier) + agreement with the model's own plan (act, length) + emotional fit, minus
       penalties for loops, repeating an earlier reply, parroting the user, artifacts, empty text and
       contradicting a stored fact. Every term is returned so the dashboard shows the real breakdown.
  4. Persistent cognitive state across turns (spec 2)
       Topic vector (EMA of h_c; cosine < threshold = topic shift), intent trace, emotion estimate (EMA of
       the emotion head: an uncertain inference, shown as probabilities), current goal (planned act),
       uncertainty (1 - verifier probability), retrieved memories with scores, and whether the latest
       message depends on earlier context ("yes", "why", "okay" ...). Updated once per turn.

Backbone weights are never changed here: the context and reply representations come from the frozen
language model, only the two small scorers are trained. Nothing writes into the language stream.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna.brain import labels as L
from krishna.config import RAW_DIR

PERSONACHAT = RAW_DIR / "friendly" / "mohammad1994__personachat" / "personachat_self_original.json"

_STOP = set("""a an the and or but if then so to of in on at for with from by as is are was were be been being am
i me my mine you your yours he him his she her it its we us our they them their this that these those what which
who whom how why when where do does did done have has had having not no yes can could will would should shall
may might must just very really too also there here all any some more most much many like get got go going
im i'm don't dont it's its that's thats oh well yeah ok okay lol haha hi hello hey um uh""".split())


def detok(s: str) -> str:
    """PersonaChat is lower-cased and space-tokenised ("i am fine , thanks ."): undo the spacing."""
    s = re.sub(r"\s+([.,!?;:%)])", r"\1", s)
    s = re.sub(r"([($])\s+", r"\1", s)
    s = re.sub(r"\s+(n't|'s|'m|'re|'ve|'ll|'d)\b", r"\1", s)
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z']+", text.lower()) if w not in _STOP and len(w) > 2}


def memory_label(facts: list[str], reply: str, min_overlap: int = 2) -> int | None:
    """Index of the fact the reply draws on (weak label), or None when no fact is clearly used."""
    rw = content_words(reply)
    ov = [len(content_words(f) & rw) for f in facts]
    if not ov:
        return None
    best = max(ov)
    if best < min_overlap or ov.count(best) > 1:
        return None
    return ov.index(best)


def history_messages(history: list[str]) -> list[dict]:
    """PersonaChat history alternates speakers and its LAST item is the partner's message (the user)."""
    n = len(history)
    return [{"role": "user" if (n - 1 - i) % 2 == 0 else "assistant", "content": detok(h)}
            for i, h in enumerate(history)]


def load_personachat(split: str = "train", path: Path | None = None, limit_dialogs: int | None = None,
                     seed: int = 0) -> list[dict]:
    """One example per reply turn: history, gold reply, 19 dataset distractors, same-dialogue wrong-turn
    replies, persona facts and the weak memory label."""
    p = Path(path or PERSONACHAT)
    if not p.exists():
        return []
    split = {"val": "valid", "dev": "valid"}.get(split, split)
    data = json.loads(p.read_text(encoding="utf-8")).get(split, [])
    if limit_dialogs:
        data = random.Random(seed).sample(data, min(limit_dialogs, len(data)))
    out = []
    for d_i, dlg in enumerate(data):
        persona = [detok(f) for f in dlg["personality"]]
        golds = [detok(u["candidates"][-1]) for u in dlg["utterances"]]
        for k, u in enumerate(dlg["utterances"]):
            if not u["history"]:
                continue
            gold = golds[k]
            out.append({"dialog": d_i, "persona": persona, "history": history_messages(u["history"][-6:]),
                        "reply": gold, "distractors": [detok(c) for c in u["candidates"][:-1]],
                        "wrong_turn": [g for j, g in enumerate(golds) if j != k and g != gold],
                        "memory": memory_label(persona, gold)})
    return out


# ====================================================================== encoding
def _ctx_batch(tok, examples: list[dict], seq: int, system: str | None):
    rows, bnd = [], []
    for ex in examples:
        ids, _ = tok.encode_chat(ex["history"], task="friendly", system=system, add_generation_prompt=True)
        ids = ids[-seq:]
        bnd.append(len(ids) - 1)                     # the <TASK> position after <ASSISTANT>: predicts the reply
        rows.append(ids + [tok.pad_id] * (seq - len(ids)))
    return torch.tensor(rows), torch.tensor(bnd)


def _text_ids(tok, texts: list[str], n: int) -> torch.Tensor:
    rows = []
    for t in texts:
        ids = [tok.bos_id] + tok.encode(t)[: n - 1]
        rows.append(ids + [tok.pad_id] * (n - len(ids)))
    return torch.tensor(rows)


@torch.no_grad()
def encode_contexts(model, tok, examples, device, seq: int = 256, system: str | None = None) -> torch.Tensor:
    x, bnd = _ctx_batch(tok, examples, seq, system)
    h_c, _, _ = model.understand(x.to(device), bnd.to(device))
    return h_c.float()


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], device, n: int = 48, chunk: int = 256) -> torch.Tensor:
    outs = []
    for s in range(0, len(texts), chunk):
        ids = _text_ids(tok, texts[s:s + chunk], n).to(device)
        outs.append(model.reply_representation(ids, tok.pad_id).float())
    return torch.cat(outs) if outs else torch.zeros(0, model.cfg.d_model, device=device)


def contrastive_with_negatives(scorer, h_c, r_pos, r_neg, neg_mask=None):
    """h_c (B,D), r_pos (B,D), r_neg (B,K,D) -> (loss, accuracy). Positives of other rows are extra negatives."""
    B, K, D = r_neg.shape
    c, e = scorer.embed(h_c, r_pos)
    _, en = scorer.embed(h_c, r_neg.reshape(B * K, D))
    en = en.view(B, K, -1)
    s = scorer.log_scale.exp()
    logits = torch.cat([s * c @ e.T, s * torch.einsum("bd,bkd->bk", c, en)], 1)
    if neg_mask is not None:
        logits[:, B:] = logits[:, B:].masked_fill(~neg_mask, float("-inf"))
    tgt = torch.arange(B, device=h_c.device)
    return F.cross_entropy(logits, tgt), (logits.argmax(-1) == tgt).float().mean()


def memory_loss(scorer, h_c, r_facts, labels, fact_mask):
    """h_c (B,D), r_facts (B,F,D), labels (B,) with -100 = unlabelled, fact_mask (B,F) -> (loss, acc, n)."""
    keep = labels >= 0
    if not bool(keep.any()):
        return None, None, 0
    h, rf, y, fm = h_c[keep], r_facts[keep], labels[keep], fact_mask[keep]
    B, Fn, D = rf.shape
    c, ef = scorer.embed(h, rf.reshape(B * Fn, D).contiguous())
    logits = scorer.log_scale.exp() * torch.einsum("bd,bfd->bf", c, ef.view(B, Fn, -1))
    logits = logits.masked_fill(~fm, float("-inf"))
    return F.cross_entropy(logits, y), (logits.argmax(-1) == y).float().mean(), int(B)


def build_batch(examples, rng: random.Random, n_neg: int = 7, n_wrong: int = 2, n_facts: int = 6,
                fact_pool: list[str] | None = None):
    """Texts for one batch: positives, hard negatives (wrong-turn first, then distractors), memory facts."""
    pos, negs, facts, labels = [], [], [], []
    for ex in examples:
        pos.append(ex["reply"])
        wt = rng.sample(ex["wrong_turn"], min(n_wrong, len(ex["wrong_turn"])))
        ds = rng.sample(ex["distractors"], min(n_neg - len(wt), len(ex["distractors"])))
        negs.append((wt + ds + [""] * n_neg)[:n_neg])
        f = list(ex["persona"])[:n_facts]
        lab = ex["memory"] if ex["memory"] is not None and ex["memory"] < len(f) else -100
        while fact_pool and len(f) < n_facts:                 # other personas' facts: further negatives
            cand = rng.choice(fact_pool)
            if cand not in f:
                f.append(cand)
        facts.append((f + [""] * n_facts)[:n_facts])
        labels.append(lab)
    return pos, negs, facts, labels


# ====================================================================== training
def _platt(scores: torch.Tensor, y: torch.Tensor, iters: int = 200) -> list[float]:
    """Fit sigmoid(a*s + b) to binary labels (logistic regression on one feature)."""
    a = torch.ones(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * scores + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    return [float(a), float(b)]


@torch.no_grad()
def calibrate(model, tok, examples, device, seq=256, system=None, n: int = 600, seed: int = 1) -> dict:
    """Platt scaling for the verifier (gold vs distractor/wrong-turn) and memory scorer (labelled fact vs
    the other facts), fitted on held-out examples."""
    rng = random.Random(seed)
    ex = rng.sample(examples, min(n, len(examples)))
    v_s, v_y, m_s, m_y = [], [], [], []
    for s in range(0, len(ex), 64):
        part = ex[s:s + 64]
        h = encode_contexts(model, tok, part, device, seq, system)
        for i, e in enumerate(part):
            neg = (e["wrong_turn"][:1] + e["distractors"][:1])
            r = encode_texts(model, tok, [e["reply"]] + neg, device)
            sc = model.brain.verifier.score(h[i:i + 1].expand(len(r), -1), r).cpu()
            v_s += sc.tolist()
            v_y += [1.0] + [0.0] * len(neg)
            if e["memory"] is not None:
                rf = encode_texts(model, tok, e["persona"], device)
                ms = model.brain.mem_scorer.score(h[i:i + 1].expand(len(rf), -1), rf).cpu()
                m_s += ms.tolist()
                m_y += [1.0 if j == e["memory"] else 0.0 for j in range(len(rf))]
    out = {}
    with torch.enable_grad():
        for name, s_, y_ in (("verifier", v_s, v_y), ("mem_scorer", m_s, m_y)):
            if len(set(y_)) == 2:
                ab = _platt(torch.tensor(s_), torch.tensor(y_))
                getattr(model.brain, name).calib.data = torch.tensor(ab, device=device)
                out[name] = ab
    return out


def train_hcce(model, tok, tc, device, out_dir: Path, log=print, n_neg: int = 7, w_mem: float = 1.0,
               limit_dialogs: int | None = None, train_examples=None, val_examples=None, system: str | None = None,
               eval_n: int = 300) -> dict:
    """Train the verifier with context-dependent hard negatives and the memory scorer (backbone frozen)."""
    from krishna import tracking
    from krishna.training.trainer import lr_at
    assert model.brain is not None, "needs a brain checkpoint (friendlm brain train) or --add-brain"
    tr = train_examples if train_examples is not None else load_personachat("train", limit_dialogs=limit_dialogs)
    va = val_examples if val_examples is not None else load_personachat("valid")
    if not tr or not va:
        raise FileNotFoundError(f"PersonaChat not found at {PERSONACHAT}")
    fact_pool = sorted({f for e in tr for f in e["persona"]})
    log(f"HCCE stage: {len(tr):,} train turns ({sum(e['memory'] is not None for e in tr):,} with a memory label), "
        f"{len(va):,} validation turns, {len(fact_pool):,} distinct persona facts")
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(("brain.verifier.", "brain.mem_scorer.")))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc.lr, betas=(0.9, 0.95), weight_decay=0.0)
    run = tracking.start_run("hcce", model.cfg.name, {"steps": tc.max_steps, "batch": tc.batch_size, "n_neg": n_neg,
                                                      "w_mem": w_mem, "lr": tc.lr})
    rng = random.Random(tc.seed)
    seq = tc.seq_len
    best, step, t0, status, hist = -1.0, 0, time.time(), "finished", {}
    model.eval()                                              # frozen backbone: no dropout noise in features
    try:
        while step < tc.max_steps:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc)
            batch = rng.sample(tr, min(tc.batch_size, len(tr)))
            pos, negs, facts, labels = build_batch(batch, rng, n_neg, fact_pool=fact_pool)
            h = encode_contexts(model, tok, batch, device, seq, system)
            rp = encode_texts(model, tok, pos, device)
            flat_n = [t for row in negs for t in row]
            rn = encode_texts(model, tok, flat_n, device).view(len(batch), n_neg, -1)
            nmask = torch.tensor([[bool(t) for t in row] for row in negs], device=device)
            flat_f = [t for row in facts for t in row]
            rf = encode_texts(model, tok, flat_f, device).view(len(batch), len(facts[0]), -1)
            fmask = torch.tensor([[bool(t) for t in row] for row in facts], device=device)
            with torch.enable_grad():
                l_rel, acc_rel = contrastive_with_negatives(model.brain.verifier, h, rp, rn, nmask)
                l_mem, acc_mem, n_mem = memory_loss(model.brain.mem_scorer, h, rf,
                                                    torch.tensor(labels, device=device), fmask)
                loss = l_rel + (w_mem * l_mem if l_mem is not None else 0.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
                opt.step()
            step += 1
            comps = {"rel_loss": float(l_rel), "rel_acc": float(acc_rel)}
            if l_mem is not None:
                comps.update(mem_loss=float(l_mem), mem_acc=float(acc_mem))
            if step % 10 == 0:
                tracking.log_metrics(run, step, **comps)
            if step % 50 == 0:
                log(f"hcce step {step}/{tc.max_steps}  " + "  ".join(f"{k} {v:.3f}" for k, v in comps.items())
                    + f"  {(time.time() - t0) / step:.2f}s/step")
            if step % tc.eval_every == 0 or step == tc.max_steps:
                v = evaluate_hcce(model, tok, device, va, n=eval_n, seq=seq, system=system)
                tracking.log_metrics(run, step, **{f"val_{k}": x for k, x in v.items() if isinstance(x, (int, float))})
                log("  val: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items() if isinstance(x, float)))
                score = v["hits1"] + v.get("mem_recall1", 0.0)
                if score > best:
                    best, hist = score, v
                    _mark_trained(model)
                    model.save(Path(out_dir) / "best.pt", {"stage": "hcce", "step": step, "val": v})
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        tracking.finish_run(run, status)
    bp = Path(out_dir) / "best.pt"
    if bp.exists():                                            # calibrate the BEST weights, then re-save
        sd = torch.load(bp, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"])
        cal = calibrate(model, tok, va, device, seq, system)
        log(f"Platt calibration (held-out dialogues): {cal}")
        _mark_trained(model)
        model.save(bp, {**sd.get("extra", {}), "calibration": cal})
    return {"best": hist, "steps": step}


def _mark_trained(model):
    for name in ("verifier", "mem_scorer"):
        getattr(model.brain, name).trained.fill_(1)


# ====================================================================== evaluation
@torch.no_grad()
def evaluate_hcce(model, tok, device, examples, n: int = 500, seq: int = 256, system: str | None = None,
                  seed: int = 0) -> dict:
    """Measured on held-out PersonaChat dialogues:
        hits1 / mrr      gold reply ranked among itself + the 19 dataset distractors (chance 0.05)
        wrong_turn_acc   gold scored above EVERY other reply of the same dialogue (context dependence)
        mem_recall1      the labelled persona fact ranked first among the persona's facts
        mem_lexical1     same task, lexical baseline: content-word overlap with the conversation so far
        mem_chance       mean 1/len(persona)"""
    model.eval()
    rng = random.Random(seed)
    ex = rng.sample(examples, min(n, len(examples)))
    hits = rr = wt_ok = wt_n = 0
    m_ok = m_lex = m_n = 0
    chance = 0.0
    for s in range(0, len(ex), 32):
        part = ex[s:s + 32]
        h = encode_contexts(model, tok, part, device, seq, system)
        for i, e in enumerate(part):
            cands = [e["reply"]] + e["distractors"]
            r = encode_texts(model, tok, cands, device)
            sc = model.brain.verifier.score(h[i:i + 1].expand(len(r), -1), r)
            rank = int((sc > sc[0]).sum()) + 1
            hits += rank == 1
            rr += 1.0 / rank
            if e["wrong_turn"]:
                rw = encode_texts(model, tok, e["wrong_turn"], device)
                sw = model.brain.verifier.score(h[i:i + 1].expand(len(rw), -1), rw)
                wt_ok += bool((sw < sc[0]).all())
                wt_n += 1
            if e["memory"] is not None:
                rf = encode_texts(model, tok, e["persona"], device)
                ms = model.brain.mem_scorer.score(h[i:i + 1].expand(len(rf), -1), rf)
                m_ok += int(ms.argmax()) == e["memory"]
                ctx = content_words(" ".join(m["content"] for m in e["history"]))
                lex = [len(content_words(f) & ctx) + 1e-3 * rng.random() for f in e["persona"]]
                m_lex += lex.index(max(lex)) == e["memory"]
                chance += 1.0 / len(e["persona"])
                m_n += 1
    N = max(1, len(ex))
    out = {"n": len(ex), "hits1": hits / N, "mrr": rr / N, "hits1_chance": 1 / 20,
           "wrong_turn_acc": wt_ok / max(1, wt_n)}
    if m_n:
        out.update(mem_n=m_n, mem_recall1=m_ok / m_n, mem_lexical1=m_lex / m_n, mem_chance=chance / m_n)
    return out


# ====================================================================== candidate scoring (spec 7)
NEGATIVE_EMOTIONS = ("sadness", "anger", "frustration", "fear", "confusion")
SUPPORTIVE_ACTS = ("empathy", "suggestion", "question", "clarification", "inform")
_ARTIFACT = re.compile(r"_comma_|\bnumber\d\b|�|<(?:USER|ASSISTANT|SYSTEM|END_TURN|EOS|BOS|PAD)>")
_NAME_FACT = re.compile(r"\b(?:my name is|call me|name:)\s*([\w'-]+)", re.I)
_NAME_CLAIM = re.compile(r"\byour name is\s+([\w'-]+)", re.I)


@dataclass
class ScoreWeights:
    relevance: float = 1.0         # verifier probability (context -> reply)
    plan_act: float = 0.15         # P_planner(act the candidate actually performs)
    plan_length: float = 0.10      # P_planner(length bucket of the candidate)
    emotion: float = 0.15          # supportive act when the user's message likely carries a negative emotion
    loop: float = 0.5              # repeated n-grams inside the candidate
    history_repeat: float = 0.6    # near-copy of an earlier assistant reply
    echo: float = 0.4              # parrots the user's message
    artifact: float = 1.0          # placeholders / special tokens / replacement characters
    memory_conflict: float = 0.8   # contradicts a stored fact (only the user's name is checked)
    empty: float = 1.0


def _jaccard(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(1, len(x | y))


def score_candidate(text: str, relevance: float, probs: dict, history: list[dict] | None = None,
                    memory_texts: list[str] | None = None, w: ScoreWeights | None = None) -> dict:
    """probs: the model's own distributions for this turn (`act`, `length`, `emotion`; 1-D tensors or lists).
    Returns {"score": float, "terms": {criterion: signed contribution}}."""
    from krishna.grounding import repetition_score
    w = w or ScoreWeights()
    history = history or []
    t = text.strip()
    terms: dict[str, float] = {"relevance": w.relevance * relevance}
    if not t:
        terms["empty"] = -w.empty
        return {"score": round(sum(terms.values()), 4), "terms": {k: round(v, 4) for k, v in terms.items()}}

    def p(name, i):
        v = probs.get(name)
        return float(v[i]) if v is not None else 0.0

    act = L.dialogue_act(t)
    terms["plan_act"] = w.plan_act * p("act", L.ACTS.index(act))
    terms["plan_length"] = w.plan_length * p("length", L.LENGTHS.index(L.length_bucket(t)))
    if probs.get("emotion") is not None:
        p_neg = sum(p("emotion", L.EMOTIONS.index(e)) for e in NEGATIVE_EMOTIONS)
        fit = 1.0 if act in SUPPORTIVE_ACTS else (-1.0 if act in ("greeting", "farewell", "thanks") else 0.0)
        terms["emotion"] = w.emotion * p_neg * fit
    rep = repetition_score(t)
    if rep > 0.3:
        terms["loop"] = -w.loop * rep
    prev = [m["content"] for m in history if m["role"] == "assistant"][-6:]
    if prev and max(_jaccard(t, x) for x in prev) >= 0.8:
        terms["history_repeat"] = -w.history_repeat
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    if last_user and len(t.split()) > 2 and _jaccard(t, last_user) >= 0.8:
        terms["echo"] = -w.echo
    if _ARTIFACT.search(t):
        terms["artifact"] = -w.artifact
    names = [m.group(1).lower() for f in (memory_texts or []) for m in [_NAME_FACT.search(f)] if m]
    claim = _NAME_CLAIM.search(t)
    if names and claim and claim.group(1).lower() not in names:
        terms["memory_conflict"] = -w.memory_conflict
    return {"score": round(sum(terms.values()), 4), "act": act, "terms": {k: round(v, 4) for k, v in terms.items()}}


# ====================================================================== cognitive state (spec 2)
_ANAPHOR = set("""yes no yeah yep nope nah ok okay sure why who what when where how which that it this those
these he she they him her them really and but so then also too same right true""".split())


def depends_on_context(text: str, has_history: bool) -> bool:
    """A message whose meaning needs the earlier conversation: very short, or opening with an answer word /
    question word / pronoun ("yes", "why?", "who is he", "that one"). Only meaningful when there IS history."""
    if not has_history:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return True
    return len(words) <= 2 or (words[0] in _ANAPHOR and len(words) <= 6)


@dataclass
class CognitiveState:
    """Structured state carried across turns. Every field is derived from measured model outputs or from the
    conversation itself; it is not a narrative of "thoughts"."""
    turn: int = 0
    topic_turns: int = 0
    topic_shift: bool = False
    topic_similarity: float | None = None
    intent_trace: list = field(default_factory=list)
    emotion: dict = field(default_factory=dict)          # EMA of the emotion head (an uncertain estimate)
    goal: str = ""
    uncertainty: float = 1.0
    context_dependent: bool = False
    memories: list = field(default_factory=list)          # [(text, score)] used this turn
    ema: float = 0.5
    shift_threshold: float = 0.5
    _topic: torch.Tensor | None = field(default=None, repr=False)

    def observe_message(self, text: str, has_history: bool) -> None:
        self.context_dependent = depends_on_context(text, has_history)

    def update(self, h_c: torch.Tensor | None, cognition: dict, memories: list | None = None) -> None:
        self.turn += 1
        if h_c is not None:
            v = F.normalize(h_c.detach().float().flatten().cpu(), dim=0)
            if self._topic is None:
                self.topic_similarity, self.topic_shift, self.topic_turns = None, False, 1
                self._topic = v
            else:
                sim = float(torch.dot(F.normalize(self._topic, dim=0), v))
                self.topic_similarity = round(sim, 3)
                # a context-dependent message ("why?") continues the topic by definition
                self.topic_shift = sim < self.shift_threshold and not self.context_dependent
                if self.topic_shift:
                    self._topic, self.topic_turns = v, 1
                else:
                    self._topic = (1 - self.ema) * self._topic + self.ema * v
                    self.topic_turns += 1
        if cognition.get("intent"):
            self.intent_trace = (self.intent_trace + [cognition["intent"][0][0]])[-5:]
        if cognition.get("emotion_probs"):
            new = cognition["emotion_probs"]
            old = self.emotion or new
            self.emotion = {k: round((1 - self.ema) * old.get(k, 0.0) + self.ema * new[k], 3) for k in new}
        self.goal = cognition.get("planned_act", self.goal)
        if cognition.get("verifier_prob") is not None:
            self.uncertainty = round(1.0 - float(cognition["verifier_prob"]), 3)
        self.memories = list(memories or [])

    def snapshot(self) -> dict:
        top_emo = sorted(self.emotion.items(), key=lambda kv: -kv[1])[:2]
        return {"turn": self.turn, "topic_turns": self.topic_turns, "topic_shift": self.topic_shift,
                "topic_similarity": self.topic_similarity, "intent_trace": list(self.intent_trace),
                "emotion_estimate": top_emo, "goal": self.goal, "uncertainty": self.uncertainty,
                "context_dependent": self.context_dependent, "memories": self.memories}


# ====================================================================== neural memory selection (spec 8)
@torch.no_grad()
def select_memories(model, tok, prompt_ids: list[int], texts: list[str], threshold: float = 0.5, k: int = 3,
                    task_id: int | None = None) -> list[tuple[str, float]] | None:
    """Rank stored memories by the TRAINED memory scorer given the conversation (prompt without memories).
    Returns [(text, calibrated probability)] above threshold, best first - or None when the scorer has not
    been trained (callers then keep their lexical retrieval)."""
    brain = getattr(model, "brain", None)
    if brain is None or not texts or not bool(brain.mem_scorer.trained):
        return None
    dev = next(model.parameters()).device
    ids = prompt_ids[-model.cfg.max_seq_len:]
    x = torch.tensor(ids, device=dev)[None]
    tid = torch.tensor([task_id], device=dev) if task_id is not None else None
    h_c, _, _ = model.understand(x, torch.tensor([len(ids) - 1], device=dev), tid)
    r = encode_texts(model, tok, texts, dev)
    pr = brain.mem_scorer.prob(h_c.float().expand(len(r), -1), r).tolist()
    ranked = sorted(zip(texts, pr), key=lambda t: -t[1])
    return [(t, round(p, 3)) for t, p in ranked if p >= threshold][:k]
