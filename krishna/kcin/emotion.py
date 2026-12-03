"""KCIN section 11: emotional and social intelligence on the ONE shared FriendLM backbone.

What this module is (status as of writing - be precise about it):
    IMPLEMENTED + UNIT-TESTED on tiny CPU models (tests/test_kcin_emotion.py).
    NOT YET TRAINED at a real size and NOT VALIDATED: no number in this docstring is a measured result. Run
    `train_emotion(...)` then `evaluate_emotion(...)` and read the report they write.

Architecture (everything reads the backbone's hidden states, so every loss reaches the shared Transformer):

    turn pooling   For each turn span (<USER>...<END_TURN> / <ASSISTANT><TASK>...<END_TURN>) of a conversation,
                   learned attention pooling over the backbone's final hidden states -> one vector per turn.
                   The backbone is causal, so turn i's vector depends only on tokens up to the end of turn i.
    recurrent      GRU over the per-turn vectors (+ speaker embedding): s_i = GRU(x_i, s_{i-1}). Later turns carry
    state          the emotion of earlier ones ("I failed" ... "anyway, what's for dinner?"). A `reset_history`
                   switch runs every turn from s_0 = 0, which is the ablation used to measure the history gain.
    heads          on z_i = MLP([x_i ; s_i]):
                     fine      28 GoEmotions labels, multi-label sigmoid, BCE (mixed emotions = several labels on)
                     coarse    8 HCCE classes (krishna.brain.labels.EMOTIONS, includes "neutral"), softmax with
                               SOFT targets = rater-vote distribution (uncertain/mixed items are not forced one-hot)
                     intensity [0,1]: fraction of GoEmotions raters who perceived ANY non-neutral emotion (a
                               rater-agreement proxy for emotional salience, not a self-reported intensity)
                     vad       valence/arousal/dominance in [-1,1], regression to lexicon-derived targets (VAD_LEXICON)
                     intent    social intent, multi-label: question/request/venting/greeting/
                               sharing_good_news/sharing_bad_news. WEAK labels (social_intent(): regex + DailyDialog
                               dialogue acts + emotion label) - documented labelling functions, not human labels.
    sarcasm/irony  OMITTED: no sarcasm- or irony-labelled data exists under datasets/raw (checked: emotion/ holds
                   GoEmotions only; friendly/ has no sarcasm annotations). A head with no labels would be a
                   placeholder, so there is none.
    neutral path   Factual prompts (user turns of chat_information/math/code with no emotion words) are trained
                   as coarse=neutral, fine=neutral only, intensity 0. The conditioning is gated by
                   (1 - P(neutral)), so a factual prompt injects ~nothing into the language stream.
    conditioning   delta = tanh(alpha) * (1 - P_neutral) * MLP([s_u ; P_coarse ; vad ; intensity]) is added to the
                   backbone's final (normed) hidden state at reply positions only (>= the reply boundary), right
                   before the tied LM head. s_u is the recurrent state at the LAST USER TURN before the reply, so
                   the reply tokens never leak into it (causal). alpha = 0 at init: the language model is
                   bit-identical until training moves it. krishna.brain CognitiveHeads/ResponsePlanner condition
                   via a single boundary state and a softmax over 8 classes from single-label CE; this module
                   reuses its label space (labels.EMOTIONS, GOEMO_28, GOEMO_TO_8, _GREET) and adds the
                   multi-label/VAD/recurrent/gated parts it lacks.
    uncertainty    normalised entropy of the coarse distribution, max-prob confidence after post-hoc temperature
                   scaling (fitted on the dev split), per-label sigmoid probabilities; `uncertain=True` when
                   confidence < 0.5. ECE is reported before and after temperature scaling.

Training (train_emotion): the WHOLE model is fine-tuned jointly: L = L_LM(reply | emotion-conditioned) +
w_emo * L_emotion, with L_LM on chat_friendly SFT records to avoid forgetting. Emotion batches mix GoEmotions
(single turn, rater votes), DailyDialog (multi-turn, per-utterance emotion + act labels; trains the GRU) and
factual prompts (neutral path). Init from checkpoints/<size>_sft/best.pt, write checkpoints/<size>_emotion/
{best.pt, emotion.pt} only when the dev gate passes; the init checkpoint is never written.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import math
import random
import re
import time
import tokenize
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.brain import labels as L
from krishna.model.transformer import RMSNorm

FINE = L.GOEMO_28                                  # 28 GoEmotions labels (neutral last)
COARSE = L.EMOTIONS                                # 8 HCCE classes, index 0 = neutral
NEUTRAL_FINE, NEUTRAL_COARSE = FINE.index("neutral"), COARSE.index("neutral")
FINE_TO_COARSE = [COARSE.index(L.GOEMO_TO_8[f]) for f in FINE]
SOCIAL_INTENTS = ["question", "request", "venting", "greeting", "sharing_good_news", "sharing_bad_news"]
DD_EMOTIONS = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]   # DailyDialog ids 0..6
DD_ACTS = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}
ROLE = {"user": 0, "assistant": 1}

# Valence / Arousal / Dominance per GoEmotions label, on a 0..1 scale, converted to [-1, 1] below.
# APPROXIMATION: hand-transcribed values in the spirit of the NRC VAD Lexicon (Mohammad, 2018, ACL) entries for
# the label words themselves. They are NOT exact lexicon lookups and were not re-checked against the lexicon
# file (not present in this repo). They are weak regression targets: "vad" predictions mean "VAD of the
# emotion words a rater would use", not measured affect.
_VAD01 = {
    "admiration": (.87, .50, .68), "amusement": (.88, .65, .58), "anger": (.17, .87, .60),
    "annoyance": (.20, .70, .45), "approval": (.85, .40, .70), "caring": (.85, .40, .60),
    "confusion": (.25, .60, .30), "curiosity": (.70, .65, .55), "desire": (.80, .80, .65),
    "disappointment": (.12, .45, .30), "disapproval": (.20, .55, .50), "disgust": (.05, .70, .45),
    "embarrassment": (.20, .65, .25), "excitement": (.90, .93, .70), "fear": (.07, .85, .25),
    "gratitude": (.90, .40, .60), "grief": (.05, .60, .25), "joy": (.98, .82, .80), "love": (1.0, .52, .70),
    "nervousness": (.20, .80, .25), "optimism": (.90, .55, .75), "pride": (.85, .65, .85),
    "realization": (.60, .50, .60), "relief": (.85, .25, .60), "remorse": (.10, .45, .25),
    "sadness": (.05, .30, .20), "surprise": (.75, .85, .50), "neutral": (.50, .25, .50),
}
VAD_LEXICON = torch.tensor([[2 * v - 1 for v in _VAD01[f]] for f in FINE])          # (28, 3) in [-1, 1]


# ====================================================================== weak labelling functions
_Q_START = re.compile(r"^\W*(what|why|how|when|where|who|whom|which|whose|is|are|am|do|does|did|can|could|would|"
                      r"will|should|shall|may|have|has)\b", re.I)
_REQUEST = re.compile(r"\b(please|pls|can you|could you|would you|will you|help me|i need you to|i want you to|"
                      r"let me know|tell me|show me|give me|teach me|remind me)\b|^\W*(write|make|find|list|"
                      r"describe|explain|calculate|compute|summari[sz]e|translate|give|tell|show|create|"
                      r"generate|solve|recommend|suggest)\b", re.I)
_VENT = re.compile(r"\b(i'?m so (tired|sick|done|fed up|over)|i can'?t (stand|take|deal)|i hate|ugh+|so annoying|"
                   r"fed up|sick of|tired of|frustrat\w*|stressed( out)?|i'?m (so |really |just )?(angry|upset|"
                   r"annoyed|exhausted|depressed|miserable|lonely|overwhelmed|pissed)|why does this always|"
                   r"nothing ever goes|worst day)\b", re.I)
_GOOD = re.compile(r"\b(got (the|a|my) (new )?(job|promotion|raise|offer)|got (promoted|accepted|engaged|married|"
                   r"hired|in)|i passed|we passed|passed (my|the)|i won|we won|graduated|i'?m (engaged|pregnant)|"
                   r"accepted (into|to|at)|new job|good news|finally (did|finished|got|made)|bought (a|my|our) "
                   r"(new |first )?(house|home|car)|had a baby|it'?s a (boy|girl))\b", re.I)
_BAD = re.compile(r"\b(died|passed away|lost my|got fired|was fired|laid off|i failed|failed (my|the)|broke up|"
                  r"dumped|diagnosed|cancer|accident|divorce|bad news|in the hospital|evicted|miscarriage|"
                  r"funeral|got robbed|was robbed)\b", re.I)
_FIRST = re.compile(r"\b(i|i'm|i've|i'd|me|my|we|our|us)\b", re.I)
_EMO_WORDS = re.compile(r"\b(sad|happy|angry|upset|love|hate|scared|afraid|worried|anxious|excited|depressed|"
                        r"lonely|cry|crying|feel|feeling|felt|sorry|glad|annoyed|frustrat\w*|stress\w*|miss|"
                        r"hurt|afraid|nervous|thank|thanks|wow|omg|lol|ugh|congrat\w*|died|grief|proud|"
                        r"embarrass\w*|disappoint\w*)\b", re.I)


def social_intent(text: str, coarse: str | None = None, act: str | None = None) -> list[int]:
    """Multi-hot over SOCIAL_INTENTS. Weak labelling function (documented rules, first-person cues):
       question   '?' or interrogative opening, or DailyDialog act 'question'
       request    politeness/imperative request patterns, or DailyDialog act 'directive'
       venting    venting phrases, or (negative coarse emotion + first person + not a question)
       greeting   krishna.brain.labels._GREET on a short message
       good/bad   first-person + positive / negative life-event patterns"""
    t = text.strip()
    first = bool(_FIRST.search(t))
    q = "?" in t or bool(_Q_START.search(t) and len(t.split()) <= 25) or act == "question"
    out = {
        "question": q,
        "request": bool(_REQUEST.search(t)) or act == "directive",
        "venting": bool(_VENT.search(t)) or (coarse in ("anger", "frustration", "sadness") and first and "?" not in t),
        "greeting": bool(L._GREET.search(t)) and len(t.split()) <= 12,
        "sharing_good_news": first and bool(_GOOD.search(t)) and not _BAD.search(t),
        "sharing_bad_news": first and bool(_BAD.search(t)),
    }
    return [int(out[k]) for k in SOCIAL_INTENTS]


def is_factual_prompt(text: str) -> bool:
    """Weak neutral label: a task prompt with no emotion vocabulary (used for the neutral path)."""
    return bool(text.strip()) and len(text) <= 600 and not _EMO_WORDS.search(text)


def vad_of(weights: list[float]) -> list[float]:
    w = torch.tensor(weights, dtype=torch.float)
    if float(w.sum()) <= 0:
        return VAD_LEXICON[NEUTRAL_FINE].tolist()
    return (w / w.sum() @ VAD_LEXICON).tolist()


def _label(fine=None, fine_mask=None, coarse=None, intensity=None, vad=None, intent=None) -> dict:
    """One turn's targets; None = unsupervised for that head."""
    return {"fine": fine, "fine_mask": fine_mask if fine_mask is not None else ([1.0] * 28 if fine else None),
            "coarse": coarse, "intensity": intensity, "vad": vad, "intent": intent}


def neutral_label(text: str) -> dict:
    fine = [0.0] * 28
    fine[NEUTRAL_FINE] = 1.0
    coarse = [0.0] * 8
    coarse[NEUTRAL_COARSE] = 1.0
    return _label(fine, None, coarse, 0.0, VAD_LEXICON[NEUTRAL_FINE].tolist(), social_intent(text, "neutral"))


# ====================================================================== data
def _goemo_root(raw_dir: Path | None) -> Path:
    from krishna.config import RAW_DIR
    return (raw_dir or RAW_DIR) / "emotion"


@lru_cache(maxsize=4)
def rater_votes(raw_dir: str | None = None) -> dict[str, tuple[int, tuple[int, ...]]]:
    """id -> (n_raters, votes per FINE label) from the per-rater GoEmotions release (raters who flagged the
    example as very unclear are skipped). Empty dict if the per-rater files are absent."""
    root = _goemo_root(Path(raw_dir) if raw_dir else None)
    files = [root / "shivamb__go-emotions-google-emotions-dataset" / "go_emotions_dataset.csv"]
    if not files[0].exists():
        files = sorted((root / "debarshichanda__goemotions" / "data" / "full_dataset").glob("goemotions_*.csv"))
    votes: dict[str, list] = {}
    for f in files:
        if not f.exists():
            continue
        with open(f, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("example_very_unclear", "")).strip().lower() in ("true", "1"):
                    continue
                v = votes.setdefault(row["id"], [0, [0] * 28])
                v[0] += 1
                for k, name in enumerate(FINE):
                    if str(row.get(name, "0")).strip() == "1":
                        v[1][k] += 1
    return {i: (n, tuple(c)) for i, (n, c) in votes.items()}


def goemotion_label(text: str, gold: list[int], votes: tuple[int, tuple[int, ...]] | None) -> dict:
    fine = [0.0] * 28
    for g in gold:
        fine[g] = 1.0
    if votes and votes[0] > 0:
        frac = [c / votes[0] for c in votes[1]]
        intensity = max(0.0, min(1.0, 1.0 - frac[NEUTRAL_FINE])) if sum(frac) > 0 else 0.0
        w = frac
    else:
        frac = fine
        intensity = 0.0 if gold == [NEUTRAL_FINE] else 1.0
        w = fine
    coarse = [0.0] * 8
    for k, f in enumerate(frac):
        coarse[FINE_TO_COARSE[k]] += f
    s = sum(coarse)
    coarse = [c / s for c in coarse] if s > 0 else [float(i == NEUTRAL_COARSE) for i in range(8)]
    top = COARSE[max(range(8), key=lambda i: coarse[i])]
    return _label(fine, None, coarse, intensity, vad_of(w), social_intent(text, top))


def load_goemotions(split: str = "train", raw_dir: Path | None = None, limit: int | None = None,
                    seed: int = 0) -> list[dict]:
    """Official GoEmotions split (train/dev/test tsv) with hard 28-label gold + rater-vote soft targets."""
    split = {"val": "dev"}.get(split, split)
    p = _goemo_root(raw_dir) / "debarshichanda__goemotions" / "data" / f"{split}.tsv"
    if not p.exists():
        return []
    votes = rater_votes(str(raw_dir) if raw_dir else None)
    out = []
    with open(p, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 2 or not row[1]:
                continue
            gold = sorted({int(x) for x in row[1].split(",")})
            rid = row[2] if len(row) > 2 else ""
            out.append({"source": "goemotions", "messages": [{"role": "user", "content": row[0]}],
                        "turn_labels": {0: goemotion_label(row[0], gold, votes.get(rid))}, "gold28": gold})
    if limit:
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out


def _parse_np_strlist(s: str) -> list[str]:
    """DailyDialog (Kaggle export) stores turns as a numpy repr: ['a' 'b'\n "c"] (no commas). Python's tokenizer
    yields one STRING token per turn (ast.literal_eval on the whole thing would concatenate them)."""
    out = []
    try:
        for tk in tokenize.generate_tokens(io.StringIO(s).readline):
            if tk.type == tokenize.STRING:
                out.append(ast.literal_eval(tk.string).strip())
    except (tokenize.TokenError, SyntaxError, ValueError, IndentationError):
        return []
    return out


def load_dailydialog(split: str = "train", raw_dir: Path | None = None, limit: int | None = None,
                     seed: int = 0) -> list[dict]:
    """Multi-turn DailyDialog with per-utterance emotion (7 classes) and dialogue act labels. Speakers are mapped
    to alternating user/assistant roles. The 28-label BCE is masked to the 7 labels DailyDialog annotates."""
    from krishna.config import RAW_DIR
    name = {"train": "train.csv", "val": "validation.csv", "dev": "validation.csv", "test": "test.csv"}[split]
    p = (raw_dir or RAW_DIR) / "friendly" / "thedevastator__dailydialog-multi-turn-dialog-with-intention-and" / name
    if not p.exists():
        return []
    mask = [0.0] * 28
    for e in DD_EMOTIONS:
        mask[FINE.index(e)] = 1.0
    out = []
    with open(p, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            turns = [t for t in _parse_np_strlist(row["dialog"])]
            emo = [int(x) for x in re.findall(r"\d+", row["emotion"])]
            act = [int(x) for x in re.findall(r"\d+", row["act"])]
            if len(turns) < 2 or len(turns) != len(emo) or len(turns) != len(act) or not all(turns):
                continue
            msgs, labs = [], {}
            for i, (t, e, a) in enumerate(zip(turns, emo, act)):
                if e >= len(DD_EMOTIONS):
                    break
                msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
                f = FINE.index(DD_EMOTIONS[e])
                fine = [0.0] * 28
                fine[f] = 1.0
                coarse = [0.0] * 8
                coarse[FINE_TO_COARSE[f]] = 1.0
                labs[i] = _label(fine, mask, coarse, None, VAD_LEXICON[f].tolist(),
                                 social_intent(t, COARSE[FINE_TO_COARSE[f]], DD_ACTS.get(a)))
            if len(msgs) >= 2:
                out.append({"source": "dailydialog", "messages": msgs, "turn_labels": labs})
    if limit:
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out


def load_factual(split: str = "train", data_dir: Path | None = None, tasks=("information", "math", "code"),
                 limit: int | None = 20000, seed: int = 0) -> list[dict]:
    """Neutral path: last user turn of task records with no emotion vocabulary (weak label: neutral)."""
    from krishna.config import PROCESSED_DIR
    root = (data_dir or PROCESSED_DIR) / split
    rng = random.Random(seed)
    out = []
    per = (limit // max(1, len(tasks)) + 1) if limit else None
    for task in tasks:
        f = root / f"chat_{task}.jsonl"
        if not f.exists():
            continue
        cand = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                msgs = json.loads(line).get("messages") or []
                u = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
                if is_factual_prompt(u):
                    cand.append(u)
                if per and len(cand) >= per * 5:
                    break
        rng.shuffle(cand)
        out += [{"source": f"factual_{task}", "messages": [{"role": "user", "content": u}],
                 "turn_labels": {0: neutral_label(u)}} for u in cand[:per]]
    rng.shuffle(out)
    return out[:limit] if limit else out


# ====================================================================== encoding
def turn_spans(ids: list[int], tok) -> list[tuple[int, int, int]]:
    """(first, last inclusive, role) per user/assistant turn; last = its <END_TURN> (which has read the whole turn).
    <SYSTEM>/<MEMORY>/<TOOL_RESULT> blocks are not turns. A trailing generation prompt (<ASSISTANT><TASK>) with no
    content is not a turn. A turn cut off by truncation ends at the last token."""
    S = tok.special
    u, a, et = S["<USER>"], S["<ASSISTANT>"], tok.end_turn_id
    other = {S[k] for k in ("<SYSTEM>", "<MEMORY>", "<TOOL_RESULT>") if k in S}
    from krishna.config import TASK_TO_TOKEN
    task_ids = {S[t] for t in TASK_TO_TOKEN.values() if t in S}
    spans, cur, role = [], None, None
    for p, t in enumerate(ids):
        if t in (u, a) or t in other:
            if cur is not None and p - 1 >= cur:
                spans.append((cur, p - 1, role))
            cur, role = (p + 1, ROLE["user" if t == u else "assistant"]) if t in (u, a) else (None, None)
            continue
        if cur is None:
            continue
        if p == cur and role == ROLE["assistant"] and t in task_ids:
            cur = p + 1
            continue
        if t == et:
            if p >= cur:
                spans.append((cur, p, role))
            cur, role = None, None
    if cur is not None and len(ids) - 1 >= cur:
        spans.append((cur, len(ids) - 1, role))
    return spans


def encode_example(tok, ex: dict, seq: int) -> tuple[list[int], list[tuple], dict]:
    """ids (<= seq), turn spans, and turn_labels re-indexed to span positions. Oldest turns are dropped first,
    then the longest message is shortened, so every remaining labelled turn is complete."""
    from krishna.training.data import SYSTEM_PROMPT
    msgs = [dict(m) for m in ex["messages"]]
    labs = dict(ex.get("turn_labels", {}))
    offset = 0

    def enc(ms):
        return tok.encode_chat(ms, task="friendly", system=SYSTEM_PROMPT,
                               add_generation_prompt=ms[-1]["role"] == "user")[0]
    ids = enc(msgs)
    while len(ids) > seq and len(msgs) > 1:
        msgs, offset = msgs[1:], offset + 1
        ids = enc(msgs)
    for _ in range(6):
        if len(ids) <= seq:
            break
        k = max(range(len(msgs)), key=lambda i: len(msgs[i]["content"]))
        w = msgs[k]["content"].split()
        msgs[k] = {**msgs[k], "content": " ".join(w[:max(1, int(len(w) * seq / len(ids) * 0.9))])}
        ids = enc(msgs)
    ids = ids[:seq]
    spans = turn_spans(ids, tok)
    new = {i - offset: v for i, v in labs.items() if 0 <= i - offset < len(spans)}
    return ids, spans, new


def pad_batch(rows: list[list[int]], pad_id: int) -> torch.Tensor:
    T = max(len(r) for r in rows)
    return torch.tensor([r + [pad_id] * (T - len(r)) for r in rows], dtype=torch.long)


def collate_targets(items: list[tuple[int, int, dict]], device) -> dict:
    """items: (batch row, turn index, label dict). Missing heads get zero masks."""
    n = len(items)

    def mat(key, width, default=0.0):
        return torch.tensor([(l[key] if l.get(key) is not None else [default] * width) for _, _, l in items],
                            dtype=torch.float, device=device)

    def has(key):
        return torch.tensor([float(l.get(key) is not None) for _, _, l in items], device=device)
    fine_m = torch.tensor([(l["fine_mask"] if l.get("fine") is not None else [0.0] * 28) for _, _, l in items],
                          dtype=torch.float, device=device)
    return {"b": torch.tensor([b for b, _, _ in items], device=device),
            "n": torch.tensor([t for _, t, _ in items], device=device),
            "fine": mat("fine", 28), "fine_mask": fine_m,
            "coarse": mat("coarse", 8), "coarse_mask": has("coarse"),
            "intensity": torch.tensor([l["intensity"] if l.get("intensity") is not None else 0.0
                                       for _, _, l in items], device=device), "intensity_mask": has("intensity"),
            "vad": mat("vad", 3), "vad_mask": has("vad"),
            "intent": mat("intent", len(SOCIAL_INTENTS)), "intent_mask": has("intent"), "count": n}


# ====================================================================== the module
class EmotionModule(nn.Module):
    """Turn pooling -> GRU emotional state -> multi-task heads; gated residual conditioning of the LM stream."""

    def __init__(self, d_model: int, d_e: int | None = None):
        super().__init__()
        d_e = d_e or min(256, d_model)
        self.d_model, self.d_e = d_model, d_e
        self.pool_norm = RMSNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)
        self.inp = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_e))
        self.role = nn.Embedding(2, d_e)
        self.gru = nn.GRU(d_e, d_e, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(2 * d_e, d_e), nn.SiLU(), nn.Linear(d_e, d_e), nn.SiLU())
        self.fine = nn.Linear(d_e, len(FINE))
        self.coarse = nn.Linear(d_e, len(COARSE))
        self.intensity = nn.Linear(d_e, 1)
        self.vad = nn.Linear(d_e, 3)
        self.intent = nn.Linear(d_e, len(SOCIAL_INTENTS))
        self.cond_mlp = nn.Sequential(nn.Linear(d_e + len(COARSE) + 4, d_e), nn.SiLU(),
                                      nn.Linear(d_e, d_model, bias=False))
        self.alpha = nn.Parameter(torch.zeros(1))                 # conditioning gate: identity at init
        self.register_buffer("temperature", torch.ones(1))        # post-hoc calibration (fit_temperature)
        self.register_buffer("thresholds", torch.full((len(FINE),), 0.5))   # per-label (fit_thresholds)
        self.register_buffer("trained", torch.zeros(1))

    # ---------------------------------------------------------------- pooling / recurrence / heads
    def pool(self, hidden: torch.Tensor, spans: list[list[tuple]]):
        """hidden (B,T,D) -> pooled (B,N,D), turn mask (B,N), roles (B,N). Attention pooling within each span."""
        B, T, _ = hidden.shape
        N = max(1, max(len(s) for s in spans))
        M = torch.zeros(B, N, T, dtype=torch.bool, device=hidden.device)
        roles = torch.zeros(B, N, dtype=torch.long, device=hidden.device)
        tmask = torch.zeros(B, N, dtype=torch.bool, device=hidden.device)
        for b, ss in enumerate(spans):
            for n, (s, e, r) in enumerate(ss):
                M[b, n, s:min(e, T - 1) + 1] = True
                roles[b, n] = r
                tmask[b, n] = True
        h = hidden.float()
        score = self.pool_score(self.pool_norm(h)).squeeze(-1)               # (B,T)
        w = score[:, None, :].expand(B, N, T).masked_fill(~M, float("-inf"))
        w = torch.nan_to_num(torch.softmax(w, -1), nan=0.0)
        return torch.einsum("bnt,btd->bnd", w, h), tmask, roles

    def turns(self, pooled, roles, tmask, reset_history: bool = False) -> dict:
        x = self.inp(pooled) + self.role(roles)
        x = x * tmask.unsqueeze(-1).float()
        B, N, E = x.shape
        if reset_history:
            g, _ = self.gru(x.reshape(B * N, 1, E))
            g = g.reshape(B, N, E)
        else:
            g, _ = self.gru(x)                                     # causal over turns: padding is at the end
        z = self.trunk(torch.cat([x, g], -1))
        return {"fine": self.fine(z), "coarse": self.coarse(z), "intensity": torch.sigmoid(self.intensity(z)).squeeze(-1),
                "vad": torch.tanh(self.vad(z)), "intent": self.intent(z), "state": g, "mask": tmask}

    def condition(self, heads: dict, turn_idx: torch.Tensor):
        """Residual delta (B, D) for the reply from the emotional state at `turn_idx` (the last user turn), and
        the neutral gate (1 - P_neutral). Uses T=1 probabilities (calibration is for reporting only)."""
        ar = torch.arange(turn_idx.shape[0], device=turn_idx.device)
        p8 = torch.softmax(heads["coarse"][ar, turn_idx].float(), -1)
        cin = torch.cat([heads["state"][ar, turn_idx], p8, heads["vad"][ar, turn_idx],
                         heads["intensity"][ar, turn_idx].unsqueeze(-1)], -1)
        gate = 1.0 - p8[:, NEUTRAL_COARSE]
        return torch.tanh(self.alpha) * gate.unsqueeze(-1) * self.cond_mlp(cin), gate

    def gate_value(self) -> float:
        return float(torch.tanh(self.alpha).abs())


def emotion_forward(model, emo: EmotionModule, ids: torch.Tensor, spans, reset_history: bool = False,
                    task_ids=None):
    """One backbone pass -> (model output incl. hidden, per-turn head outputs)."""
    out = model(ids, task_ids=task_ids, return_hidden=True)
    pooled, tmask, roles = emo.pool(out["hidden"], spans)
    return out, emo.turns(pooled, roles, tmask, reset_history)


def emotion_loss(heads: dict, tg: dict) -> tuple[torch.Tensor, dict]:
    b, n = tg["b"], tg["n"]

    def mmean(x, m):
        return (x * m).sum() / m.sum().clamp(min=1.0)
    fine = heads["fine"][b, n].float()
    l_fine = mmean(F.binary_cross_entropy_with_logits(fine, tg["fine"], reduction="none"), tg["fine_mask"])
    l_coarse = mmean(-(tg["coarse"] * F.log_softmax(heads["coarse"][b, n].float(), -1)).sum(-1), tg["coarse_mask"])
    l_int = mmean((heads["intensity"][b, n].float() - tg["intensity"]) ** 2, tg["intensity_mask"])
    l_vad = mmean(((heads["vad"][b, n].float() - tg["vad"]) ** 2).mean(-1), tg["vad_mask"])
    l_intent = mmean(F.binary_cross_entropy_with_logits(heads["intent"][b, n].float(), tg["intent"],
                                                        reduction="none").mean(-1), tg["intent_mask"])
    total = l_fine + l_coarse + 0.5 * l_int + 0.5 * l_vad + 0.5 * l_intent
    return total, {"fine": float(l_fine), "coarse": float(l_coarse), "intensity": float(l_int),
                   "vad": float(l_vad), "intent": float(l_intent)}


def emotion_batch_loss(model, emo, tok, examples: list[dict], seq: int, device):
    rows, spans, items = [], [], []
    for i, ex in enumerate(examples):
        ids, sp, labs = encode_example(tok, ex, seq)
        rows.append(ids)
        spans.append(sp)
        items += [(i, t, l) for t, l in labs.items()]
    if not items:
        return None, {}
    x = pad_batch(rows, tok.pad_id).to(device)
    _, heads = emotion_forward(model, emo, x, spans)
    return emotion_loss(heads, collate_targets(items, device))


# ---------------------------------------------------------------- emotion-conditioned language modelling
def encode_lm(tok, item: dict, seq: int):
    """SFT record -> (ids, reply mask) via the SFT template (ccrl.encode_candidate: loss on the final reply)."""
    from krishna.training.ccrl import encode_candidate
    return encode_candidate(tok, item, item["reply"], seq)


def conditioned_lm(model, emo: EmotionModule, tok, x: torch.Tensor, task_ids=None, return_plain: bool = False,
                   swap: bool = False):
    """Logits with the emotion delta added at reply positions (>= boundary after the last <ASSISTANT>).
    Returns (logits, info). `swap` rolls the emotion conditioning across the batch (counterfactual test)."""
    out = model(x, task_ids=task_ids, return_hidden=True)
    h = out["hidden"]
    ids = x.tolist()
    spans = [turn_spans(r, tok) for r in ids]
    from krishna.config import TASK_TO_TOKEN
    tset = {tok.special[t] for t in TASK_TO_TOKEN.values() if t in tok.special}
    bnd = model.reply_boundary(x, tok.special["<ASSISTANT>"], tset)
    uidx = []
    for b, ss in enumerate(spans):
        cand = [n for n, (s, e, r) in enumerate(ss) if r == ROLE["user"] and e < int(bnd[b])]
        uidx.append(cand[-1] if cand else 0)
    pooled, tmask, roles = emo.pool(h, spans)
    heads = emo.turns(pooled, roles, tmask)
    delta, gate = emo.condition(heads, torch.tensor(uidx, device=x.device))
    if swap:
        delta, gate = delta.roll(1, 0), gate.roll(1, 0)
    pos = torch.arange(x.shape[1], device=x.device)[None] >= bnd[:, None]
    h2 = h + delta[:, None, :].to(h.dtype) * pos.unsqueeze(-1).to(h.dtype)
    logits = model.backbone.lm_head(h2)
    info = {"gate": gate, "boundary": bnd, "aux_loss": out.get("aux_loss"), "heads": heads}
    if return_plain:
        info["plain_logits"] = out["logits"]
    return logits, info


def lm_loss(model, emo, tok, items: list[dict], seq: int, device, swap: bool = False):
    from krishna.training.ccrl import _task_id
    enc = [encode_lm(tok, it, seq) for it in items]
    keep = [i for i, (_, m) in enumerate(enc) if sum(m) > 0]
    if not keep:
        return None, {}
    enc = [enc[i] for i in keep]
    X = pad_batch([e[0] for e in enc], tok.pad_id).to(device)
    M = torch.tensor([m + [0] * (X.shape[1] - len(m)) for _, m in enc], dtype=torch.float, device=device)
    tids = torch.tensor([_task_id(items[i]["task"]) for i in keep], device=device)
    logits, info = conditioned_lm(model, emo, tok, X[:, :-1], tids, return_plain=True, swap=swap)
    y, m = X[:, 1:], M[:, 1:]

    def ce(lg):
        return (F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="none").view_as(y)
                * m).sum() / m.sum().clamp(min=1.0)
    loss = ce(logits)
    return loss, {"lm": float(loss), "lm_plain": float(ce(info["plain_logits"])), "aux_loss": info["aux_loss"],
                  "gate": float(info["gate"].mean()), "logits": logits, "plain_logits": info["plain_logits"],
                  "boundary": info["boundary"]}


# ====================================================================== metrics / calibration
def macro_f1(pred: list[set], gold: list[set], n_labels: int) -> float:
    """Macro-F1 over labels with gold support > 0 (labels never in gold are excluded, as sklearn's 'labels=present')."""
    tp, fp, fn = [0] * n_labels, [0] * n_labels, [0] * n_labels
    for p, g in zip(pred, gold):
        for k in p:
            (tp if k in g else fp)[k] += 1
        for k in g - p:
            fn[k] += 1
    f1 = [2 * tp[k] / max(1, 2 * tp[k] + fp[k] + fn[k]) for k in range(n_labels) if tp[k] + fn[k] > 0]
    return sum(f1) / len(f1) if f1 else 0.0


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float() - a.float().mean(), b.float() - b.float().mean()
    d = a.norm() * b.norm()
    return float((a * b).sum() / d) if float(d) > 0 else 0.0


def fit_temperature(logits: torch.Tensor, gold: torch.Tensor) -> float:
    """Grid search T minimising NLL on held-out data (Guo et al. 2017 temperature scaling)."""
    grid = [0.5 + 0.05 * i for i in range(91)]
    nll = [float(F.cross_entropy(logits.float() / t, gold)) for t in grid]
    return grid[min(range(len(grid)), key=nll.__getitem__)]


def fit_thresholds(probs: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """Per-label decision threshold maximising that label's F1 on held-out data."""
    out = torch.full((probs.shape[1],), 0.5)
    for k in range(probs.shape[1]):
        if gold[:, k].sum() == 0:
            continue
        best = -1.0
        for t in [0.05 * i for i in range(1, 20)]:
            p = probs[:, k] >= t
            tp = float((p & (gold[:, k] > 0)).sum())
            f = 2 * tp / max(1.0, 2 * tp + float((p & (gold[:, k] == 0)).sum()) + float((~p & (gold[:, k] > 0)).sum()))
            if f > best:
                best, out[k] = f, t
    return out


def fine_sets(probs: torch.Tensor, thr: torch.Tensor) -> list[set]:
    """Labels above threshold; argmax if none (every text gets at least one label, as in GoEmotions)."""
    on = probs >= thr.to(probs.device)
    return [set(torch.nonzero(r).flatten().tolist()) or {int(p.argmax())} for r, p in zip(on, probs)]


def uncertainty(coarse_logits: torch.Tensor, temperature: float = 1.0) -> dict:
    p = torch.softmax(coarse_logits.float() / temperature, -1)
    ent = -(p * p.clamp(min=1e-9).log()).sum(-1) / math.log(p.shape[-1])
    conf = p.max(-1).values
    return {"probs": p, "entropy": ent, "confidence": conf, "uncertain": conf < 0.5}


@torch.no_grad()
def predict(model, emo, tok, examples: list[dict], device, seq: int = 256, batch: int = 32,
            reset_history: bool = False) -> dict:
    """Head outputs for every LABELLED turn of `examples` (+ the labels), in order."""
    fine, coarse, inten, vad, intent, labs, gold28 = [], [], [], [], [], [], []
    for b0 in range(0, len(examples), batch):
        chunk = examples[b0:b0 + batch]
        rows, spans, items = [], [], []
        for i, ex in enumerate(chunk):
            ids, sp, lb = encode_example(tok, ex, seq)
            rows.append(ids)
            spans.append(sp)
            for t, l in sorted(lb.items()):
                items.append((i, t, l))
                gold28.append(set(ex["gold28"]) if "gold28" in ex else None)
        if not items:
            continue
        x = pad_batch(rows, tok.pad_id).to(device)
        _, h = emotion_forward(model, emo, x, spans, reset_history=reset_history)
        bi = torch.tensor([i for i, _, _ in items], device=device)
        ti = torch.tensor([t for _, t, _ in items], device=device)
        fine.append(torch.sigmoid(h["fine"][bi, ti].float()).cpu())
        coarse.append(h["coarse"][bi, ti].float().cpu())
        inten.append(h["intensity"][bi, ti].float().cpu())
        vad.append(h["vad"][bi, ti].float().cpu())
        intent.append(torch.sigmoid(h["intent"][bi, ti].float()).cpu())
        labs += [l for _, _, l in items]
    if not labs:
        return {"n": 0}
    return {"n": len(labs), "fine": torch.cat(fine), "coarse": torch.cat(coarse), "intensity": torch.cat(inten),
            "vad": torch.cat(vad), "intent": torch.cat(intent), "labels": labs, "gold28": gold28}


def goemotion_metrics(pred: dict, temperature: float = 1.0, thresholds: torch.Tensor | None = None) -> dict:
    from krishna.evaluation.calibration import ece
    labs = pred["labels"]
    gold28 = [g if g is not None else {k for k, v in enumerate(l["fine"]) if v > 0} for g, l in zip(pred["gold28"], labs)]
    first8 = torch.tensor([FINE_TO_COARSE[min(g)] for g in gold28])   # labels.goemotions convention: first label
    thr05 = torch.full((28,), 0.5)
    p28 = fine_sets(pred["fine"], thr05)
    res = {"n": pred["n"], "macro_f1_28": round(macro_f1(p28, gold28, 28), 4)}
    if thresholds is not None:
        res["macro_f1_28_tuned"] = round(macro_f1(fine_sets(pred["fine"], thresholds), gold28, 28), 4)
    am8 = pred["coarse"].argmax(-1)
    res["macro_f1_8"] = round(macro_f1([{int(a)} for a in am8], [{int(g)} for g in first8], 8), 4)
    res["acc_8"] = round(float((am8 == first8).float().mean()), 4)
    gold_vad = torch.tensor([l["vad"] for l in labs])
    for d, name in enumerate(("valence", "arousal", "dominance")):
        res[f"vad_r_{name}"] = round(pearson(pred["vad"][:, d], gold_vad[:, d]), 4)
    gi = torch.tensor([l["intensity"] if l["intensity"] is not None else float("nan") for l in labs])
    ok = ~torch.isnan(gi)
    if ok.any():
        res["intensity_r"] = round(pearson(pred["intensity"][ok], gi[ok]), 4)
    correct = (am8 == first8).tolist()
    for tag, t in (("raw", 1.0), ("calibrated", temperature)):
        u = uncertainty(pred["coarse"], t)
        res[f"ece_8_{tag}"] = round(ece(u["confidence"].tolist(), correct), 4)
    u = uncertainty(pred["coarse"], temperature)
    res["mean_norm_entropy"] = round(float(u["entropy"].mean()), 4)
    res["uncertain_frac"] = round(float(u["uncertain"].float().mean()), 4)
    nonneu = [i for i, g in enumerate(gold28) if g != {NEUTRAL_FINE}]
    if nonneu:
        res["emotional_detected_rate"] = round(sum(int(am8[i]) != NEUTRAL_COARSE for i in nonneu) / len(nonneu), 4)
    emo_only = [s - {NEUTRAL_FINE} for s in p28]
    res["pred_mixed_rate"] = round(sum(len(s) >= 2 for s in emo_only) / len(p28), 4)
    res["gold_mixed_rate"] = round(sum(len(g - {NEUTRAL_FINE}) >= 2 for g in gold28) / len(gold28), 4)
    return res


def dialog_metrics(model, emo, tok, dialogs, device, seq: int = 256) -> dict:
    """DailyDialog per-utterance emotion (7 classes, via the 28-head restricted to DD labels) with the recurrent
    state vs with history reset: `history_gain` > 0 means earlier turns help classify later ones."""
    dd_idx = torch.tensor([FINE.index(e) for e in DD_EMOTIONS])
    res = {}
    for tag, reset in (("history", False), ("no_history", True)):
        p = predict(model, emo, tok, dialogs, device, seq, reset_history=reset)
        if not p.get("n"):
            return {}
        pred = p["fine"][:, dd_idx].argmax(-1)
        gold = torch.tensor([DD_EMOTIONS.index(FINE[max(range(28), key=lambda k: l["fine"][k])]) for l in p["labels"]])
        res[f"dd_macro_f1_7_{tag}"] = round(macro_f1([{int(a)} for a in pred], [{int(g)} for g in gold], 7), 4)
        res[f"dd_acc_{tag}"] = round(float((pred == gold).float().mean()), 4)
        if not reset:
            gi = torch.tensor([l["intent"] for l in p["labels"]], dtype=torch.bool)
            pi = p["intent"] >= 0.5
            res["intent_macro_f1_weak"] = round(macro_f1([set(torch.nonzero(r).flatten().tolist()) for r in pi],
                                                         [set(torch.nonzero(r).flatten().tolist()) for r in gi],
                                                         len(SOCIAL_INTENTS)), 4)
    res["history_gain_f1"] = round(res["dd_macro_f1_7_history"] - res["dd_macro_f1_7_no_history"], 4)
    res["n_dd_turns"] = int(p["n"])
    return res


def factual_metrics(model, emo, tok, factual, device, seq: int = 256) -> dict:
    p = predict(model, emo, tok, factual, device, seq)
    if not p.get("n"):
        return {}
    pn = torch.softmax(p["coarse"], -1)[:, NEUTRAL_COARSE]
    return {"neutral_on_factual": round(float((p["coarse"].argmax(-1) == NEUTRAL_COARSE).float().mean()), 4),
            "mean_cond_gate_factual": round(float((1 - pn).mean()), 4), "n_factual": p["n"]}


@torch.no_grad()
def lm_metrics(model, emo, tok, items, device, seq: int = 256, batch: int = 8) -> dict:
    """Held-out reply LM loss with vs without emotion conditioning, and emotion dependence: mean KL between the
    first-reply-token distribution under the true emotion state vs another conversation's (swapped)."""
    tot = tot_plain = kl = 0.0
    nb = 0
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        loss, st = lm_loss(model, emo, tok, chunk, seq, device)
        if loss is None:
            continue
        tot += st["lm"]
        tot_plain += st["lm_plain"]
        if len(chunk) > 1:
            _, sw = lm_loss(model, emo, tok, chunk, seq, device, swap=True)
            ar = torch.arange(st["logits"].shape[0], device=st["logits"].device)
            bnd = st["boundary"].clamp(max=st["logits"].shape[1] - 1)
            lp = F.log_softmax(st["logits"][ar, bnd].float(), -1)
            lq = F.log_softmax(sw["logits"][ar, bnd].float(), -1)
            kl += float((lp.exp() * (lp - lq)).sum(-1).mean())
        nb += 1
    if not nb:
        return {}
    return {"lm_cond": round(tot / nb, 4), "lm_plain": round(tot_plain / nb, 4),
            "cond_gain": round((tot_plain - tot) / nb, 4), "emotion_dependence_kl": round(kl / nb, 6),
            "cond_gate_alpha": round(emo.gate_value(), 6)}


@torch.no_grad()
def validate(model, emo, tok, sets: dict, device, seq: int = 256, fit_calibration: bool = False) -> dict:
    """sets: {"goemo", "dd", "factual", "lm"} lists. Optionally fits T and per-label thresholds on sets['goemo']."""
    was, was_e = model.training, emo.training
    model.eval()
    emo.eval()
    res: dict = {}
    if sets.get("goemo"):
        p = predict(model, emo, tok, sets["goemo"], device, seq)
        if fit_calibration and p.get("n"):
            gold28 = torch.zeros(p["n"], 28)
            for i, g in enumerate(p["gold28"]):
                gold28[i, list(g)] = 1.0
            emo.temperature.fill_(fit_temperature(p["coarse"], torch.tensor([FINE_TO_COARSE[min(g)] for g in p["gold28"]])))
            emo.thresholds.copy_(fit_thresholds(p["fine"], gold28))
        if p.get("n"):
            res.update(goemotion_metrics(p, float(emo.temperature), emo.thresholds.cpu()))
    if sets.get("dd"):
        res.update(dialog_metrics(model, emo, tok, sets["dd"], device, seq))
    if sets.get("factual"):
        res.update(factual_metrics(model, emo, tok, sets["factual"], device, seq))
    if sets.get("lm"):
        res.update(lm_metrics(model, emo, tok, sets["lm"], device, seq))
    model.train(was)
    emo.train(was_e)
    return res


# ====================================================================== runtime API
@torch.no_grad()
def analyze(model, emo, tok, messages: list[dict], device=None, seq: int = 512, top_k: int = 3) -> list[dict]:
    """Per-turn emotional reading of a conversation (messages with role user/assistant). Emotions are reported
    as uncertain distributions, never as facts about the person."""
    device = device or next(model.parameters()).device
    ids, spans, _ = encode_example(tok, {"messages": messages}, seq)
    x = torch.tensor([ids], device=device)
    _, h = emotion_forward(model, emo, x, [spans])
    T = float(emo.temperature)
    out = []
    for n in range(len(spans)):
        pf = torch.sigmoid(h["fine"][0, n].float()).cpu()
        u = uncertainty(h["coarse"][0, n:n + 1], T)
        on = [FINE[k] for k in sorted(fine_sets(pf[None], emo.thresholds.cpu())[0], key=lambda k: -float(pf[k]))]
        out.append({"role": "user" if spans[n][2] == 0 else "assistant",
                    "coarse": {c: round(float(p), 4) for c, p in zip(COARSE, u["probs"][0])},
                    "top_fine": [(FINE[k], round(float(pf[k]), 4)) for k in pf.argsort(descending=True)[:top_k].tolist()],
                    "labels": on, "mixed": len(set(on) - {"neutral"}) >= 2,
                    "neutral": int(u["probs"][0].argmax()) == NEUTRAL_COARSE,
                    "intensity": round(float(h["intensity"][0, n]), 4),
                    "vad": [round(float(v), 4) for v in h["vad"][0, n]],
                    "intent": {k: round(float(p), 4) for k, p in zip(SOCIAL_INTENTS, torch.sigmoid(h["intent"][0, n].float()))},
                    "confidence": round(float(u["confidence"][0]), 4), "entropy": round(float(u["entropy"][0]), 4),
                    "uncertain": bool(u["uncertain"][0])})
    return out


@torch.no_grad()
def generate_reply(model, emo, tok, messages: list[dict], max_new_tokens: int = 64, temperature: float = 0.8,
                   top_k: int = 40, seed: int = 0, device=None) -> str:
    """Emotion-conditioned sampling (no KV cache: recomputes the full prefix each step; for evaluation/demo)."""
    from krishna.training.data import SYSTEM_PROMPT
    device = device or next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = tok.encode_chat(messages, task="friendly", system=SYSTEM_PROMPT, add_generation_prompt=True)[0]
    ids = ids[-(model.cfg.max_seq_len - max_new_tokens):]
    tid = torch.tensor([0], device=device)
    new = []
    for _ in range(max_new_tokens):
        logits, _ = conditioned_lm(model, emo, tok, torch.tensor([ids + new], device=device), tid)
        lg = logits[0, -1].float().cpu() / max(temperature, 1e-5)
        if top_k:
            v, i = lg.topk(min(top_k, lg.numel()))
            nxt = int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=g)])
        else:
            nxt = int(torch.multinomial(torch.softmax(lg, -1), 1, generator=g))
        if nxt in (tok.end_turn_id, tok.eos_id):
            break
        new.append(nxt)
    return tok.decode(new)


# ====================================================================== persistence
def save_emotion(emo: EmotionModule, path: Path, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"d_model": emo.d_model, "d_e": emo.d_e, "state": emo.state_dict(), "extra": extra or {}}, path)


def load_emotion(path: Path, device="cpu") -> tuple[EmotionModule, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    emo = EmotionModule(ck["d_model"], ck["d_e"])
    emo.load_state_dict(ck["state"])
    return emo.to(device), ck.get("extra", {})


def _device(device):
    if isinstance(device, torch.device):
        return device
    from krishna.training.trainer import pick_device
    return pick_device(device)


def _sets(split: str, n: int, n_dd: int, n_factual: int, n_lm: int, raw_dir, data_dir, seed: int) -> dict:
    from krishna.training.ccrl import load_pairs
    return {"goemo": load_goemotions(split, raw_dir, limit=n, seed=seed),
            "dd": load_dailydialog(split, raw_dir, limit=n_dd, seed=seed),
            "factual": load_factual("val" if split in ("dev", "val") else split, data_dir, limit=n_factual, seed=seed),
            "lm": load_pairs("val" if split in ("dev", "val") else split, ("friendly",), limit=n_lm, seed=seed,
                             data_dir=data_dir)}


# ====================================================================== train / evaluate (CLI entry points)
def train_emotion(size: str = "knb-tiny", steps: int = 2000, batch: int = 16, lm_batch: int = 8, seq: int = 256,
                  lr: float = 3e-5, head_lr: float = 1e-3, w_emo: float = 1.0, mix: tuple = (0.5, 0.3, 0.2),
                  eval_every: int = 250, eval_n: int = 600, eval_dd: int = 150, eval_factual: int = 300,
                  eval_lm: int = 120, max_lm_regress: float = 0.03, min_neutral_factual: float = 0.6,
                  init: Path | None = None, out_dir: Path | None = None, device="auto", tok=None, seed: int = 1337,
                  raw_dir: Path | None = None, data_dir: Path | None = None, n_train: int | None = None,
                  log=print) -> dict:
    """Joint fine-tuning: L = L_LM(chat_friendly reply | emotion-conditioned) + w_emo * L_emotion over the whole
    model + EmotionModule. Emotion batches mix GoEmotions / DailyDialog / factual-neutral by `mix`.

    Gate (dev, every eval): accept when held-out conditioned LM loss <= start LM loss * (1 + max_lm_regress),
    neutral_on_factual >= min_neutral_factual, and macro_f1_8 + macro_f1_28 beats every earlier accepted eval.
    Accepted -> out_dir/best.pt (FriendLM) + out_dir/emotion.pt (EmotionModule with dev-fitted temperature and
    thresholds). `init` is never written."""
    from krishna import config as C
    from krishna.model.friendlm import FriendLM
    from krishna.training.ccrl import load_pairs
    random.seed(seed)
    torch.manual_seed(seed)
    dev = _device(device)
    init = Path(init or C.CKPT_DIR / f"{size}_sft" / "best.pt")
    out_dir = Path(out_dir or C.CKPT_DIR / f"{size}_emotion")
    if (out_dir / "best.pt").resolve() == init.resolve():
        raise ValueError("out_dir/best.pt would overwrite the init checkpoint")
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    model, extra = FriendLM.load(init, dev)
    emo = EmotionModule(model.cfg.d_model).to(dev)
    model.train()
    emo.train()
    pools = [load_goemotions("train", raw_dir, limit=n_train, seed=seed),
             load_dailydialog("train", raw_dir, limit=n_train, seed=seed),
             load_factual("train", data_dir, limit=n_train or 20000, seed=seed)]
    lm_train = load_pairs("train", ("friendly",), limit=n_train, seed=seed, data_dir=data_dir)
    log(f"[emotion] data: goemotions {len(pools[0]):,}  dailydialog {len(pools[1]):,}  factual {len(pools[2]):,}  "
        f"lm(chat_friendly) {len(lm_train):,}")
    if not any(pools) or not lm_train:
        raise RuntimeError("no emotion data or no chat_friendly SFT records found")
    w = [m if p else 0.0 for m, p in zip(mix, pools)]
    dev_sets = _sets("dev", eval_n, eval_dd, eval_factual, eval_lm, raw_dir, data_dir, seed + 1)
    use_amp = dev.type == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else (torch.float16 if use_amp else None)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr},
                             {"params": list(emo.parameters()), "lr": head_lr}], weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    base = validate(model, emo, tok, dev_sets, dev, seq)
    log(f"[emotion] before (untrained heads): {base}")
    base_lm = base.get("lm_plain", float("inf"))
    best_score, best_eval, hist = -1.0, None, []
    rng = random.Random(seed)
    lm_pos = 0
    t0 = time.time()
    ac = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else (lambda: torch.autocast("cpu", enabled=False))
    for step in range(1, steps + 1):
        exs = [rng.choice(pools[rng.choices(range(3), weights=w)[0]]) for _ in range(batch)]
        if lm_pos + lm_batch > len(lm_train):
            rng.shuffle(lm_train)
            lm_pos = 0
        lm_items = lm_train[lm_pos:lm_pos + lm_batch]
        lm_pos += lm_batch
        with ac():
            l_emo, est = emotion_batch_loss(model, emo, tok, exs, seq, dev)
            l_lm, lst = lm_loss(model, emo, tok, lm_items, seq, dev)
        parts = [x for x in (l_lm, None if l_emo is None else w_emo * l_emo, lst.get("aux_loss")) if x is not None]
        if not parts:
            continue
        loss = sum(parts)
        if not torch.isfinite(loss):
            log(f"[emotion] step {step}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(emo.parameters()), 1.0))
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            log(f"[emotion] step {step}/{steps} loss {float(loss):.4f} lm {lst.get('lm', float('nan')):.4f} "
                f"emo {float(l_emo) if l_emo is not None else float('nan'):.4f} {est} gate {emo.gate_value():.4f} "
                f"gnorm {gn:.2f} {(time.time() - t0) / step:.2f}s/step")
        if step % eval_every == 0 or step == steps:
            ev = validate(model, emo, tok, dev_sets, dev, seq)
            lm_ok = ev.get("lm_cond", float("inf")) <= base_lm * (1 + max_lm_regress)
            neu_ok = ev.get("neutral_on_factual", 1.0) >= min_neutral_factual
            score = ev.get("macro_f1_8", 0.0) + ev.get("macro_f1_28", 0.0)
            hist.append({"step": step, **ev, "lm_ok": lm_ok, "neutral_ok": neu_ok})
            log(f"[emotion] eval step {step}: {ev}  lm_ok={lm_ok} neutral_ok={neu_ok}")
            if lm_ok and neu_ok and score > best_score:
                best_score = score
                best_eval = validate(model, emo, tok, {"goemo": dev_sets["goemo"]}, dev, seq, fit_calibration=True)
                best_eval = {**ev, **{f"calibrated_{k}": v for k, v in best_eval.items()}, "step": step}
                emo.trained.fill_(1.0)
                meta = {k_: v for k_, v in extra.items() if k_ != "tokenizer_fp"}
                model.save(out_dir / "best.pt", extra={**meta, "stage": "emotion", "step": step, "init": str(init),
                                                       "eval_before": base, "eval": best_eval})
                save_emotion(emo, out_dir / "emotion.pt", {"step": step, "init": str(init), "eval": best_eval})
                log(f"[emotion] saved {out_dir / 'best.pt'} + emotion.pt")
    res = {"before": base, "best": best_eval, "history": hist, "accepted": best_eval is not None,
           "out": str(out_dir / "best.pt") if best_eval else None,
           "emotion_head": str(out_dir / "emotion.pt") if best_eval else None,
           "status": "trained (dev-gated); run evaluate_emotion for test numbers" if best_eval else "rejected"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "emotion_train_report.json").write_text(json.dumps(res, indent=2, default=str))
    if best_eval is None:
        log("[emotion] REJECTED: no eval passed the gate (LM regress / neutral-on-factual / F1); nothing saved.")
    return res


def evaluate_emotion(size: str = "knb-tiny", checkpoint: Path | None = None, split: str = "test", n: int = 2000,
                     n_dd: int = 300, n_factual: int = 400, n_lm: int = 200, seq: int = 256, device="auto",
                     tok=None, seed: int = 7, raw_dir: Path | None = None, data_dir: Path | None = None,
                     log=print) -> dict:
    """Held-out evaluation of a trained emotion checkpoint (best.pt + emotion.pt in the same directory):
    GoEmotions macro-F1 (28 @0.5 and @dev-tuned thresholds; 8 coarse), VAD Pearson r, intensity r, ECE (raw and
    temperature-scaled), entropy, mixed-emotion rate, DailyDialog F1 with vs without recurrent history,
    weak social-intent F1, neutral-on-factual rate, LM loss with/without conditioning, emotion dependence (KL)."""
    from krishna import config as C
    from krishna.model.friendlm import FriendLM
    dev = _device(device)
    ck = Path(checkpoint or C.CKPT_DIR / f"{size}_emotion" / "best.pt")
    head = ck.parent / "emotion.pt"
    if not ck.exists() or not head.exists():
        raise FileNotFoundError(f"need {ck} and {head} (run train_emotion first)")
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    model, _ = FriendLM.load(ck, dev)
    emo, meta = load_emotion(head, dev)
    res = validate(model, emo, tok, _sets(split, n, n_dd, n_factual, n_lm, raw_dir, data_dir, seed), dev, seq)
    res.update({"checkpoint": str(ck), "split": split, "head_trained": bool(emo.trained.item()),
                "temperature": round(float(emo.temperature), 3)})
    log(f"[emotion] {split}: {res}")
    out = ck.parent / f"emotion_eval_{split}.json"
    out.write_text(json.dumps(res, indent=2))
    return res
