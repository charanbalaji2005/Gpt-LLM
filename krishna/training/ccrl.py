"""CCRL: Context-aware Contrastive Response Learning.

Problem it targets (knb-tiny gate, 2026-12-03): the SFT model writes fluent replies that barely depend on the
user's message ("My cat died" -> "That's great!"). Plain next-token loss rewards replies that are likely
ANYWHERE; CCRL additionally rewards replies that are likely HERE.

Score of a candidate reply y for context x = the language model's own length-normalised log-likelihood

    s(x, y) = (1/|y|) * sum_t log p(y_t | x, y_<t)            (normalisation removes length bias)

so the gradient reaches the shared Transformer and the GENERATOR itself learns to prefer appropriate replies
(no separate classifier; the HCCE RelevanceVerifier stays an independent second opinion).

For each context x_i with true reply y_i+ and negatives y_ij- (other conversations' replies in the batch,
preferably the same task, plus generic stock replies):

    L_CCRL = -log  exp(s(x,y+)/tau) / ( exp(s(x,y+)/tau) + sum_j exp(s(x,y_j-)/tau) )      (InfoNCE)
    L      = L_LM(y+) + lambda * L_CCRL

False negatives: a negative whose words overlap the true reply (Jaccard >= 0.5) or are identical is dropped,
so alternative valid replies are not pushed down. The language-modelling term keeps the model fluent; the
validation gate rejects a checkpoint whose held-out LM loss rises more than `max_lm_regress`.

Context sensitivity (evaluation, no generation):
    rank@1      true reply ranked first among k candidates (chance 1/k)
    ctx_gain    mean_i [ s(x_i, y_i) - s(x_shuffled, y_i) ]   > 0 means the message changes what is likely
    generic@1   fraction of items where a generic stock reply outscores the true reply
    ctx_gain_removed   s(x, y) - s(<empty message>, y)                  (does ANY context matter)
    ctx_gain_shuffled  s(x, y) - s(x with words shuffled per turn, y)   (does word ORDER / meaning matter)

KCIN extensions (spec 15-19). Status: IMPLEMENTED and unit-tested on tiny CPU models; NOT yet trained or validated
on a real checkpoint - no results are claimed here.
  * typed hard negatives (`build_negatives`, configurable `mix`):
        context_swap        reply of another dialogue (the original CCRL negative)
        emotion_contradict  a reply of the OPPOSITE valence (lexicon `reply_valence`) - "My cat died" -> cheerful
        entity_sub          the true reply with a context-grounded word swapped for a word from another dialogue
        related_wrong       same task, different dialogue, highest lexical overlap that is NOT a false negative
        multi_turn          the reply given to an EARLIER turn of the same dialogue (stale context)
        generic             stock reply
    entity_sub negatives deliberately bypass the Jaccard false-negative filter (they differ by one grounded word by
    construction); all others keep it. `mix=None` keeps the original behaviour exactly.
  * loss = 'infonce' (default) | 'margin' (pairwise hinge: mean_j relu(margin - s+ + s_j-)) | 'both'
  * inference-time PMI reranking: score(y) = s(x, y) - lambda * s(empty, y) prefers replies that are likely HERE
    rather than likely anywhere (`rerank_replies`, `generate_contextual`; not wired into the engine).
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from krishna.config import PROCESSED_DIR, TASKS

# Stock replies the knb-tiny SFT model produced for unrelated inputs (gate report 2026-12-03). Used as
# negatives only when they do not overlap the true reply.
GENERIC_REPLIES = [
    "I'm sorry to hear that.", "That's great! I hope you have a good time.", "I bet you are so excited.",
    "I'm sorry, I hate it.", "That is so good to hear! What happened?", "I'm not sure what you mean.",
    "I hope that helps.", "Oh my goodness.", "That's a lot of fun!", "I'm glad you're right.",
]
DEFAULT_TASKS = ("friendly", "information")
_WORD = re.compile(r"[a-z0-9']+")


def _words(s: str) -> set[str]:
    return set(_WORD.findall(s.lower()))


def is_false_negative(pos: str, neg: str, thresh: float = 0.5) -> bool:
    a, b = _words(pos), _words(neg)
    if pos.strip().lower() == neg.strip().lower():
        return True
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= thresh


def load_pairs(split: str, tasks=DEFAULT_TASKS, limit: int | None = None, min_reply_words: int = 3,
               seed: int = 0, data_dir: Path | None = None) -> list[dict]:
    """(context messages, true reply) pairs from processed chat files; the reply is the LAST assistant turn."""
    root = (data_dir or PROCESSED_DIR) / split
    out: list[dict] = []
    for task in tasks:
        f = root / f"chat_{task}.jsonl"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
                    continue
                reply = msgs[-1]["content"].strip()
                if len(reply.split()) < min_reply_words:
                    continue
                out.append({"msgs": msgs[:-1], "reply": reply, "task": task, "ctx": r.get("context")})
    random.Random(seed).shuffle(out)
    return out[:limit] if limit else out


def candidates_for(items: list[dict], i: int, k: int, rng: random.Random, generic: int = 1) -> list[str]:
    """True reply first, then up to k negatives: same-task replies from other items, then generic replies."""
    pos = items[i]["reply"]
    same = [j for j in range(len(items)) if j != i and items[j]["task"] == items[i]["task"]]
    other = [j for j in range(len(items)) if j != i and items[j]["task"] != items[i]["task"]]
    rng.shuffle(same)
    rng.shuffle(other)
    negs: list[str] = []
    for j in same + other:
        if len(negs) >= k - generic:
            break
        if not is_false_negative(pos, items[j]["reply"]):
            negs.append(items[j]["reply"])
    for g in rng.sample(GENERIC_REPLIES, len(GENERIC_REPLIES)):
        if len(negs) >= k:
            break
        if not is_false_negative(pos, g):
            negs.append(g)
    return [pos] + negs


# ---------------------------------------------------------------- typed hard negatives (KCIN spec 15-16)
NEGATIVE_TYPES = ("context_swap", "emotion_contradict", "entity_sub", "related_wrong", "multi_turn", "generic")
DEFAULT_NEG_MIX = {"context_swap": 0.3, "emotion_contradict": 0.2, "entity_sub": 0.15, "related_wrong": 0.15,
                   "multi_turn": 0.1, "generic": 0.1}
# Small hand-written valence lexicon (documented weak signal, not a model). The GoEmotions-backed classes in
# krishna/brain/labels.py label USER text; negatives only need the polarity of a REPLY.
POS_WORDS = set("""great glad happy congrats congratulations wonderful awesome amazing fantastic excited exciting
love lovely nice good fun proud enjoy enjoyed yay excellent brilliant cool delighted thrilled celebrate lucky
beautiful perfect best won win winning""".split())
NEG_WORDS = set("""sorry sad loss lost died death terrible awful horrible hate unfortunately condolences hurt
painful tough hard difficult upset angry worried scared afraid miss missed bad worst crying cry depressing
stressful sucks unfair grief lonely""".split())
_NEGATORS = {"not", "no", "never", "don't", "isn't", "wasn't", "didn't", "can't"}
POS_STOCK = ["That's wonderful news, congratulations!", "Yay, that sounds like so much fun!",
             "Awesome, I'm so happy for you!"]
NEG_STOCK = ["Oh no, I'm so sorry, that is terrible.", "That's really sad, I'm sorry for your loss.",
             "That sounds awful and painful."]
STOPWORDS = set("""a an the and or but if so to of in on at for with from by as is are was were be been am i you he
she it we they me my your his her our their this that these those what which who how why when where do does did have
has had not no yes just very really too also can could would should will shall may might must there here then than
its it's i'm you're im dont don't about into out up down over again more most some any all one get got like know
think well oh ok okay hi hello hey thanks thank""".split())


def reply_valence(text: str) -> int:
    """+1 positive, -1 negative, 0 neutral/mixed from the lexicon (a negator in the 2 previous words flips)."""
    ws = _WORD.findall(text.lower())
    score = 0
    for i, w in enumerate(ws):
        v = int(w in POS_WORDS) - int(w in NEG_WORDS)
        if v and any(x in _NEGATORS for x in ws[max(0, i - 2):i]):
            v = -v
        score += v
    return (score > 0) - (score < 0)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in STOPWORDS and not w.isdigit()}


def _ctx_text(item: dict) -> str:
    return " ".join(m["content"] for m in item.get("msgs", []) if m.get("role") == "user")


def _neg_context_swap(items, i, rng, pos):
    pool = [j for j in range(len(items)) if j != i and items[j]["task"] == items[i]["task"]] or \
           [j for j in range(len(items)) if j != i]
    rng.shuffle(pool)
    return next((items[j]["reply"] for j in pool if not is_false_negative(pos, items[j]["reply"])), None)


def _neg_emotion(items, i, rng, pos):
    v = reply_valence(pos)
    if v == 0:
        return None
    pool = [items[j]["reply"] for j in range(len(items)) if j != i and reply_valence(items[j]["reply"]) == -v]
    pool += NEG_STOCK if v > 0 else POS_STOCK
    rng.shuffle(pool)
    return next((c for c in pool if not is_false_negative(pos, c)), None)


def _neg_entity(items, i, rng, pos):
    """Swap one word that grounds the reply in its context (appears in both) for a word from another context."""
    grounded = sorted(_content_words(pos) & _content_words(_ctx_text(items[i])))
    if not grounded:
        return None
    own = _content_words(_ctx_text(items[i])) | _content_words(pos)
    others = sorted({w for j in range(len(items)) if j != i for w in _content_words(_ctx_text(items[j]))} - own)
    if not others:
        return None
    src, dst = rng.choice(grounded), rng.choice(others)
    out = re.sub(rf"\b{re.escape(src)}\b", lambda m: dst.capitalize() if m.group(0)[0].isupper() else dst, pos,
                 flags=re.I)
    return out if out.strip().lower() != pos.strip().lower() else None


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _neg_related(items, i, rng, pos):
    """Same task, different dialogue, most similar context+reply - but not a paraphrase of the true reply."""
    cw, pw = _content_words(_ctx_text(items[i])), _words(pos)
    best, bs = None, 0.0
    for j in range(len(items)):
        if j == i or items[j]["task"] != items[i]["task"] or is_false_negative(pos, items[j]["reply"]):
            continue
        sc = _jacc(cw, _content_words(_ctx_text(items[j]))) + _jacc(pw, _words(items[j]["reply"]))
        if sc > bs:
            best, bs = items[j]["reply"], sc
    return best


def previous_reply(item: dict) -> str | None:
    """Most recent earlier assistant turn of the item's dialogue (>= 2 words, not a false negative of the true
    reply), i.e. what a history-copying model would repeat. None for single-turn items."""
    return next((m["content"] for m in reversed(item.get("msgs", [])) if m.get("role") == "assistant"
                 and len(m["content"].split()) >= 2 and not is_false_negative(item["reply"], m["content"])), None)


def parse_neg_mix(spec: str | None) -> dict | None:
    """CLI spec -> neg_mix. 'original' / '' / None = the original CCRL negatives (mix=None); 'default' =
    DEFAULT_NEG_MIX; otherwise 'type=weight,...' (e.g. 'multi_turn=0.4,context_swap=0.3,generic=0.3')."""
    if spec is None or spec.strip().lower() in ("", "original", "none"):
        return None
    if spec.strip().lower() == "default":
        return dict(DEFAULT_NEG_MIX)
    mix = {}
    for part in spec.split(","):
        name, _, w = part.partition("=")
        name = name.strip()
        if name not in NEGATIVE_TYPES:
            raise ValueError(f"unknown negative type {name!r}; choose from {', '.join(NEGATIVE_TYPES)}")
        try:
            mix[name] = float(w)
        except ValueError:
            raise ValueError(f"weight for {name!r} must be a number, got {w!r}") from None
        if mix[name] < 0:
            raise ValueError(f"weight for {name!r} must be >= 0")
    if not any(v > 0 for v in mix.values()):
        raise ValueError("neg-mix needs at least one positive weight")
    return mix


def _neg_multi_turn(items, i, rng, pos):
    earlier = [m["content"] for m in items[i].get("msgs", []) if m.get("role") == "assistant"]
    rng.shuffle(earlier)
    return next((c for c in earlier if len(c.split()) >= 2 and not is_false_negative(pos, c)), None)


def _neg_generic(items, i, rng, pos):
    pool = GENERIC_REPLIES[:]
    rng.shuffle(pool)
    return next((g for g in pool if not is_false_negative(pos, g)), None)


_NEG_FN = {"context_swap": _neg_context_swap, "emotion_contradict": _neg_emotion, "entity_sub": _neg_entity,
           "related_wrong": _neg_related, "multi_turn": _neg_multi_turn, "generic": _neg_generic}


def build_negatives(items: list[dict], i: int, k: int, rng: random.Random, mix: dict | None = None,
                    with_types: bool = False):
    """True reply first, then up to k typed negatives drawn by the weights in `mix` (default DEFAULT_NEG_MIX).
    A type that cannot produce a negative for this item falls back to context_swap, then generic."""
    mix = DEFAULT_NEG_MIX if mix is None else mix
    bad = set(mix) - set(NEGATIVE_TYPES)
    if bad:
        raise ValueError(f"unknown negative types {sorted(bad)}; choose from {NEGATIVE_TYPES}")
    types = [t for t, w in mix.items() if w > 0]
    weights = [mix[t] for t in types]
    pos = items[i]["reply"]
    out: list[tuple[str, str]] = []
    seen = {pos.strip().lower()}
    tries = 0
    while len(out) < k and tries < 4 * k + 4 and types:
        tries += 1
        t = rng.choices(types, weights)[0]
        for tt in (t, "context_swap", "generic"):
            c = _NEG_FN[tt](items, i, rng, pos)
            if c and c.strip().lower() not in seen:
                seen.add(c.strip().lower())
                out.append((c, tt))
                break
    cands = [pos] + [c for c, _ in out]
    return (cands, ["positive"] + [t for _, t in out]) if with_types else cands


def contrastive_loss(s: torch.Tensor, tau: float, loss: str = "infonce", margin: float = 0.2) -> torch.Tensor:
    """s: scores of one group, s[0] = true reply. infonce | margin (pairwise hinge, mean over negatives) | both."""
    if loss not in ("infonce", "margin", "both"):
        raise ValueError(f"loss must be infonce|margin|both, got {loss!r}")
    parts = []
    if loss in ("infonce", "both"):
        parts.append(-F.log_softmax(s / tau, 0)[0])
    if loss in ("margin", "both"):
        parts.append(F.relu(margin - (s[0] - s[1:])).mean())
    return sum(parts)


def encode_candidate(tok, item: dict, reply: str, seq: int) -> tuple[list[int], list[int]]:
    """Same template and truncation as SFT (fit_chat); loss mask restricted to the FINAL reply."""
    from krishna.training.data import fit_chat
    msgs = item["msgs"] + [{"role": "assistant", "content": reply}]
    ids, mask = fit_chat(tok, msgs, item["task"], item.get("ctx"), seq)
    a_id = tok.special["<ASSISTANT>"]
    last = max((p for p, t in enumerate(ids) if t == a_id), default=-1)
    mask = [m if p > last else 0 for p, m in enumerate(mask)]
    return ids, mask


def score_sequences(model, seqs: list[tuple[list[int], list[int]]], task_ids: list[int], pad_id: int, device,
                    use_task_ids: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (s: length-normalised log-likelihood per sequence, nll_sum, n_tokens)."""
    L = max(len(ids) for ids, _ in seqs)
    X = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    M = torch.zeros((len(seqs), L), dtype=torch.float)
    for r, (ids, mask) in enumerate(seqs):
        X[r, :len(ids)] = torch.tensor(ids)
        M[r, :len(mask)] = torch.tensor(mask, dtype=torch.float)
    X, M = X.to(device), M.to(device)
    tids = torch.tensor(task_ids, device=device) if use_task_ids else None
    logits = model(X[:, :-1], task_ids=tids)["logits"].float()
    logp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), X[:, 1:].reshape(-1),
                            reduction="none").view(len(seqs), -1)
    m = M[:, 1:]
    n = m.sum(1).clamp(min=1.0)
    tok_lp = (logp * m).sum(1)
    return tok_lp / n, -tok_lp, n


def _task_id(task: str) -> int:
    return TASKS.index(task) if task in TASKS else 0


def ccrl_batch_loss(model, tok, items: list[dict], k: int, seq: int, tau: float, lam: float, device,
                    rng: random.Random, mix: dict | None = None, loss: str = "infonce",
                    margin: float = 0.2) -> tuple[torch.Tensor, dict]:
    """mix=None: original negatives (candidates_for); otherwise typed negatives from build_negatives(mix)."""
    seqs, tids, groups = [], [], []
    for i, it in enumerate(items):
        cands = candidates_for(items, i, k, rng) if mix is None else build_negatives(items, i, k, rng, mix)
        start = len(seqs)
        for c in cands:
            ids, mask = encode_candidate(tok, it, c, seq)
            if sum(mask) == 0:
                if c is cands[0]:
                    break          # true reply truncated away: skip this context entirely
                continue
            seqs.append((ids, mask))
            tids.append(_task_id(it["task"]))
        if len(seqs) - start >= 2 and len(seqs) > start:
            groups.append((start, len(seqs)))
        else:
            del seqs[start:]
            del tids[start:]
    if not groups:
        return None, {}
    s, nll, n = score_sequences(model, seqs, tids, tok.pad_id, device)
    pos = torch.tensor([a for a, _ in groups], device=device)
    lm = nll[pos].sum() / n[pos].sum()
    nce, acc = [], 0
    for a, b in groups:
        nce.append(contrastive_loss(s[a:b], tau, loss, margin))
        acc += int(torch.argmax(s[a:b]).item() == 0)
    l_ccrl = torch.stack(nce).mean()
    return lm + lam * l_ccrl, {"lm": float(lm), "ccrl": float(l_ccrl), "rank1": acc / len(groups),
                               "groups": len(groups)}


def removed_context(item: dict) -> dict:
    """Context ablation: the dialogue replaced by one empty user turn (template stays valid), passage dropped."""
    return {**item, "msgs": [{"role": "user", "content": ""}], "ctx": None}


def shuffled_context(item: dict, rng: random.Random) -> dict:
    """Context ablation: same words, order destroyed within every turn (bag-of-words control)."""
    msgs = []
    for m in item["msgs"]:
        w = m["content"].split()
        rng.shuffle(w)
        msgs.append({**m, "content": " ".join(w)})
    return {**item, "msgs": msgs}


@torch.no_grad()
def evaluate_context_sensitivity(model, tok, device, split: str = "val", n: int = 200, k: int = 10,
                                 seq: int = 256, tasks=DEFAULT_TASKS, seed: int = 1, data_dir: Path | None = None,
                                 batch: int = 4) -> dict:
    """Held-out: rank@1 / MRR among k candidates, context-swap gain (`ctx_gain` == `ctx_gain_swapped`, another
    dialogue's context), context-ablation gains (`ctx_gain_removed`: empty message; `ctx_gain_shuffled`: words
    shuffled within each turn), generic-reply preference, LM loss, and history copying:
    `prev_copy_beats_true` = fraction of multi-turn items where the model scores its OWN PREVIOUS reply (the most
    recent earlier assistant turn, repeated verbatim) above the true reply (`n_prev` items had one)."""
    was = model.training
    model.eval()
    items = load_pairs(split, tasks, limit=max(n * 3, 50), seed=seed, data_dir=data_dir)
    rng = random.Random(seed)
    rank1 = mrr = gen1 = 0
    prev1 = n_prev = 0
    gains: list[float] = []
    g_rem: list[float] = []
    g_shf: list[float] = []
    nll_tot = tok_tot = 0.0
    used = 0
    for i, it in enumerate(items):
        if used >= n:
            break
        cands = candidates_for(items, i, k - 1, rng, generic=0)
        gen = [g for g in GENERIC_REPLIES if not is_false_negative(it["reply"], g)]
        other = items[(i + 1 + rng.randrange(len(items) - 1)) % len(items)] if len(items) > 1 else it
        enc = [encode_candidate(tok, it, c, seq) for c in cands]
        if sum(enc[0][1]) == 0 or len(cands) < 2:
            continue
        shuf = encode_candidate(tok, {**it, "msgs": other["msgs"], "ctx": other.get("ctx")}, it["reply"], seq)
        g_enc = [encode_candidate(tok, it, g, seq) for g in gen]
        rem = encode_candidate(tok, removed_context(it), it["reply"], seq)
        wsh = encode_candidate(tok, shuffled_context(it, random.Random(seed * 100003 + i)), it["reply"], seq)
        allseq = [e for e in enc + [shuf] + g_enc + [rem, wsh] if sum(e[1]) > 0]
        if len(allseq) != len(enc) + 1 + len(g_enc) + 2:
            continue
        tid = _task_id(it["task"])
        scores = []
        for b0 in range(0, len(allseq), max(1, batch * k)):
            s, nll, nt = score_sequences(model, allseq[b0:b0 + batch * k], [tid] * len(allseq[b0:b0 + batch * k]),
                                         tok.pad_id, device)
            scores.append(s.float().cpu())
            if b0 == 0:
                nll_tot += float(nll[0])
                tok_tot += float(nt[0])
        s = torch.cat(scores)
        sc, s_shuf, s_gen = s[:len(enc)], s[len(enc)], s[len(enc) + 1:-2]
        g_rem.append(float(sc[0] - s[-2]))
        g_shf.append(float(sc[0] - s[-1]))
        r = int((sc > sc[0]).sum().item()) + 1
        rank1 += int(r == 1)
        mrr += 1.0 / r
        gains.append(float(sc[0] - s_shuf))
        gen1 += int(len(s_gen) > 0 and float(s_gen.max()) > float(sc[0]))
        prev = previous_reply(it)
        if prev is not None:
            pe = encode_candidate(tok, it, prev, seq)
            if sum(pe[1]) > 0:
                sp, _, _ = score_sequences(model, [pe], [tid], tok.pad_id, device)
                n_prev += 1
                prev1 += int(float(sp[0]) > float(sc[0]))
        used += 1
    model.train(was)
    if not used:
        return {"n": 0}
    return {"n": used, "k": k, "rank1": round(rank1 / used, 4), "mrr": round(mrr / used, 4),
            "chance": round(1 / k, 4), "ctx_gain": round(sum(gains) / used, 4),
            "ctx_gain_pos_frac": round(sum(g > 0 for g in gains) / used, 4),
            "ctx_gain_swapped": round(sum(gains) / used, 4),
            "ctx_gain_removed": round(sum(g_rem) / used, 4),
            "ctx_gain_shuffled": round(sum(g_shf) / used, 4),
            "generic_beats_true": round(gen1 / used, 4),
            "prev_copy_beats_true": round(prev1 / n_prev, 4) if n_prev else None, "n_prev": n_prev,
            "lm_loss_true_reply": round(nll_tot / max(tok_tot, 1.0), 4)}


def train_ccrl(init_ckpt: Path, tok, device, out_dir: Path, steps: int = 2000, batch: int = 8, k: int = 4,
               seq: int = 256, lr: float = 5e-5, tau: float = 0.1, lam: float = 1.0, eval_every: int = 250,
               eval_n: int = 150, max_lm_regress: float = 0.05, tasks=DEFAULT_TASKS, n_train: int | None = None,
               seed: int = 1337, log=print, data_dir: Path | None = None, neg_mix: dict | None = None,
               loss: str = "infonce", margin: float = 0.2) -> dict:
    """Joint LM + InfoNCE fine-tuning of the WHOLE model from an SFT checkpoint. Never overwrites `init_ckpt`:
    saves `out_dir/best.pt` only when held-out rank@1 improves AND held-out LM loss stays within
    `max_lm_regress` (relative) of the starting checkpoint."""
    from krishna.model.friendlm import FriendLM
    random.seed(seed)
    torch.manual_seed(seed)
    model, extra = FriendLM.load(init_ckpt, device)
    model.train()
    train = load_pairs("train", tasks, limit=n_train, seed=seed, data_dir=data_dir)
    if len(train) < batch * 2:
        raise RuntimeError(f"only {len(train)} training pairs found in {data_dir or PROCESSED_DIR}/train")
    use_amp = device == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else (torch.float16 if use_amp else None)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    base = evaluate_context_sensitivity(model, tok, device, n=eval_n, seq=seq, tasks=tasks, data_dir=data_dir)
    log(f"[ccrl] before: {base}")
    best, best_eval, hist = -1.0, None, []
    rng = random.Random(seed)
    pos = 0
    out_dir = Path(out_dir)
    for step in range(1, steps + 1):
        if pos + batch > len(train):
            rng.shuffle(train)
            pos = 0
        items = train[pos:pos + batch]
        pos += batch
        with torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False):
            tot, st = ccrl_batch_loss(model, tok, items, k, seq, tau, lam, device, rng, neg_mix, loss, margin)
        if tot is None or not torch.isfinite(tot):
            log(f"[ccrl] step {step}: skipped ({'no usable contexts' if tot is None else 'non-finite loss'})")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(tot).backward()
            scaler.unscale_(opt)
        else:
            tot.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            log(f"[ccrl] step {step}/{steps} loss {float(tot):.4f} lm {st['lm']:.4f} ccrl {st['ccrl']:.4f} "
                f"train-rank1 {st['rank1']:.2f} gnorm {gn:.2f} lr {sched.get_last_lr()[0]:.2e}")
        if step % eval_every == 0 or step == steps:
            ev = evaluate_context_sensitivity(model, tok, device, n=eval_n, seq=seq, tasks=tasks, data_dir=data_dir)
            lm_ok = ev.get("lm_loss_true_reply", 9e9) <= base.get("lm_loss_true_reply", 9e9) * (1 + max_lm_regress)
            hist.append({"step": step, **ev, "lm_ok": lm_ok})
            log(f"[ccrl] eval step {step}: {ev}  lm_ok={lm_ok}")
            if lm_ok and ev.get("rank1", -1) > best and ev.get("rank1", -1) > base.get("rank1", 1.0):
                best, best_eval = ev["rank1"], ev
                model.save(out_dir / "best.pt", extra={**{k_: v for k_, v in extra.items() if k_ != "tokenizer_fp"},
                                                       "stage": "ccrl", "step": step, "init": str(init_ckpt),
                                                       "ccrl": {"tau": tau, "lambda": lam, "k": k, "lr": lr,
                                                                "neg_mix": neg_mix, "loss": loss, "margin": margin},
                                                       "eval_before": base, "eval": ev})
                log(f"[ccrl] saved {out_dir / 'best.pt'}")
    res = {"before": base, "best": best_eval, "history": hist, "accepted": best_eval is not None,
           "out": str(out_dir / "best.pt") if best_eval else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ccrl_report.json").write_text(json.dumps(res, indent=2))
    if best_eval is None:
        log("[ccrl] REJECTED: no checkpoint improved held-out rank@1 without raising LM loss; nothing saved.")
    return res


# ---------------------------------------------------------------- inference-time PMI reranking (KCIN spec 18)
@torch.no_grad()
def rerank_replies(model, tok, msgs: list[dict], candidates: list[str], lam: float = 0.5, task: str = "friendly",
                   ctx: str | None = None, seq: int = 256, device=None) -> list[dict]:
    """Rank candidate replies by  cond - lam * uncond  (length-normalised log-likelihoods):
    cond = s(x, y) with the real dialogue, uncond = s(empty message, y). lam=0 is plain likelihood ranking;
    lam=1 is pointwise mutual information. Generic replies are likely anywhere, so their uncond is high and they
    drop. Returns [{"reply", "score", "cond", "uncond"}] best first; duplicate candidates and candidates whose
    tokens are all truncated away are skipped."""
    device = device or next(model.parameters()).device
    was = model.training
    model.eval()
    item = {"msgs": msgs, "task": task, "ctx": ctx}
    empty = removed_context(item)
    keep, seqs = [], []
    for c in dict.fromkeys(c.strip() for c in candidates if c and c.strip()):
        a, b = encode_candidate(tok, item, c, seq), encode_candidate(tok, empty, c, seq)
        if sum(a[1]) and sum(b[1]):
            keep.append(c)
            seqs += [a, b]
    if not keep:
        model.train(was)
        return []
    s, _, _ = score_sequences(model, seqs, [_task_id(task)] * len(seqs), tok.pad_id, device)
    s = s.float().cpu()
    model.train(was)
    out = [{"reply": c, "cond": float(s[2 * j]), "uncond": float(s[2 * j + 1]),
            "score": float(s[2 * j] - lam * s[2 * j + 1])} for j, c in enumerate(keep)]
    return sorted(out, key=lambda r: -r["score"])


@torch.no_grad()
def generate_contextual(model, tok, msgs: list[dict], n: int = 6, lam: float = 0.5, task: str = "friendly",
                        ctx: str | None = None, gen=None, seed: int = 0, seq: int = 256) -> dict:
    """Sample n replies (different seeds) and return the PMI-reranked best. Pure neural path: no tools/RAG/web.
    Returns {"reply", "ranked", "samples"}; the engine can call this instead of a single generate()."""
    from krishna.inference.generate import GenConfig, generate
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    g = gen or GenConfig(max_new_tokens=64, temperature=0.9)
    ids, _ = tok.encode_chat(msgs, task=task, context=ctx, system=SYSTEM_PROMPT, add_generation_prompt=True)
    banned = {v for k_, v in tok.special.items() if k_ not in ("<END_TURN>", "<EOS>")}
    samples = []
    for j in range(n):
        gj = GenConfig(**{**g.__dict__, "seed": seed * 1009 + j})
        new, _ = generate(model, ids, {tok.end_turn_id, tok.eos_id}, gj, TASK_INDEX.get(task), None, None, banned)
        samples.append(tok.decode(new).strip())
    ranked = rerank_replies(model, tok, msgs, samples, lam=lam, task=task, ctx=ctx, seq=seq)
    return {"reply": ranked[0]["reply"] if ranked else (samples[0] if samples else ""), "ranked": ranked,
            "samples": samples}
