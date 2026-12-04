"""KCIN semantic understanding + concept clustering (KCIN spec sections 2-4) on the SHARED FriendLM backbone.

Everything here reads the hidden states of the same FriendLM backbone that generates text, and every auxiliary
loss back-propagates into that backbone (tests check the gradient on ``backbone.blocks[0]``). Neural-only:
nothing in this module calls SymPy, RAG, web search or an external model.

Reused (not duplicated)
    krishna.brain.semantic   SemanticEncoder (pooled projection head), info_nce, supcon, triplet_semi_hard
    krishna.brain.concepts   ConceptWorld vocabulary / category tree (FINE, COARSE, PARENT, COLOURS ...) used as
                             a labelled probe for cluster purity
    krishna.training.ccrl    load_pairs / encode_candidate / score_sequences for the held-out chat LM-loss gate

Section 2 - semantic objectives (KCINSemantic, semantic_batch_loss)
    NLI 3-way head           MLP on [u; v; |u-v|; u*v] of mean-pooled backbone states (entail/neutral/contradict)
    similarity contrastive   InfoNCE on projected sentence embeddings; entailment/paraphrase = positive, the
                             contradiction/negation of the same premise = hard negative
    STS regression           cos(z1, z2) regressed onto the normalised similarity score (Sentence-BERT style)
    negation margin          cos(a, paraphrase(a)) must exceed cos(a, negation(a)) by a margin
    word-sense (WSD)         contextual TOKEN embeddings of the same surface word in different contexts;
                             supervised contrastive over (word, sense) labels -> same word, different senses,
                             different vectors
    LM retention             next-token loss on the same sentences so fluency is not traded away
Section 3 - data
    load_semantic_pairs      reads datasets/raw/semantic/** (CSV / TSV / JSONL / JSON / parquet) with columns
                             like sentence1/premise, sentence2/hypothesis, gold_label/label, score
    synthetic_nli            built-in generator (synonym substitution, modifier drop, negation, antonym,
                             entity swap, role swap, added detail); some subject-verb combinations are held out of
                             the training split so validation measures composition, not memorisation
    WSD_PROBES               built-in Java/bank/apple style probe set; contexts 0-3 train, 4-5 are held out
Section 4 - concept clustering on LEARNED embeddings
    kmeans / minibatch       sklearn if installed, else a torch k-means++ / Sculley mini-batch implementation
    agglomerative            sklearn if installed, else scipy.cluster.hierarchy (ward / average)
    hdbscan                  sklearn.cluster.HDBSCAN or the hdbscan package; skipped (reported) if neither exists
    SoftPrototypes           trainable prototype matrix, softmax membership, sigmoid multi-concept activation,
                             SwAV-style swapped prediction with Sinkhorn targets on paraphrase pairs
    VectorQuantizer          VQ-VAE codebook, codebook + commitment loss, straight-through estimator,
                             perplexity and dead-code restart
    metrics                  purity, NMI, paraphrase consistency, retrieval recall@1/MRR, WSD accuracy
    visualisation            t-SNE (sklearn, else an exact torch implementation), UMAP if umap-learn is
                             installed, PCA; PNG written with zlib (no matplotlib/PIL needed) + JSON sidecar

Status (be honest)
    implemented  all of the above; unit-tested on tiny CPU models (tests/test_kcin_semantic.py)
    trained      NOT trained on a real checkpoint by the session that wrote this file (GPU was busy). Run
                 train_semantic / train_clustering to train; they never overwrite the init checkpoint and save
                 only when held-out metrics improve without the held-out LM loss regressing.
    validated    only by unit tests (gradient flow, loss decrease, data parsing, gate behaviour); no benchmark
                 numbers are claimed here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import struct
import zlib
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.brain import concepts as BC
from krishna.brain.semantic import SemanticEncoder, info_nce, supcon
from krishna.config import CKPT_DIR, RAW_DIR, ROOT

NLI_LABELS = ("entailment", "neutral", "contradiction")
SEMANTIC_RAW = RAW_DIR / "semantic"
RUNS_DIR = ROOT / "runs"
_LABEL_MAP = {"entailment": 0, "entails": 0, "entail": 0, "neutral": 1, "contradiction": 2, "contradict": 2,
              "contradicts": 2, "0": 0, "1": 1, "2": 2}

# ====================================================================== synthetic NLI / STS generator
# (word, synonym) for paraphrase; verbs are (3rd person, base form, synonym 3rd person)
_PEOPLE = [("man", "guy"), ("woman", "lady"), ("child", "kid"), ("doctor", "physician"), ("student", "pupil"),
           ("teacher", "instructor"), ("farmer", "grower"), ("chef", "cook")]
_ADJ = [("big", "large"), ("small", "little"), ("happy", "glad"), ("fast", "quick"), ("old", "elderly"),
        ("angry", "furious"), ("tired", "exhausted"), ("rich", "wealthy")]
_ANTONYM = {"big": "small", "small": "big", "happy": "sad", "fast": "slow", "old": "young", "angry": "calm",
            "tired": "energetic", "rich": "poor"}
_VERBS_OBJ = [("buys", "buy", "purchases"), ("repairs", "repair", "fixes"), ("paints", "paint", "colors"),
              ("opens", "open", "unlocks"), ("cleans", "clean", "washes"), ("sells", "sell", "trades")]
_VERBS_PER = [("helps", "help", "assists"), ("calls", "call", "phones"), ("watches", "watch", "observes"),
              ("follows", "follow", "trails"), ("thanks", "thank", "praises"), ("visits", "visit", "sees")]
_THINGS = [("car", "automobile"), ("house", "home"), ("bicycle", "bike"), ("door", "entrance"),
           ("boat", "ship"), ("phone", "telephone"), ("table", "desk"), ("window", "pane")]
_DETAILS = ["in the park", "at night", "near the station", "with a smile", "on Sunday", "after lunch"]


def _heldout_combo(subj: str, verb: str) -> bool:
    """Subject-verb combinations reserved for validation/test (never generated for the train split)."""
    return int(hashlib.md5(f"{subj}|{verb}".encode()).hexdigest(), 16) % 5 == 0


def _render(s: dict, syn: set[str] = frozenset(), drop_adj: bool = False, neg: bool = False,
            antonym: bool = False, detail: str | None = None) -> str:
    subj = s["subj"][1] if "subj" in syn else s["subj"][0]
    adj = s["adj"][1] if "adj" in syn else s["adj"][0]
    if antonym:
        adj = _ANTONYM[s["adj"][0]]
    obj = s["obj"][1] if "obj" in syn else s["obj"][0]
    verb = s["verb"][2] if "verb" in syn else s["verb"][0]
    if neg:
        verb = f"does not {s['verb'][1]}"
    np_ = f"the {subj}" if drop_adj else f"the {adj} {subj}"
    out = f"{np_} {verb} the {obj}" + (f" {detail}" if detail else "")
    return out[0].upper() + out[1:] + "."


def _scene(r: random.Random, split: str) -> dict:
    for _ in range(1000):
        subj, adj = r.choice(_PEOPLE), r.choice(_ADJ)
        person_obj = r.random() < 0.5
        verb = r.choice(_VERBS_PER if person_obj else _VERBS_OBJ)
        if _heldout_combo(subj[0], verb[0]) == (split != "train"):
            break
    obj = r.choice([p for p in _PEOPLE if p != subj]) if person_obj else r.choice(_THINGS)
    return {"subj": subj, "adj": adj, "verb": verb, "obj": obj, "person_obj": person_obj}


def synthetic_nli(n: int, split: str = "train", seed: int = 0) -> list[dict]:
    """Labelled premise/hypothesis pairs with a similarity score in [0, 1].

    Kinds and labels (SNLI conventions: both sentences describe the same scene):
      paraphrase   synonym substitution in 1-3 slots     entailment     1.00
      generalise   drop the adjective                    entailment     0.80
      detail       add an unsupported detail             neutral        0.60
      role_swap    swap the two people                   neutral        0.45
      negation     "does not <verb>"                     contradiction  0.20
      antonym      adjective -> antonym                  contradiction  0.30
      entity_swap  a different subject does it           contradiction  0.25
    Entailment items carry ``hard_neg`` = the negation of the premise (used by the contrastive/margin losses).
    """
    r = random.Random(f"{seed}|{split}")
    kinds = ["paraphrase", "generalise", "detail", "role_swap", "negation", "antonym", "entity_swap"]
    out = []
    while len(out) < n:
        s = _scene(r, split)
        kind = r.choice(kinds)
        prem = _render(s)
        neg = _render(s, neg=True)
        if kind == "paraphrase":
            syn = set(r.sample(["subj", "adj", "verb", "obj"], r.randint(1, 3)))
            item = {"s2": _render(s, syn=syn), "label": 0, "score": 1.0, "hard_neg": neg}
        elif kind == "generalise":
            item = {"s2": _render(s, drop_adj=True), "label": 0, "score": 0.8, "hard_neg": neg}
        elif kind == "detail":
            item = {"s2": _render(s, detail=r.choice(_DETAILS)), "label": 1, "score": 0.6}
        elif kind == "role_swap":
            if not s["person_obj"]:
                continue
            sw = {**s, "subj": s["obj"], "obj": s["subj"]}
            item = {"s2": _render(sw), "label": 1, "score": 0.45}
        elif kind == "negation":
            item = {"s2": neg, "label": 2, "score": 0.2}
        elif kind == "antonym":
            item = {"s2": _render(s, antonym=True), "label": 2, "score": 0.3}
        else:
            other = r.choice([p for p in _PEOPLE if p not in (s["subj"], s["obj"])])
            item = {"s2": _render({**s, "subj": other}), "label": 2, "score": 0.25}
        out.append({"s1": prem, "kind": kind, "source": "synthetic", **item})
    return out


# ====================================================================== real NLI / STS loader
_S1 = ("sentence1", "premise", "sentence_a", "sentence_A", "text1", "s1", "question1", "text_a")
_S2 = ("sentence2", "hypothesis", "sentence_b", "sentence_B", "text2", "s2", "question2", "text_b")
_LAB = ("gold_label", "label", "labels", "entailment_judgment", "entailment_label")
_SCORE = ("score", "similarity_score", "relatedness_score", "similarity", "sts_score")


def _pick(row: dict, keys) -> object:
    low = {str(k).lower(): v for k, v in row.items()}
    for k in keys:
        if k.lower() in low and low[k.lower()] not in (None, ""):
            return low[k.lower()]
    return None


def _split_of(path: Path) -> str | None:
    name = path.as_posix().lower()
    for key, sp in (("train", "train"), ("dev", "val"), ("valid", "val"), ("val", "val"), ("matched", "val"),
                    ("test", "test")):
        if key in path.name.lower():
            return sp
    # Only the folder that holds the file counts: checking the whole absolute path sent every pair under e.g.
    # .../test_x/... or C:/dev/... to one split (audit 2026-12-04).
    parent = path.parent.name.lower()
    return "test" if parent.startswith("test") else ("val" if parent.startswith(("dev", "val")) else None)


def _rows(path: Path) -> Iterable[dict]:
    suf = path.suffix.lower()
    if suf in (".jsonl", ".ndjson"):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    yield r
    elif suf == ".json":
        txt = path.read_text(encoding="utf-8", errors="replace").strip()
        if txt.startswith("["):
            try:
                yield from (r for r in json.loads(txt) if isinstance(r, dict))
            except ValueError:
                return
        else:
            for line in txt.splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    yield r
    elif suf in (".csv", ".tsv", ".txt"):
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            head = fh.readline()
            fh.seek(0)
            delim = "\t" if (suf != ".csv" or head.count("\t") > head.count(",")) else ","
            quoting = csv.QUOTE_NONE if delim == "\t" else csv.QUOTE_MINIMAL
            csv.field_size_limit(10_000_000)
            yield from csv.DictReader(fh, delimiter=delim, quoting=quoting)
    elif suf == ".parquet":
        try:
            import pandas as pd
            yield from pd.read_parquet(path).to_dict("records")
        except Exception:          # no parquet engine installed: skip the file, other formats still load
            return


_STSB_FILE = re.compile(r"^sts-(train|dev|test)\.csv$", re.I)


def _parse_stsb(path: Path) -> list[dict]:
    """The STS benchmark ships HEADERLESS tab-separated rows (genre, file, year, id, score, s1, s2[, sources]) with
    unescaped quotes, so header-based column detection found no pairs (0 of 8,628 before 2026-12-04)."""
    out = []
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 7:
                continue
            try:
                score = max(0.0, min(1.0, float(row[4]) / 5.0))
            except ValueError:
                continue
            s1, s2 = row[5].strip(), row[6].strip()
            if s1 and s2:
                out.append({"s1": s1, "s2": s2, "label": None, "score": score, "source": path.name})
    return out


def _parse_file(path: Path) -> list[dict]:
    if _STSB_FILE.match(path.name):
        return _parse_stsb(path)
    raw = []
    for row in _rows(path):
        s1, s2 = _pick(row, _S1), _pick(row, _S2)
        if not isinstance(s1, str) or not isinstance(s2, str) or not s1.strip() or not s2.strip():
            continue
        raw.append((s1.strip(), s2.strip(), _pick(row, _LAB), _pick(row, _SCORE)))
    if not raw:
        return []
    # file / dataset-folder name only: "sts" also occurs in unrelated folder names (tests, posts, contests)
    nm = f"{path.parent.name}/{path.name}".lower()
    is_sts = "sts" in nm or "sick" in nm
    labs = [x[2] for x in raw if x[2] is not None]

    def _num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    nums = [_num(v) for v in labs]
    label_is_score = bool(labs) and all(v is not None for v in nums) and (
        is_sts or any(v != int(v) or v > 2 or v < -1 for v in nums))
    out = []
    for s1, s2, lab, sc in raw:
        label, score = None, _num(sc)
        if lab is not None:
            if label_is_score:
                score = _num(lab) if score is None else score
            else:
                key = str(lab).strip().lower()
                if key.endswith(".0"):
                    key = key[:-2]
                label = _LABEL_MAP.get(key)
        if label is None and score is None:
            continue                                     # '-' / -1 = no annotator consensus: dropped
        out.append({"s1": s1, "s2": s2, "label": label, "score": score, "source": path.name})
    scores = [o["score"] for o in out if o["score"] is not None]
    if scores and max(scores) > 1.0:                      # 0-5 STS scale -> [0, 1]
        top = 5.0 if max(scores) <= 5.0 else max(scores)
        for o in out:
            if o["score"] is not None:
                o["score"] = max(0.0, min(1.0, o["score"] / top))
    return out


def _attach_hard_negatives(items: list[dict]) -> None:
    """SNLI/MNLI give one premise several hypotheses: an entailed one gets the contradicted one as hard_neg."""
    contra: dict[str, str] = {}
    for it in items:
        if it.get("label") == 2:
            contra.setdefault(it["s1"], it["s2"])
    for it in items:
        if it.get("label") == 0 and "hard_neg" not in it and it["s1"] in contra:
            it["hard_neg"] = contra[it["s1"]]


def load_semantic_pairs(split: str = "train", root: Path | None = None, limit: int | None = None,
                        seed: int = 0) -> list[dict]:
    """All NLI/STS pairs under ``root`` (default datasets/raw/semantic) for ``split`` (train | val | test).
    Files without a split marker in their name are split deterministically by hashing the first sentence
    (90/5/5), so no sentence pair is shared between splits."""
    root = Path(root or SEMANTIC_RAW)
    if not root.exists():
        return []
    out: list[dict] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt",
                                                        ".parquet"):
            continue
        sp = _split_of(p)
        for it in _parse_file(p):
            if sp is None:
                h = int(hashlib.md5(it["s1"].encode("utf-8", "replace")).hexdigest(), 16) % 20
                it_sp = "val" if h == 0 else ("test" if h == 1 else "train")
            else:
                it_sp = sp
            if it_sp == split:
                out.append(it)
    _attach_hard_negatives(out)
    random.Random(seed).shuffle(out)
    return out[:limit] if limit else out


def get_pairs(split: str, n: int, seed: int = 0, root: Path | None = None, synthetic_frac: float = 0.0,
              log=None) -> list[dict]:
    """Real pairs if any exist under ``root``; otherwise (or for ``synthetic_frac`` of them) the built-in
    synthetic generator, so training always works without downloads."""
    real = load_semantic_pairs(split, root, limit=n, seed=seed)
    n_syn = n - len(real) if not real else int(round(n * synthetic_frac))
    if log:
        log(f"[kcin-semantic] {split}: {len(real)} real pairs + {n_syn} synthetic")
    out = real[: n - n_syn] + synthetic_nli(n_syn, split if split != "train" else "train", seed)
    random.Random(seed + 1).shuffle(out)
    return out


# ====================================================================== word-sense probe set
# word -> sense -> [(left context, right context)]; sentence = f"{left} {word} {right}". Same lower-case surface
# form in every sense so only the CONTEXT can tell the senses apart. Contexts 0-3 train, 4-5 held out.
WSD_PROBES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "bank": {"river": [("We sat on the grassy", "of the river and fished."),
                       ("The canoe drifted toward the muddy", "after the flood."),
                       ("Ducks were nesting along the", "near the water."),
                       ("He pulled the boat onto the", "of the stream."),
                       ("Erosion wore away the steep", "of the creek."),
                       ("Frogs croaked from the reedy", "by the lake.")],
             "finance": [("I deposited my salary at the", "this morning."),
                         ("She asked the", "for a loan to buy a house."),
                         ("The", "charged a fee on my savings account."),
                         ("He withdrew cash from the", "before it closed."),
                         ("The robbers broke into the", "vault and stole money."),
                         ("My", "approved the mortgage application.")]},
    "apple": {"fruit": [("She ate a crunchy red", "after lunch."), ("He baked an", "pie with cinnamon."),
                        ("The", "tree in the orchard was full of fruit."), ("I sliced a juicy", "for the salad."),
                        ("A ripe", "fell from the branch."), ("We picked a sweet green", "at the farm.")],
              "company": [("The new phone was announced by", "at its keynote."),
                          ("Shares of", "rose after the earnings report."),
                          ("He works as an engineer at", "in California."), ("The laptop from", "runs macOS."),
                          ("Investors expect", "to release a new tablet."),
                          ("The chief executive of", "spoke about the product launch.")]},
    "java": {"coffee": [("I brewed a hot cup of", "with milk."), ("This dark roast", "smells of chocolate."),
                        ("He ordered a strong", "at the cafe."), ("Pour me some", "and a donut."),
                        ("The barista served fresh", "in a mug."), ("Nothing beats morning", "before work.")],
             "programming": [("She wrote the server in", "using classes and threads."),
                             ("The", "compiler reported a syntax error."),
                             ("He installed the", "runtime to run the program."),
                             ("Our backend code is", "with Spring."),
                             ("The", "virtual machine executes bytecode."),
                             ("I am learning", "programming and object oriented design.")]},
    "python": {"snake": [("The", "coiled around the branch in the jungle."), ("A huge", "swallowed a rat at the zoo."),
                         ("The zookeeper fed the", "a live rat."), ("A", "is a large constricting snake."),
                         ("We saw a", "slither through the grass."), ("The hungry", "squeezed its prey.")],
               "programming": [("I wrote a", "script to parse the file."),
                               ("She imports numpy in", "for data analysis."),
                               ("The", "interpreter raised an exception."),
                               ("Install the package with pip for", "version three."),
                               ("Our machine learning code uses", "and pytorch."),
                               ("He fixed the indentation error in his", "function.")]},
    "bat": {"animal": [("A", "flew out of the cave at dusk."), ("The vampire", "hung upside down to sleep."),
                       ("The", "uses echolocation to hunt insects."),
                       ("A tiny", "with leathery wings circled the barn."),
                       ("We heard a", "squeak in the attic at night."), ("The nocturnal", "caught a moth.")],
            "sports": [("He swung the wooden", "and hit a home run."), ("The cricket player gripped his", "tightly."),
                       ("She bought a new baseball", "for practice."), ("The batter dropped the", "and ran to first base."),
                       ("A cracked", "is not allowed in the match."), ("He tapped the", "on the crease.")]},
    "mouse": {"animal": [("The cat chased a small grey", "into the hole."), ("A", "nibbled the cheese in the kitchen."),
                         ("The field", "built a nest of straw."), ("We set a trap for the", "in the pantry."),
                         ("A frightened", "ran under the fridge."), ("The lab", "ran through the maze for food.")],
              "computer": [("Click the left", "button to open the file."), ("My wireless", "needs new batteries."),
                           ("Move the", "cursor over the icon."), ("He plugged the USB", "into the laptop."),
                           ("Scroll down with the", "wheel."), ("The optical", "glides across the desk pad.")]},
    "crane": {"bird": [("A white", "waded in the marsh catching fish."),
                       ("The", "spread its long wings and flew south."),
                       ("We watched a whooping", "in the wetland."), ("The tall", "stood on one leg by the pond."),
                       ("A migrating", "honked over the lake."), ("The", "built a nest of reeds by the lake.")],
              "machine": [("The construction", "lifted steel beams onto the tower."),
                          ("A tower", "loaded containers onto the ship."), ("The", "operator lowered the heavy load."),
                          ("They used a", "to move the concrete slab."),
                          ("The giant", "on the building site rotated slowly."),
                          ("The", "hoisted the bridge section with cables.")]},
}
WSD_TRAIN_IDX, WSD_EVAL_IDX = (0, 1, 2, 3), (4, 5)


def wsd_items(which: str = "train") -> list[dict]:
    """[{left, word, right, label, word_id, sense}] for the train (contexts 0-3) or eval (4-5) part."""
    idx = WSD_TRAIN_IDX if which == "train" else WSD_EVAL_IDX if which == "eval" else WSD_TRAIN_IDX + WSD_EVAL_IDX
    out, lab = [], 0
    for wi, (word, senses) in enumerate(WSD_PROBES.items()):
        for sense, ctxs in senses.items():
            for i in idx:
                left, right = ctxs[i]
                out.append({"left": left, "word": word, "right": right, "label": lab, "word_id": wi,
                            "sense": sense, "text": f"{left} {word} {right}"})
            lab += 1
    return out


# ====================================================================== ConceptWorld paraphrases (reuses brain.concepts)
_CONCEPT_TEMPLATES = ["I saw a {s} {c} {f} near the {h}.", "There is a {c} {f} in the {h}, and it is {s}.",
                      "A {s} {f}, {c} in colour, was spotted in the {h}.", "Near the {h} I noticed a {s}, {c} {f}.",
                      "In the {h} there was a {c} {f} that looked {s}."]


def concept_paraphrases(n: int, seed: int = 0, heldout: bool = False) -> list[dict]:
    """Pairs of sentences describing the SAME ConceptWorld object with two different templates.
    Labels: fine category, coarse category (from brain.concepts.TREE)."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        while True:
            f, col = r.choice(BC.FINE), r.choice(BC.COLOURS)
            if ((col, f) in BC.HELDOUT_PAIRS) == heldout:
                break
        size, hab = r.choice(BC.SIZES), r.choice(BC.HABITATS)
        ta, tb = r.sample(_CONCEPT_TEMPLATES, 2)
        out.append({"a": ta.format(s=size, c=col, f=f, h=hab), "b": tb.format(s=size, c=col, f=f, h=hab),
                    "fine": BC.FINE.index(f), "coarse": BC.COARSE.index(BC.PARENT[f])})
    return out


# ====================================================================== the semantic module
def _encode_rows(tok, rows: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), tok.pad_id, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    ids = ids.to(device)
    return ids, ids != tok.pad_id


class KCINSemantic(nn.Module):
    """Semantic heads on the shared backbone. ``enc`` is brain.semantic.SemanticEncoder (its ``proj`` is the
    sentence-embedding head); the backbone is ``enc.model`` and is trained jointly unless frozen by the caller."""

    def __init__(self, model, tok, dim: int = 128, max_len: int = 64):
        super().__init__()
        self.enc = SemanticEncoder(model, tok, dim, max_len)
        d = model.cfg.d_model
        self.tok, self.max_len, self.dim = tok, max_len, dim
        self.nli = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 3))
        self.tok_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dim))

    @property
    def model(self):
        return self.enc.model

    @property
    def device(self):
        return next(self.enc.proj.parameters()).device

    # ------------------------------------------------------------ forward pieces
    def run(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.model(ids, return_hidden=True)
        return o["hidden"].float(), o["logits"]

    def sentences(self, texts: list[str]) -> dict:
        rows = [[self.tok.bos_id] + self.tok.encode(t)[: self.max_len - 1] for t in texts]
        ids, mask = _encode_rows(self.tok, rows, self.device)
        h, logits = self.run(ids)
        m = mask.float().unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return {"ids": ids, "mask": mask, "hidden": h, "logits": logits, "pooled": pooled,
                "z": F.normalize(self.enc.proj(pooled), dim=-1)}

    def nli_logits(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.nli(torch.cat([u, v, (u - v).abs(), u * v], -1))

    def word_rows(self, items: list[dict]) -> tuple[list[list[int]], list[tuple[int, int]]]:
        """Token ids with the exact span of the target word (built by concatenation so the span is exact)."""
        rows, spans = [], []
        for it in items:
            left = self.tok.encode(it["left"]) if it["left"] else []
            word = self.tok.encode((" " if it["left"] else "") + it["word"])
            right = self.tok.encode((" " if it["right"][:1].isalnum() else "") + it["right"]) if it["right"] else []
            r = ([self.tok.bos_id] + left + word + right)[: self.max_len]
            a = 1 + len(left)
            b = min(a + len(word), len(r))
            rows.append(r)
            spans.append((a, max(b, a + 1)))
        return rows, spans

    def token_embeddings(self, items: list[dict], project: bool = True) -> dict:
        rows, spans = self.word_rows(items)
        ids, mask = _encode_rows(self.tok, rows, self.device)
        h, logits = self.run(ids)
        sel = torch.zeros(h.shape[:2], device=h.device)
        for i, (a, b) in enumerate(spans):
            sel[i, a:b] = 1.0
        e = (h * sel.unsqueeze(-1)).sum(1) / sel.sum(1, keepdim=True).clamp(min=1.0)
        z = F.normalize(self.tok_proj(e) if project else e, dim=-1)
        return {"z": z, "raw": e, "ids": ids, "mask": mask, "logits": logits}

    @torch.no_grad()
    def embed(self, texts: list[str], batch: int = 64, raw: bool = False) -> torch.Tensor:
        was = self.training
        self.eval()
        out = [self.sentences(texts[i:i + batch])["pooled" if raw else "z"].float().cpu()
               for i in range(0, len(texts), batch)]
        self.train(was)
        return torch.cat(out) if out else torch.zeros(0, self.dim)

    def heads_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("enc.model.")}

    def load_heads(self, state: dict) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("enc.model.")]
        if bad or unexpected:
            raise RuntimeError(f"KCIN semantic heads mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")


def lm_loss(ids: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Next-token loss on the same sentences (retention term)."""
    lg = logits[:, :-1].float()
    tgt = ids[:, 1:].masked_fill(~mask[:, 1:], -100)
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100)


DEFAULT_WEIGHTS = {"nli": 1.0, "sim": 1.0, "sts": 1.0, "neg": 0.5, "wsd": 0.5, "lm": 0.2}


def semantic_batch_loss(sem: KCINSemantic, items: list[dict], wsd: list[dict] | None = None,
                        weights: dict | None = None, tau: float = 0.05, margin: float = 0.2
                        ) -> tuple[torch.Tensor, dict]:
    """One forward over premises + hypotheses + hard negatives, one over the WSD contexts.
    Returns (total loss, per-term floats). Terms with no eligible items in the batch are skipped."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    dev = sem.device
    B = len(items)
    hn_idx = [i for i, it in enumerate(items) if it.get("hard_neg")]
    texts = [it["s1"] for it in items] + [it["s2"] for it in items] + [items[i]["hard_neg"] for i in hn_idx]
    o = sem.sentences(texts)
    u, v = o["pooled"][:B], o["pooled"][B:2 * B]
    z1, z2, zn = o["z"][:B], o["z"][B:2 * B], o["z"][2 * B:]
    terms: dict[str, torch.Tensor] = {}
    lab = torch.tensor([it["label"] if it.get("label") is not None else -100 for it in items], device=dev)
    if (lab >= 0).any() and w["nli"]:
        lg = sem.nli_logits(u, v)
        terms["nli"] = F.cross_entropy(lg, lab, ignore_index=-100)
        terms["_nli_acc"] = ((lg.argmax(-1) == lab).float()[lab >= 0].mean()).detach()
    pos = [i for i, it in enumerate(items) if it.get("label") == 0 or (it.get("label") is None and
                                                                       (it.get("score") or 0) >= 0.8)]
    if len(pos) >= 2 and w["sim"]:
        p = torch.tensor(pos, device=dev)
        hard = zn if len(hn_idx) else None
        terms["sim"] = 0.5 * (info_nce(z1[p], z2[p], hard, tau) + info_nce(z2[p], z1[p], None, tau))
    sc = [(i, it["score"]) for i, it in enumerate(items) if it.get("score") is not None]
    if sc and w["sts"]:
        ii = torch.tensor([i for i, _ in sc], device=dev)
        tgt = torch.tensor([s for _, s in sc], device=dev, dtype=torch.float)
        terms["sts"] = F.mse_loss((z1[ii] * z2[ii]).sum(-1), tgt)
    if hn_idx and w["neg"]:
        ii = torch.tensor(hn_idx, device=dev)
        terms["neg"] = F.relu((z1[ii] * zn).sum(-1) - (z1[ii] * z2[ii]).sum(-1) + margin).mean()
    if w["lm"]:
        terms["lm"] = lm_loss(o["ids"], o["logits"], o["mask"])
    if wsd and w["wsd"]:
        t = sem.token_embeddings(wsd)
        wl = torch.tensor([x["label"] for x in wsd], device=dev)
        terms["wsd"] = supcon(t["z"], wl, tau=0.1)
    total = sum(w[k] * v for k, v in terms.items() if not k.startswith("_"))
    return total, {k: float(v) for k, v in terms.items()}


# ====================================================================== metrics
def purity(assign, labels) -> float:
    a, y = np.asarray(assign), np.asarray(labels)
    keep = a >= 0                                    # HDBSCAN noise (-1) is not credited to any cluster
    if not keep.any():
        return 0.0
    tot = 0
    for c in np.unique(a[keep]):
        tot += np.bincount(y[a == c]).max()
    return float(tot / len(a))


def nmi(assign, labels) -> float:
    a, y = np.asarray(assign), np.asarray(labels)
    n = len(a)
    _, ai = np.unique(a, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    C = np.zeros((ai.max() + 1, yi.max() + 1))
    np.add.at(C, (ai, yi), 1)
    P = C / n
    pa, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    mi = float((P[nz] * np.log(P[nz] / (pa @ py)[nz])).sum())
    ha = -float((pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hy = -float((py[py > 0] * np.log(py[py > 0])).sum())
    return mi / max(math.sqrt(ha * hy), 1e-12) if ha > 0 and hy > 0 else 0.0


def paraphrase_consistency(assign_a, assign_b) -> float:
    a, b = np.asarray(assign_a), np.asarray(assign_b)
    return float((a == b).mean()) if len(a) else 0.0


def retrieval_metrics(q: torch.Tensor, d: torch.Tensor) -> dict:
    """q[i] should retrieve d[i] among all d (cosine; inputs normalised)."""
    sim = q @ d.T
    ranks = (sim > sim.diag()[:, None]).sum(1) + 1
    return {"recall@1": round(float((ranks == 1).float().mean()), 4),
            "recall@5": round(float((ranks <= 5).float().mean()), 4),
            "mrr": round(float((1.0 / ranks.float()).mean()), 4), "n": len(q)}


def _spearman(a, b) -> float:
    try:
        from scipy.stats import spearmanr
        r = spearmanr(a, b).correlation
        return float(r) if r == r else 0.0
    except ImportError:
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])


def wsd_accuracy(train_z: torch.Tensor, train_lab, eval_z: torch.Tensor, eval_lab, eval_word, train_word) -> float:
    """Nearest sense centroid, restricted to the senses of the SAME word (chance = 1 / #senses = 0.5)."""
    tl, el = torch.as_tensor(train_lab), torch.as_tensor(eval_lab)
    tw, ew = torch.as_tensor(train_word), torch.as_tensor(eval_word)
    labs = tl.unique()
    cent = F.normalize(torch.stack([train_z[tl == l].mean(0) for l in labs]), dim=-1)
    cword = torch.stack([tw[tl == l][0] for l in labs])
    sim = F.normalize(eval_z, dim=-1) @ cent.T
    sim = sim.masked_fill(ew[:, None] != cword[None, :], float("-inf"))
    pred = labs[sim.argmax(1)]
    return float((pred == el).float().mean())


@torch.no_grad()
def semantic_metrics(sem: KCINSemantic, pairs: list[dict], batch: int = 64) -> dict:
    """Held-out NLI accuracy, retrieval of entailed hypotheses, STS Spearman, negation separation, WSD."""
    was = sem.training
    sem.eval()
    res: dict = {}
    s1 = [p["s1"] for p in pairs]
    s2 = [p["s2"] for p in pairs]
    U, V, Z1, Z2 = [], [], [], []
    for i in range(0, len(pairs), batch):
        a, b = sem.sentences(s1[i:i + batch]), sem.sentences(s2[i:i + batch])
        U.append(a["pooled"]), V.append(b["pooled"]), Z1.append(a["z"]), Z2.append(b["z"])
    if pairs:
        U, V, Z1, Z2 = torch.cat(U), torch.cat(V), torch.cat(Z1), torch.cat(Z2)
        lab = torch.tensor([p["label"] if p.get("label") is not None else -1 for p in pairs], device=U.device)
        if (lab >= 0).any():
            pred = sem.nli_logits(U, V).argmax(-1)
            ok = lab >= 0
            res["nli_acc"] = round(float((pred[ok] == lab[ok]).float().mean()), 4)
            res["nli_per_class"] = {NLI_LABELS[c]: round(float((pred[lab == c] == c).float().mean()), 4)
                                    for c in range(3) if (lab == c).any()}
            res["nli_n"] = int(ok.sum())
        ent = [i for i, p in enumerate(pairs) if p.get("label") == 0 or (p.get("label") is None and
                                                                         (p.get("score") or 0) >= 0.8)]
        if len(ent) >= 2:
            ii = torch.tensor(ent, device=Z1.device)
            res["retrieval"] = retrieval_metrics(Z1[ii], Z2[ii])
        sc = [(i, p["score"]) for i, p in enumerate(pairs) if p.get("score") is not None]
        if len(sc) >= 3:
            cos = (Z1 * Z2).sum(-1).cpu().numpy()
            res["sts_spearman"] = round(_spearman([cos[i] for i, _ in sc], [s for _, s in sc]), 4)
        hn = [i for i, p in enumerate(pairs) if p.get("hard_neg")]
        if hn:
            zn = torch.cat([sem.sentences([pairs[i]["hard_neg"] for i in hn[j:j + batch]])["z"]
                            for j in range(0, len(hn), batch)])
            ii = torch.tensor(hn, device=Z1.device)
            gap = (Z1[ii] * Z2[ii]).sum(-1) - (Z1[ii] * zn).sum(-1)
            res["negation_gap"] = round(float(gap.mean()), 4)
            res["negation_gap_pos_frac"] = round(float((gap > 0).float().mean()), 4)
    tr, ev = wsd_items("train"), wsd_items("eval")
    for name, proj in (("wsd_acc", True), ("wsd_acc_raw", False)):
        tz = sem.token_embeddings(tr, project=proj)["z"].cpu()
        ez = sem.token_embeddings(ev, project=proj)["z"].cpu()
        res[name] = round(wsd_accuracy(tz, [x["label"] for x in tr], ez, [x["label"] for x in ev],
                                       [x["word_id"] for x in ev], [x["word_id"] for x in tr]), 4)
    res["wsd_chance"] = 0.5
    sem.train(was)
    return res


def semantic_score(m: dict) -> float:
    """Single gate number: mean of NLI accuracy, retrieval recall@1 and WSD accuracy (those present)."""
    parts = [m.get("nli_acc"), (m.get("retrieval") or {}).get("recall@1"), m.get("wsd_acc")]
    parts = [p for p in parts if p is not None]
    return float(sum(parts) / len(parts)) if parts else 0.0


# ====================================================================== clustering: classic algorithms
def _np(X) -> np.ndarray:
    return X.detach().float().cpu().numpy() if torch.is_tensor(X) else np.asarray(X, dtype=np.float32)


def kmeans(X, k: int, seed: int = 0, minibatch: bool = False, iters: int = 100, batch: int = 256
           ) -> tuple[np.ndarray, np.ndarray, str]:
    """(labels, centers, backend). sklearn KMeans / MiniBatchKMeans if installed, else torch k-means++."""
    Xn = _np(X)
    k = max(1, min(k, len(Xn)))
    try:
        from sklearn.cluster import KMeans, MiniBatchKMeans
        m = (MiniBatchKMeans(k, batch_size=batch, random_state=seed, n_init=3) if minibatch
             else KMeans(k, random_state=seed, n_init=4)).fit(Xn)
        return m.labels_.astype(int), m.cluster_centers_, "sklearn"
    except ImportError:
        pass
    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(Xn).double()
    n = len(Xt)
    C = Xt[torch.randint(n, (1,), generator=g)]
    for _ in range(1, k):                                            # k-means++ seeding
        d2 = torch.cdist(Xt, C).min(1).values.pow(2)
        p = d2 / d2.sum() if d2.sum() > 0 else torch.full((n,), 1.0 / n, dtype=torch.double)
        C = torch.cat([C, Xt[torch.multinomial(p, 1, generator=g)]])
    if minibatch:                                                    # Sculley 2010 per-centre learning rates
        counts = torch.zeros(k, dtype=torch.double)
        for _ in range(iters):
            b = Xt[torch.randint(n, (min(batch, n),), generator=g)]
            a = torch.cdist(b, C).argmin(1)
            for j in range(len(b)):
                c = int(a[j])
                counts[c] += 1
                C[c] += (b[j] - C[c]) / counts[c]
    else:
        for _ in range(iters):
            a = torch.cdist(Xt, C).argmin(1)
            newC = torch.stack([Xt[a == c].mean(0) if (a == c).any() else C[c] for c in range(k)])
            if torch.allclose(newC, C):
                break
            C = newC
    lab = torch.cdist(Xt, C).argmin(1)
    return lab.numpy().astype(int), C.float().numpy(), "torch"


def agglomerative(X, k: int, method: str = "ward") -> tuple[np.ndarray, str]:
    Xn = _np(X)
    k = max(1, min(k, len(Xn)))
    try:
        from sklearn.cluster import AgglomerativeClustering
        return AgglomerativeClustering(n_clusters=k, linkage=method).fit_predict(Xn).astype(int), "sklearn"
    except ImportError:
        from scipy.cluster.hierarchy import fcluster, linkage
        Z = linkage(Xn.astype(np.float64), method=method)
        return (fcluster(Z, k, criterion="maxclust") - 1).astype(int), "scipy"


def hdbscan(X, min_cluster_size: int = 10) -> tuple[np.ndarray | None, str]:
    """(labels with -1 = noise, backend) or (None, reason) when no HDBSCAN implementation is installed."""
    Xn = _np(X)
    try:
        from sklearn.cluster import HDBSCAN
        return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(Xn).astype(int), "sklearn"
    except ImportError:
        pass
    try:
        import hdbscan as H
        return H.HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(Xn).astype(int), "hdbscan"
    except ImportError:
        return None, "unavailable (install scikit-learn>=1.3 or hdbscan)"


# ====================================================================== clustering: differentiable
@torch.no_grad()
def sinkhorn(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """Equipartitioned soft assignment (SwAV): rows sum to 1, clusters receive equal mass over the batch."""
    Q = torch.exp((scores - scores.max()) / eps).T                   # K x B
    Q /= Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q /= Q.sum(1, keepdim=True)
        Q /= K
        Q /= Q.sum(0, keepdim=True)
        Q /= B
    return (Q * B).T


class SoftPrototypes(nn.Module):
    """Trainable concept prototypes. membership = softmax(cos(z, P)/tau) (one concept per input, soft);
    activation = sigmoid((cos(z, P) - threshold)/tau) (several concepts can be active at once)."""

    def __init__(self, dim: int, k: int, tau: float = 0.1):
        super().__init__()
        self.P = nn.Parameter(F.normalize(torch.randn(k, dim), dim=-1))
        self.threshold = nn.Parameter(torch.full((k,), 0.5))
        self.tau = tau

    def forward(self, z: torch.Tensor) -> dict:
        sim = F.normalize(z, dim=-1) @ F.normalize(self.P, dim=-1).T
        return {"sim": sim, "membership": torch.softmax(sim / self.tau, -1),
                "activation": torch.sigmoid((sim - self.threshold) / self.tau), "assign": sim.argmax(-1)}

    def swap_loss(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        """Predict the Sinkhorn code of one view from the other (paraphrase pairs = two views)."""
        oa, ob = self(za), self(zb)
        qa, qb = sinkhorn(oa["sim"].detach()), sinkhorn(ob["sim"].detach())
        la = torch.log_softmax(oa["sim"] / self.tau, -1)
        lb = torch.log_softmax(ob["sim"] / self.tau, -1)
        return -0.5 * ((qb * la).sum(-1).mean() + (qa * lb).sum(-1).mean())

    def activation_loss(self, z: torch.Tensor, multi_hot: torch.Tensor) -> torch.Tensor:
        """Supervised multi-concept activation: prototype j <-> concept j for the first multi_hot.size(1)."""
        act_logit = (self(z)["sim"][:, :multi_hot.size(1)] - self.threshold[:multi_hot.size(1)]) / self.tau
        return F.binary_cross_entropy_with_logits(act_logit, multi_hot.float())


class VectorQuantizer(nn.Module):
    """VQ-VAE codebook (van den Oord et al. 2017): z_q = z + sg(e - z) (straight-through),
    loss = ||sg(z) - e||^2 + beta ||z - sg(e)||^2."""

    def __init__(self, k: int, dim: int, beta: float = 0.25):
        super().__init__()
        self.codebook = nn.Embedding(k, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / k, 1.0 / k)
        self.beta = beta
        self.register_buffer("usage", torch.zeros(k))

    def forward(self, z: torch.Tensor) -> dict:
        E = self.codebook.weight
        d = z.pow(2).sum(-1, keepdim=True) - 2 * z @ E.T + E.pow(2).sum(-1)[None]
        idx = d.argmin(-1)
        e = E[idx]
        codebook = F.mse_loss(e, z.detach())
        commit = F.mse_loss(z, e.detach())
        zq = z + (e - z).detach()
        onehot = F.one_hot(idx, E.size(0)).float()
        if self.training:
            self.usage.mul_(0.99).add_(onehot.sum(0).detach())
        p = onehot.mean(0)
        return {"zq": zq, "idx": idx, "loss": codebook + self.beta * commit, "codebook_loss": codebook,
                "commit_loss": commit, "perplexity": torch.exp(-(p * torch.log(p + 1e-10)).sum())}

    @torch.no_grad()
    def init_from(self, z: torch.Tensor) -> None:
        g = torch.randperm(len(z))[: self.codebook.num_embeddings]
        self.codebook.weight[: len(g)] = z[g].detach()

    @torch.no_grad()
    def restart_dead(self, z: torch.Tensor, min_usage: float = 1e-3) -> int:
        dead = (self.usage < min_usage).nonzero().flatten()
        if len(dead) and len(z):
            self.codebook.weight[dead] = z[torch.randint(len(z), (len(dead),))].detach()
            self.usage[dead] = 1.0
        return len(dead)


def clustering_batch_loss(sem: KCINSemantic, proto: SoftPrototypes, vq: VectorQuantizer, pairs: list[tuple[str, str]],
                          w_proto: float = 1.0, w_vq: float = 1.0, w_nce: float = 0.5, w_lm: float = 0.2
                          ) -> tuple[torch.Tensor, dict]:
    """Paraphrase pairs (a, b): swapped-prototype loss + VQ loss on both views + InfoNCE between the
    straight-through quantised a and b (codes must keep identity) + LM retention. All reach the backbone."""
    B = len(pairs)
    o = sem.sentences([a for a, _ in pairs] + [b for _, b in pairs])
    za, zb = o["z"][:B], o["z"][B:]
    l_proto = proto.swap_loss(za, zb)
    qa, qb = vq(za), vq(zb)
    l_vq = 0.5 * (qa["loss"] + qb["loss"])
    l_nce = info_nce(F.normalize(qa["zq"], dim=-1), zb, tau=0.1)
    l_lm = lm_loss(o["ids"], o["logits"], o["mask"])
    total = w_proto * l_proto + w_vq * l_vq + w_nce * l_nce + w_lm * l_lm
    return total, {"proto": float(l_proto), "vq": float(l_vq), "nce": float(l_nce), "lm": float(l_lm),
                   "perplexity": float(qa["perplexity"]), "_za": za.detach()}


@torch.no_grad()
def concept_metrics(sem: KCINSemantic, items: list[dict], k_fine: int | None = None, proto: SoftPrototypes | None = None,
                    vq: VectorQuantizer | None = None, raw: bool = False, seed: int = 0,
                    with_hdbscan: bool = True) -> tuple[dict, np.ndarray]:
    """Cluster the embeddings of the 'a' sentences; purity / NMI vs fine & coarse labels; paraphrase consistency
    = how often the 'b' paraphrase lands in the same cluster. Returns (metrics, embeddings of 'a')."""
    za = sem.embed([x["a"] for x in items], raw=raw)
    zb = sem.embed([x["b"] for x in items], raw=raw)
    fine = np.array([x["fine"] for x in items])
    coarse = np.array([x["coarse"] for x in items])
    k = k_fine or len(BC.FINE)
    res: dict = {"n": len(items), "space": "pooled_hidden" if raw else "projected"}

    def score(name, la, lb=None, backend=None):
        r = {"purity_fine": round(purity(la, fine), 4), "purity_coarse": round(purity(la, coarse), 4),
             "nmi_fine": round(nmi(la, fine), 4), "n_clusters": int(len(set(la.tolist()) - {-1}))}
        if lb is not None:
            r["paraphrase_consistency"] = round(paraphrase_consistency(la, lb), 4)
        if backend:
            r["backend"] = backend
        res[name] = r

    la, C, be = kmeans(za, k, seed)
    lb = torch.cdist(torch.from_numpy(_np(zb)), torch.from_numpy(np.asarray(C, dtype=np.float32))).argmin(1).numpy()
    score("kmeans", la, lb, be)
    la2, C2, be2 = kmeans(za, k, seed, minibatch=True)
    lb2 = torch.cdist(torch.from_numpy(_np(zb)), torch.from_numpy(np.asarray(C2, dtype=np.float32))).argmin(1).numpy()
    score("minibatch_kmeans", la2, lb2, be2)
    ag, be3 = agglomerative(za, k, "ward")
    score("agglomerative_ward", ag, None, be3)
    if with_hdbscan:
        hd, be4 = hdbscan(za, min_cluster_size=max(5, len(items) // 50))
        if hd is None:
            res["hdbscan"] = {"skipped": be4}
        else:
            score("hdbscan", hd, None, be4)
            res["hdbscan"]["noise_frac"] = round(float((hd < 0).mean()), 4)
    if proto is not None and not raw:
        dev = proto.P.device
        pa, pb = proto(za.to(dev)), proto(zb.to(dev))
        score("prototypes", pa["assign"].cpu().numpy(), pb["assign"].cpu().numpy())
        res["prototypes"]["mean_active_concepts"] = round(float((pa["activation"] > 0.5).float().sum(-1).mean()), 3)
    if vq is not None and not raw:
        was = vq.training
        vq.eval()
        dev = vq.codebook.weight.device
        qa, qb = vq(za.to(dev)), vq(zb.to(dev))
        vq.train(was)
        score("vq", qa["idx"].cpu().numpy(), qb["idx"].cpu().numpy())
        res["vq"]["perplexity"] = round(float(qa["perplexity"]), 3)
    return res, za.numpy()


# ====================================================================== 2-D projection + PNG
def _tsne_torch(X: np.ndarray, perplexity: float = 30.0, iters: int = 500, seed: int = 0) -> np.ndarray:
    """Exact t-SNE (van der Maaten & Hinton 2008) for a few thousand points; used when sklearn is absent."""
    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float64))
    n = len(Xt)
    perplexity = min(perplexity, max(2.0, (n - 1) / 3))
    D = torch.cdist(Xt, Xt).pow(2)
    D = D / D[D > 0].median().clamp(min=1e-12)
    eye = torch.eye(n, dtype=torch.bool)
    lo, hi = torch.full((n,), -20.0, dtype=torch.double), torch.full((n,), 20.0, dtype=torch.double)
    target = math.log(perplexity)
    for _ in range(64):                                   # bisection on log(beta) for the target entropy
        mid = (lo + hi) / 2
        P = torch.exp(-D * torch.exp(mid)[:, None]).masked_fill(eye, 0)
        sP = P.sum(1).clamp(min=1e-300)
        H = torch.log(sP) + torch.exp(mid) * (D * P).sum(1) / sP
        lo = torch.where(H > target, mid, lo)
        hi = torch.where(H > target, hi, mid)
    P = torch.exp(-D * torch.exp((lo + hi) / 2)[:, None]).masked_fill(eye, 0)
    P = P / P.sum(1, keepdim=True).clamp(min=1e-300)
    P = ((P + P.T) / (2 * n)).clamp(min=1e-12)
    Y = torch.randn(n, 2, generator=g, dtype=torch.double) * 1e-4
    vel, gains = torch.zeros_like(Y), torch.ones_like(Y)
    lr = max(n / 12.0, 50.0)
    for it in range(iters):
        ex = 12.0 if it < 100 else 1.0
        num = 1.0 / (1.0 + torch.cdist(Y, Y).pow(2))
        num = num.masked_fill(eye, 0)
        Q = (num / num.sum()).clamp(min=1e-12)
        W = (ex * P - Q) * num
        grad = 4.0 * (W.sum(1, keepdim=True) * Y - W @ Y)
        gains = torch.where(torch.sign(grad) != torch.sign(vel), gains + 0.2, gains * 0.8).clamp(min=0.01)
        mom = 0.5 if it < 250 else 0.8
        vel = mom * vel - lr * gains * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
    return Y.float().numpy()


def project_2d(X, method: str = "tsne", seed: int = 0) -> tuple[np.ndarray, str]:
    """(n x 2 coordinates, backend actually used). umap falls back to t-SNE if umap-learn is missing."""
    Xn = _np(X)
    if method == "umap":
        try:
            import umap
            return umap.UMAP(random_state=seed).fit_transform(Xn), "umap-learn"
        except ImportError:
            method = "tsne"
    if method == "pca":
        Xt = torch.from_numpy(Xn) - torch.from_numpy(Xn).mean(0)
        _, _, Vv = torch.pca_lowrank(Xt, q=2, center=False)
        return (Xt @ Vv[:, :2]).numpy(), "pca"
    try:
        from sklearn.manifold import TSNE
        perp = min(30.0, max(2.0, (len(Xn) - 1) / 3))
        return TSNE(2, perplexity=perp, random_state=seed, init="pca").fit_transform(Xn), "sklearn-tsne"
    except ImportError:
        return _tsne_torch(Xn, seed=seed), "torch-tsne"


_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
            "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7",
            "#dbdb8d", "#9edae5"]


def _write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def save_scatter_png(xy: np.ndarray, labels, path: Path, names: list[str] | None = None, size: int = 720,
                     title: str = "", meta: dict | None = None) -> Path:
    """Scatter of real 2-D coordinates coloured by label. PNG has no text (no font dependency): the legend
    (label -> colour), coordinates and metadata go to a JSON file next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(xy, dtype=np.float64)
    labels = np.asarray(labels)
    uniq = sorted(set(labels.tolist()))
    col = {l: tuple(int(_PALETTE[i % len(_PALETTE)][j:j + 2], 16) for j in (1, 3, 5)) for i, l in enumerate(uniq)}
    W, H, pad, legend_w = size + 120, size, 30, 120
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    img[pad - 1, pad - 1:size - pad + 1] = img[size - pad, pad - 1:size - pad + 1] = 180
    img[pad - 1:size - pad + 1, pad - 1] = img[pad - 1:size - pad + 1, size - pad] = 180
    lo, hi = xy.min(0), xy.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    px = (pad + (xy - lo) / span * (size - 2 * pad - 1)).round().astype(int)
    r = 3
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (yy ** 2 + xx ** 2) <= r * r
    for (x, y), l in zip(px, labels):
        y = size - 1 - y
        for dy, dx in zip(yy[disk], xx[disk]):
            if 0 <= y + dy < H and 0 <= x + dx < size:
                img[y + dy, x + dx] = col[l]
    for i, l in enumerate(uniq[: (H - 2 * pad) // 18]):          # colour swatches, top to bottom = legend order
        y0 = pad + i * 18
        img[y0:y0 + 12, size + 10:size + 40] = col[l]
    _write_png(path, img)
    legend = [{"label": (names[l] if names and isinstance(l, (int, np.integer)) and l < len(names) else str(l)),
               "color": "#%02x%02x%02x" % col[l]} for l in uniq]
    path.with_suffix(".json").write_text(json.dumps({"title": title, "legend_top_to_bottom": legend,
                                                     "points": [[float(a), float(b), str(c)] for (a, b), c in
                                                                zip(xy, labels)], **(meta or {})}, indent=1))
    return path


def visualize(X, labels, path: Path, method: str = "tsne", names: list[str] | None = None, seed: int = 0,
              title: str = "") -> dict:
    xy, backend = project_2d(X, method, seed)
    p = save_scatter_png(xy, labels, path, names, title=title, meta={"projection": backend, "n": len(xy)})
    return {"png": str(p), "json": str(Path(p).with_suffix(".json")), "projection": backend}


# ====================================================================== training loops (model-level)
def _amp(device):
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return torch.autocast("cpu", enabled=False)


def _optimizer(sem: nn.Module, extra: list[nn.Module], lr: float, head_lr: float) -> torch.optim.Optimizer:
    bb = [p for p in sem.model.parameters() if p.requires_grad]
    bb_ids = {id(p) for p in bb}
    heads = [p for p in sem.parameters() if p.requires_grad and id(p) not in bb_ids]
    for m in extra:
        heads += [p for p in m.parameters() if p.requires_grad]
    groups = [{"params": heads, "lr": head_lr}]
    if bb:
        groups.append({"params": bb, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def fit_semantic(sem: KCINSemantic, train_pairs: list[dict], steps: int = 500, batch: int = 16, lr: float = 5e-5,
                 head_lr: float = 1e-3, wsd_batch: int = 24, weights: dict | None = None, seed: int = 0,
                 log=print, eval_fn: Callable[[int], None] | None = None, eval_every: int = 0) -> list[dict]:
    """Joint optimisation of backbone + semantic heads. Returns per-step loss stats."""
    rng = random.Random(seed)
    wsd_train = wsd_items("train")
    opt = _optimizer(sem, [], lr, head_lr)
    hist = []
    sem.train()
    for step in range(1, steps + 1):
        items = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(batch)]
        wsd = rng.sample(wsd_train, min(wsd_batch, len(wsd_train))) if wsd_batch else None
        with _amp(sem.device):
            loss, st = semantic_batch_loss(sem, items, wsd, weights)
        if not torch.isfinite(loss):
            log(f"[kcin-semantic] step {step}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sem.parameters(), 1.0)
        opt.step()
        hist.append({"step": step, "loss": float(loss), **st})
        if step == 1 or step % 25 == 0:
            log(f"[kcin-semantic] step {step}/{steps} loss {float(loss):.4f} " +
                " ".join(f"{k} {v:.3f}" for k, v in st.items()))
        if eval_fn and eval_every and (step % eval_every == 0 or step == steps):
            eval_fn(step)
    return hist


def fit_clustering(sem: KCINSemantic, proto: SoftPrototypes, vq: VectorQuantizer, pairs: list[tuple[str, str]],
                   steps: int = 300, batch: int = 32, lr: float = 2e-5, head_lr: float = 1e-3, seed: int = 0,
                   log=print, eval_fn: Callable[[int], None] | None = None, eval_every: int = 0,
                   restart_every: int = 50, weights: dict | None = None) -> list[dict]:
    rng = random.Random(seed)
    opt = _optimizer(sem, [proto, vq], lr, head_lr)
    sem.train()
    with torch.no_grad():
        vq.init_from(sem.embed([a for a, _ in rng.sample(pairs, min(len(pairs), 4 * vq.codebook.num_embeddings))])
                     .to(vq.codebook.weight.device))
    hist = []
    for step in range(1, steps + 1):
        b = [pairs[rng.randrange(len(pairs))] for _ in range(batch)]
        with _amp(sem.device):
            loss, st = clustering_batch_loss(sem, proto, vq, b, **(weights or {}))
        za = st.pop("_za")
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(sem.parameters()) + list(proto.parameters()) + list(vq.parameters()), 1.0)
        opt.step()
        with torch.no_grad():
            proto.P.data = F.normalize(proto.P.data, dim=-1)
        if restart_every and step % restart_every == 0:
            st["restarted_codes"] = vq.restart_dead(za)
        hist.append({"step": step, "loss": float(loss), **st})
        if step == 1 or step % 25 == 0:
            log(f"[kcin-clusters] step {step}/{steps} loss {float(loss):.4f} " +
                " ".join(f"{k} {v:.3f}" for k, v in st.items()))
        if eval_fn and eval_every and (step % eval_every == 0 or step == steps):
            eval_fn(step)
    return hist


# ====================================================================== checkpoint helpers + LM gate
def _resolve(size: str, checkpoint: Path | None, stages: tuple[str, ...]) -> Path:
    if checkpoint:
        return Path(checkpoint)
    for st in stages:
        p = CKPT_DIR / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint for {size} among stages {stages} in {CKPT_DIR}")


def _load(ck: Path, device, tok=None):
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    from krishna.training.trainer import pick_device
    dev = pick_device(device) if isinstance(device, str) else device
    model, extra = FriendLM.load(ck, dev)
    return model, extra, (tok or KrishnaTokenizer.load()), dev


def _heads_path(ck: Path) -> Path:
    return Path(ck).parent / "kcin_heads.pt"


@torch.no_grad()
def heldout_lm_loss(model, tok, device, n: int = 64, seq: int = 256, data_dir: Path | None = None,
                    fallback_texts: list[str] | None = None) -> dict:
    """LM loss on held-out CHAT replies (val split, same template as SFT via ccrl helpers); falls back to plain
    next-token loss on held-out semantic sentences when no processed chat data exists."""
    from krishna.training import ccrl
    was = model.training
    model.eval()
    try:
        items = ccrl.load_pairs("val", ("friendly", "information"), limit=n, seed=7, data_dir=data_dir)
    except Exception:
        items = []
    nll = tok_n = 0.0
    for i in range(0, len(items), 8):
        kept = [(it, ccrl.encode_candidate(tok, it, it["reply"], seq)) for it in items[i:i + 8]]
        kept = [(it, s) for it, s in kept if sum(s[1]) > 0]          # task ids stay aligned with kept items
        if not kept:
            continue
        _, nl, nt = ccrl.score_sequences(model, [s for _, s in kept], [ccrl._task_id(it["task"]) for it, _ in kept],
                                         tok.pad_id, device)
        nll += float(nl.sum())
        tok_n += float(nt.sum())
    src = "chat_val"
    if tok_n == 0 and fallback_texts:
        src = "semantic_val_text"
        for i in range(0, len(fallback_texts), 32):
            rows = [[tok.bos_id] + tok.encode(t)[:seq - 1] for t in fallback_texts[i:i + 32]]
            ids, mask = _encode_rows(tok, rows, device)
            lg = model(ids, return_hidden=True)["logits"].float()
            tgt = ids[:, 1:].masked_fill(~mask[:, 1:], -100)
            l = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                reduction="sum")
            nll += float(l)
            tok_n += float(mask[:, 1:].sum())
    model.train(was)
    return {"lm_loss": round(nll / tok_n, 4) if tok_n else None, "source": src, "tokens": int(tok_n)}


def _lm_ok(before: dict, after: dict, max_regress: float) -> bool:
    if before.get("lm_loss") is None or after.get("lm_loss") is None:
        return True
    return after["lm_loss"] <= before["lm_loss"] * (1 + max_regress)


def _save_gated(model, extra: dict, out_dir: Path, init: Path, stage: str, heads: dict, info: dict) -> Path:
    out = Path(out_dir) / "best.pt"
    if out.resolve() == Path(init).resolve():
        raise ValueError("refusing to overwrite the init checkpoint")
    model.save(out, extra={**{k: v for k, v in extra.items() if k != "tokenizer_fp"}, "stage": stage,
                           "init": str(init), **info})
    torch.save(heads, _heads_path(out))
    return out


# ====================================================================== public entry points
def train_semantic(size: str = "knb-tiny", steps: int = 1500, batch: int = 16, lr: float = 3e-5,
                   head_lr: float = 1e-3, checkpoint: Path | None = None, out_dir: Path | None = None,
                   device: str = "auto", n_train: int = 20000, n_val: int = 600, eval_every: int = 250,
                   synthetic_frac: float = 0.2, max_lm_regress: float = 0.05, dim: int = 128,
                   weights: dict | None = None, data_root: Path | None = None, lm_data_dir: Path | None = None,
                   seed: int = 0, tok=None, log=print) -> dict:
    """Joint NLI / similarity / STS / negation / WSD / LM training of the WHOLE model from ``<size>_sft``.
    Saves ``<size>_kcin_semantic/best.pt`` (+ kcin_heads.pt) only when the held-out semantic score
    (mean of NLI acc, retrieval R@1, WSD acc) beats the starting model AND the held-out LM loss rises by at most
    ``max_lm_regress`` (relative). The init checkpoint is never written."""
    torch.manual_seed(seed)
    init = _resolve(size, checkpoint, ("sft",))
    model, extra, tok, dev = _load(init, device, tok)
    out_dir = Path(out_dir or CKPT_DIR / f"{size}_kcin_semantic")
    sem = KCINSemantic(model, tok, dim=dim).to(dev)
    train = get_pairs("train", n_train, seed, data_root, synthetic_frac, log)
    val = get_pairs("val", n_val, seed + 1, data_root, synthetic_frac, log)
    if not train:
        raise RuntimeError("no semantic training pairs")
    val_text = [p["s1"] for p in val[:128]]
    lm0 = heldout_lm_loss(model, tok, dev, data_dir=lm_data_dir, fallback_texts=val_text)
    before = semantic_metrics(sem, val)
    log(f"[kcin-semantic] before: {before} lm {lm0}")
    state = {"best": semantic_score(before), "best_eval": None, "history": [], "saved": None}

    def on_eval(step):
        m = semantic_metrics(sem, val)
        lm = heldout_lm_loss(model, tok, dev, data_dir=lm_data_dir, fallback_texts=val_text)
        sc, ok = semantic_score(m), _lm_ok(lm0, lm, max_lm_regress)
        state["history"].append({"step": step, "score": round(sc, 4), "lm": lm, "lm_ok": ok, **m})
        log(f"[kcin-semantic] eval {step}: score {sc:.4f} (best {state['best']:.4f}) lm {lm} ok={ok}")
        if ok and sc > state["best"]:
            state["best"], state["best_eval"] = sc, {**m, "lm": lm, "step": step}
            state["saved"] = str(_save_gated(model, extra, out_dir, init, "kcin_semantic",
                                             {"semantic": sem.heads_state(), "dim": dim},
                                             {"kcin_semantic": {"eval_before": before, "eval": m, "lm": lm}}))
            log(f"[kcin-semantic] saved {state['saved']}")

    fit_semantic(sem, train, steps, batch, lr, head_lr, weights=weights, seed=seed, log=log, eval_fn=on_eval,
                 eval_every=max(1, min(eval_every, steps)))
    res = {"init": str(init), "before": before, "before_score": round(semantic_score(before), 4), "lm_before": lm0,
           "best": state["best_eval"], "history": state["history"], "accepted": state["saved"] is not None,
           "out": state["saved"], "n_train": len(train), "n_val": len(val),
           "status": "trained+validated on held-out split" if state["saved"] else "rejected by gate (nothing saved)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kcin_semantic_report.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def train_clustering(size: str = "knb-tiny", steps: int = 600, batch: int = 32, lr: float = 2e-5,
                     head_lr: float = 1e-3, k_proto: int = 32, k_vq: int = 64, checkpoint: Path | None = None,
                     out_dir: Path | None = None, device: str = "auto", n_train: int = 4000, n_val: int = 400,
                     eval_every: int = 150, max_lm_regress: float = 0.05, dim: int = 128,
                     lm_data_dir: Path | None = None, seed: int = 0, tok=None, log=print) -> dict:
    """Prototype + VQ concept learning on paraphrase pairs (ConceptWorld templates + synthetic synonym
    paraphrases), backbone trained jointly. Init: ``<size>_kcin_semantic`` if present, else ``<size>_sft``.
    Gate: held-out prototype paraphrase-consistency + fine purity (labels never used in training) must beat
    the k-means baseline on the starting embeddings, and the LM loss must not regress. Saves
    ``<size>_kcin_concepts/best.pt`` + kcin_heads.pt; never writes the init checkpoint."""
    torch.manual_seed(seed)
    init = _resolve(size, checkpoint, ("kcin_semantic", "sft"))
    model, extra, tok, dev = _load(init, device, tok)
    sem = KCINSemantic(model, tok, dim=dim).to(dev)
    hp = _heads_path(init)
    if hp.exists():
        saved = torch.load(hp, map_location=dev, weights_only=False)
        if "semantic" in saved and saved.get("dim", dim) == dim:
            sem.load_heads(saved["semantic"])
            log(f"[kcin-clusters] loaded semantic heads from {hp}")
    proto, vq = SoftPrototypes(dim, k_proto).to(dev), VectorQuantizer(k_vq, dim).to(dev)
    out_dir = Path(out_dir or CKPT_DIR / f"{size}_kcin_concepts")
    syn = [(p["s1"], p["s2"]) for p in synthetic_nli(n_train, "train", seed) if p["kind"] == "paraphrase"]
    train = [(x["a"], x["b"]) for x in concept_paraphrases(n_train, seed)] + syn
    val = concept_paraphrases(n_val, seed + 99) + concept_paraphrases(max(20, n_val // 10), seed + 98, heldout=True)
    val_text = [x["a"] for x in val[:128]]
    lm0 = heldout_lm_loss(model, tok, dev, data_dir=lm_data_dir, fallback_texts=val_text)
    before, _ = concept_metrics(sem, val, with_hdbscan=False)
    base = 0.5 * (before["kmeans"]["paraphrase_consistency"] + before["kmeans"]["purity_fine"])
    log(f"[kcin-clusters] before (k-means on start embeddings): {before['kmeans']} lm {lm0}")
    state = {"best": base, "best_eval": None, "history": [], "saved": None}

    def on_eval(step):
        m, _ = concept_metrics(sem, val, proto=proto, vq=vq, with_hdbscan=False)
        lm = heldout_lm_loss(model, tok, dev, data_dir=lm_data_dir, fallback_texts=val_text)
        sc = 0.5 * (m["prototypes"]["paraphrase_consistency"] + m["prototypes"]["purity_fine"])
        ok = _lm_ok(lm0, lm, max_lm_regress)
        state["history"].append({"step": step, "score": round(sc, 4), "lm": lm, "lm_ok": ok, **m})
        log(f"[kcin-clusters] eval {step}: proto {m['prototypes']} vq {m['vq']} score {sc:.4f} ok={ok}")
        if ok and sc > state["best"]:
            state["best"], state["best_eval"] = sc, {**m, "lm": lm, "step": step}
            heads = {"semantic": sem.heads_state(), "dim": dim, "proto": proto.state_dict(), "k_proto": k_proto,
                     "vq": vq.state_dict(), "k_vq": k_vq}
            state["saved"] = str(_save_gated(model, extra, out_dir, init, "kcin_concepts", heads,
                                             {"kcin_concepts": {"eval_before": before, "eval": m, "lm": lm}}))
            log(f"[kcin-clusters] saved {state['saved']}")

    fit_clustering(sem, proto, vq, train, steps, batch, lr, head_lr, seed, log, on_eval, max(1, min(eval_every, steps)))
    res = {"init": str(init), "before": before, "baseline_score": round(base, 4), "lm_before": lm0,
           "best": state["best_eval"], "history": state["history"], "accepted": state["saved"] is not None,
           "out": state["saved"], "n_train_pairs": len(train), "n_val": len(val),
           "status": "trained+validated on held-out paraphrases" if state["saved"] else
           "rejected by gate (nothing saved)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kcin_concepts_report.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def _load_for_eval(size, checkpoint, stages, device, tok, dim):
    ck = _resolve(size, checkpoint, stages)
    model, _, tok, dev = _load(ck, device, tok)
    sem = KCINSemantic(model, tok, dim=dim).to(dev)
    heads, hp = None, _heads_path(ck)
    if hp.exists():
        heads = torch.load(hp, map_location=dev, weights_only=False)
        if heads.get("dim", dim) == dim and "semantic" in heads:
            sem.load_heads(heads["semantic"])
    return ck, sem, heads, dev


def evaluate_semantic(size: str = "knb-tiny", checkpoint: Path | None = None, n: int = 600, split: str = "val",
                      device: str = "auto", data_root: Path | None = None, synthetic_frac: float = 0.2,
                      plot: bool = True, plot_method: str = "tsne", runs_dir: Path | None = None, dim: int = 128,
                      seed: int = 1, tok=None, log=print) -> dict:
    """Held-out semantic metrics. If the checkpoint has no trained KCIN heads (e.g. plain SFT) the NLI head and
    projections are untrained: their numbers are reported with ``heads_trained=False`` and should be read as
    chance-level baselines; ``wsd_acc_raw`` (backbone hidden states, no head) is meaningful for any checkpoint."""
    ck, sem, heads, _ = _load_for_eval(size, checkpoint, ("kcin_concepts", "kcin_semantic", "sft"), device, tok, dim)
    pairs = get_pairs(split, n, seed, data_root, synthetic_frac, log)
    m = semantic_metrics(sem, pairs)
    res = {"checkpoint": str(ck), "heads_trained": heads is not None, "split": split, "n": len(pairs), **m,
           "score": round(semantic_score(m), 4)}
    if plot:
        items = wsd_items("all")
        z = sem.token_embeddings(items, project=heads is not None)["z"].detach().cpu()
        names = [f"{w}:{s}" for w, ss in WSD_PROBES.items() for s in ss]
        rd = Path(runs_dir or RUNS_DIR / "kcin_semantic")
        res["plot_wsd"] = visualize(z, [x["label"] for x in items], rd / f"{Path(ck).parent.name}_wsd_{plot_method}.png",
                                    plot_method, names, title="contextual embeddings of ambiguous words")
        nli = [p for p in pairs if p.get("label") is not None][:400]
        if len(nli) >= 10:
            zz = sem.embed([p["s2"] for p in nli])
            res["plot_nli"] = visualize(zz, [p["label"] for p in nli],
                                        rd / f"{Path(ck).parent.name}_nli_hyp_{plot_method}.png", plot_method,
                                        list(NLI_LABELS), title="hypothesis embeddings by NLI label")
    log(f"[kcin-semantic] eval {ck}: {json.dumps({k: v for k, v in res.items() if not k.startswith('plot')})}")
    return res


def evaluate_concepts(size: str = "knb-tiny", checkpoint: Path | None = None, n: int = 600, k: int | None = None,
                      device: str = "auto", plot: bool = True, plot_method: str = "tsne",
                      runs_dir: Path | None = None, dim: int = 128, seed: int = 5, tok=None, log=print) -> dict:
    """Cluster held-out ConceptWorld descriptions with k-means, mini-batch k-means, agglomerative, HDBSCAN and
    (if trained) the learned prototypes / VQ codebook; purity & NMI vs fine/coarse categories (never used for
    training), paraphrase consistency, plus the same on raw pooled backbone states. Writes t-SNE/UMAP PNGs."""
    ck, sem, heads, dev = _load_for_eval(size, checkpoint, ("kcin_concepts", "kcin_semantic", "sft"), device, tok, dim)
    proto = vq = None
    if heads and "proto" in heads:
        proto = SoftPrototypes(dim, heads["k_proto"]).to(dev)
        proto.load_state_dict(heads["proto"])
        vq = VectorQuantizer(heads["k_vq"], dim).to(dev)
        vq.load_state_dict(heads["vq"])
    items = concept_paraphrases(n, seed) + concept_paraphrases(max(20, n // 10), seed + 1, heldout=True)
    proj_m, za = concept_metrics(sem, items, k, proto, vq, raw=False, seed=seed)
    raw_m, zr = concept_metrics(sem, items, k, raw=True, seed=seed)
    res = {"checkpoint": str(ck), "heads_trained": heads is not None, "concept_heads_trained": proto is not None,
           "projected": proj_m, "pooled_hidden": raw_m}
    if plot:
        rd = Path(runs_dir or RUNS_DIR / "kcin_concepts")
        tag = Path(ck).parent.name
        res["plot_fine"] = visualize(zr if heads is None else za, [x["fine"] for x in items],
                                     rd / f"{tag}_fine_{plot_method}.png", plot_method, BC.FINE,
                                     title="concept embeddings coloured by fine category")
        res["plot_coarse"] = visualize(zr if heads is None else za, [x["coarse"] for x in items],
                                       rd / f"{tag}_coarse_{plot_method}.png", plot_method, BC.COARSE,
                                       title="concept embeddings coloured by coarse category")
    log(f"[kcin-concepts] eval {ck}: projected kmeans {proj_m['kmeans']} | raw kmeans {raw_m['kmeans']}")
    return res
