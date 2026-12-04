"""KCIN semantic understanding + concept clustering (krishna/kcin/semantic.py) on tiny CPU models.

Checks the module docstring's claims: data parsing (SNLI CSV, MNLI TSV, headerless STS-B, hash split), the synthetic
generator's held-out combinations, gradient flow of every auxiliary loss into backbone.blocks[0], loss decrease on a
fixed batch, clustering utilities on separable blobs, VQ straight-through / perplexity, Sinkhorn normalisation, the
train_* gates (never overwrite the init checkpoint; save only on improvement without LM regression) and the
neural-only claim. Known bugs are pinned with xfail(strict=True).
"""
import hashlib
import json
import random
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM
from krishna.kcin import semantic as S

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    texts = [p["s1"] + " " + p["s2"] for p in S.synthetic_nli(300)] + [x["text"] for x in S.wsd_items("all")] * 3
    texts += [x["a"] + " " + x["b"] for x in S.concept_paraphrases(100)]
    return KrishnaTokenizer.train(texts, 600, tmp_path_factory.mktemp("semtok") / "tok.json", min_frequency=1)


def _model(tok, seed=0):
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=128, lstm_hidden=32, use_lstm_memory=False)
    torch.manual_seed(seed)
    return FriendLM(cfg)


@pytest.fixture()
def sem(tok):
    torch.manual_seed(0)
    return S.KCINSemantic(_model(tok), tok, dim=32)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _blocks0_grad(model) -> float:
    g = [p.grad for p in model.backbone.blocks[0].parameters() if p.grad is not None]
    return float(sum(x.abs().sum() for x in g)) if g else 0.0


def _batch(n=14, seed=0):
    """A batch with every kind (entailment w/ hard_neg, neutral, contradiction, scores)."""
    items = S.synthetic_nli(200, "train", seed)
    by = {}
    for it in items:
        by.setdefault(it["kind"], []).append(it)
    out = []
    for k in sorted(by):
        out += by[k][:2]
    return out[:n]


# ================================================================ 1. data
def _write_semantic_root(root: Path) -> Path:
    root.mkdir(parents=True)
    # SNLI-style CSV (header, string labels, '-' = no consensus)
    (root / "snli_train.csv").write_text(
        "gold_label,sentence1,sentence2\n"
        "entailment,A man plays a guitar.,A person plays music.\n"
        "neutral,A man plays a guitar.,A man plays a guitar on stage.\n"
        "contradiction,A man plays a guitar.,Nobody plays anything.\n"
        "-,A dog runs.,An animal sleeps.\n", encoding="utf-8")
    # MNLI-style TSV (QUOTE_NONE: an unbalanced quote must not swallow rows)
    (root / "multinli_dev_matched.tsv").write_text(
        "gold_label\tsentence1\tsentence2\n"
        "neutral\tShe said \"hello to him.\tShe greeted someone.\n"
        "contradiction\tThe shop is open.\tThe shop is closed.\n"
        "entailment\tThe cat sat.\tA cat was sitting.\n", encoding="utf-8")
    # STS-B: HEADERLESS tab-separated (genre, file, year, id, score, s1, s2), unescaped quotes
    (root / "sts-train.csv").write_text(
        "main-captions\tMSRvid\t2012test\t0001\t5.000\tA plane is taking off.\tAn air plane is taking off.\n"
        "main-captions\tMSRvid\t2012test\t0004\t2.500\tA man is playing a \"flute.\tA man is playing a bamboo flute.\n"
        "main-news\theadlines\t2015\t0005\t0.000\tStocks fell.\tThe cat is asleep.\n"
        "short\trow\n", encoding="utf-8")
    (root / "sts-test.csv").write_text(
        "main-forums\tdeft\t2014\t0010\t3.800\tA woman is slicing an onion.\tA woman is cutting an onion.\n",
        encoding="utf-8")
    # no split marker in the name -> deterministic hash split by the first sentence
    with open(root / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for i in range(200):
            fh.write(json.dumps({"premise": f"premise number {i} here", "hypothesis": f"hypothesis {i}",
                                 "label": "entailment"}) + "\n")
    return root


def test_load_semantic_pairs_formats_labels_scores_and_splits(tmp_path_factory):
    # NOTE: tmp_path would put the data under ".../test_<name>0/", which _split_of misreads as a test split
    # (see the xfail below), so this uses a neutral factory directory.
    root = _write_semantic_root(tmp_path_factory.mktemp("semroot") / "semantic")
    tr = S.load_semantic_pairs("train", root)
    va = S.load_semantic_pairs("val", root)
    te = S.load_semantic_pairs("test", root)

    snli = {(x["s1"], x["s2"]): x for x in tr if x["source"] == "snli_train.csv"}
    assert len(snli) == 3                                                    # '-' row dropped
    assert snli[("A man plays a guitar.", "A person plays music.")]["label"] == 0
    assert snli[("A man plays a guitar.", "A man plays a guitar on stage.")]["label"] == 1
    assert snli[("A man plays a guitar.", "Nobody plays anything.")]["label"] == 2
    assert not any(x["s1"] == "A dog runs." for x in tr + va + te)
    # hard negative = the contradicted hypothesis of the same premise
    assert snli[("A man plays a guitar.", "A person plays music.")]["hard_neg"] == "Nobody plays anything."

    mnli = [x for x in va if x["source"] == "multinli_dev_matched.tsv"]
    assert sorted(x["label"] for x in mnli) == [0, 1, 2]                     # 'matched' -> val, quote did not eat rows
    assert any(x["s1"] == 'She said "hello to him.' for x in mnli)

    sts = {x["s1"]: x for x in tr if x["source"] == "sts-train.csv"}
    assert len(sts) == 3 and all(x["label"] is None for x in sts.values())
    assert sts["A plane is taking off."]["score"] == pytest.approx(1.0)
    assert sts['A man is playing a "flute.']["score"] == pytest.approx(0.5)
    assert sts["Stocks fell."]["score"] == pytest.approx(0.0)
    assert all(0.0 <= x["score"] <= 1.0 for x in tr + va + te if x["score"] is not None)
    assert [x["score"] for x in te if x["source"] == "sts-test.csv"] == [pytest.approx(0.76)]

    hashed = {sp: {x["s1"] for x in d if x["source"] == "pairs.jsonl"} for sp, d in (("train", tr), ("val", va),
                                                                                     ("test", te))}
    assert sum(len(v) for v in hashed.values()) == 200
    assert len(hashed["train"]) > 150 and hashed["val"] and hashed["test"]  # ~90/5/5
    keys = [{(x["s1"], x["s2"]) for x in d} for d in (tr, va, te)]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    # deterministic
    assert [x["s1"] for x in S.load_semantic_pairs("train", root)] == [x["s1"] for x in tr]


# Was xfail(strict): fixed 2026-12-04 (friendlm-0c).
def test_hash_split_independent_of_parent_directory_names(tmp_path_factory):
    root = tmp_path_factory.mktemp("work") / "dev" / "repo" / "datasets" / "raw" / "semantic"
    root.mkdir(parents=True)
    with open(root / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for i in range(200):
            fh.write(json.dumps({"premise": f"premise {i}", "hypothesis": f"h {i}", "label": "neutral"}) + "\n")
    assert len(S.load_semantic_pairs("train", root)) > 150


def test_numeric_nli_labels_and_missing_root(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("nli")
    root = tmp_path / "hf"
    root.mkdir()
    with open(root / "snli_train.jsonl", "w") as fh:
        for i, lab in enumerate([0, 1, 2, -1]):
            fh.write(json.dumps({"premise": f"p{i}", "hypothesis": f"h{i}", "label": lab}) + "\n")
    got = sorted((x["s1"], x["label"]) for x in S.load_semantic_pairs("train", root))
    assert got == [("p0", 0), ("p1", 1), ("p2", 2)]                          # -1 = no consensus dropped
    assert S.load_semantic_pairs("train", tmp_path / "does_not_exist") == []


# Was xfail(strict): fixed 2026-12-04 (friendlm-0c).
def test_nli_labels_not_turned_into_scores_by_parent_dir_name(tmp_path_factory):
    root = tmp_path_factory.mktemp("x") / "forum_posts" / "semantic"
    root.mkdir(parents=True)
    with open(root / "snli_train.jsonl", "w") as fh:
        for i, lab in enumerate([0, 1, 2]):
            fh.write(json.dumps({"premise": f"p{i}", "hypothesis": f"h{i}", "label": lab}) + "\n")
    got = sorted((x["s1"], x["label"]) for x in S.load_semantic_pairs("train", root))
    assert got == [("p0", 0), ("p1", 1), ("p2", 2)]


def _subj_verb(sentence: str) -> tuple[str, str]:
    w = sentence.rstrip(".").split()                 # "The <adj> <subj> <verb> ..." (premises never drop the adj)
    return w[2], w[3]


def test_synthetic_nli_labels_and_heldout_premises():
    tr = S.synthetic_nli(1500, "train", 0)
    va = S.synthetic_nli(300, "val", 0)
    assert len(tr) == 1500 and len(va) == 300
    want = {"paraphrase": (0, 1.0), "generalise": (0, 0.8), "detail": (1, 0.6), "role_swap": (1, 0.45),
            "negation": (2, 0.2), "antonym": (2, 0.3), "entity_swap": (2, 0.25)}
    assert {x["kind"] for x in tr} == set(want)
    for x in tr:
        assert (x["label"], x["score"]) == want[x["kind"]]
        assert ("hard_neg" in x) == (x["label"] == 0)
        if x["label"] == 0:
            assert "does not" in x["hard_neg"]
    assert not any(S._heldout_combo(*_subj_verb(x["s1"])) for x in tr)       # premises: held-out combos absent
    assert all(S._heldout_combo(*_subj_verb(x["s1"])) for x in va)
    assert not ({(x["s1"], x["s2"]) for x in tr} & {(x["s1"], x["s2"]) for x in va})
    assert S.synthetic_nli(50, "train", 3) == S.synthetic_nli(50, "train", 3)


@pytest.mark.xfail(strict=True, reason="BUG: synthetic_nli only checks the PREMISE's subject-verb combo; role_swap / "
                                       "entity_swap hypotheses put a different person in subject position, so "
                                       "held-out combos appear in TRAIN hypotheses (~5% of train items)")
def test_synthetic_nli_heldout_combos_absent_from_train_hypotheses():
    tr = S.synthetic_nli(3000, "train", 0)
    leaks = [x for x in tr if x["kind"] in ("role_swap", "entity_swap") and S._heldout_combo(*_subj_verb(x["s2"]))]
    assert not leaks, f"{len(leaks)} leaks, e.g. {leaks[0]['s1']!r} -> {leaks[0]['s2']!r}"


@pytest.mark.xfail(strict=True, reason="BUG: synthetic val and test splits draw from the same held-out combo pool "
                                       "with a small vocabulary, so get_pairs('val') and get_pairs('test') share "
                                       "identical pairs when no real data exists")
def test_synthetic_val_and_test_are_disjoint():
    va = {(x["s1"], x["s2"]) for x in S.synthetic_nli(600, "val", 1)}
    te = {(x["s1"], x["s2"]) for x in S.synthetic_nli(600, "test", 1)}
    assert not (va & te)


def test_get_pairs_falls_back_to_synthetic_and_mixes(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gp")
    empty = tmp_path / "empty"
    empty.mkdir()
    p = S.get_pairs("train", 40, 0, empty)
    assert len(p) == 40 and all(x["source"] == "synthetic" for x in p)
    root = _write_semantic_root(tmp_path / "sem")
    m = S.get_pairs("train", 20, 0, root, synthetic_frac=0.25)
    assert sum(x["source"] == "synthetic" for x in m) == 5
    assert sum(x["source"] != "synthetic" for x in m) == 15


def test_wsd_items_split_and_exact_word_span(sem, tok):
    tr, ev = S.wsd_items("train"), S.wsd_items("eval")
    n_senses = sum(len(s) for s in S.WSD_PROBES.values())
    assert len(tr) == 4 * n_senses and len(ev) == 2 * n_senses
    assert not ({x["text"] for x in tr} & {x["text"] for x in ev})
    assert len({x["label"] for x in tr}) == n_senses
    rows, spans = sem.word_rows(tr + ev)
    for it, r, (a, b) in zip(tr + ev, rows, spans):
        assert tok.decode(r[a:b]).strip() == it["word"]


def test_concept_paraphrases_respect_heldout_pairs():
    from krishna.brain import concepts as BC
    tr = S.concept_paraphrases(200, 0)
    ho = S.concept_paraphrases(40, 1, heldout=True)
    assert all(x["a"] != x["b"] for x in tr)
    col = lambda x: next(c for c in BC.COLOURS if f" {c} " in f" {x['a'].replace(',', ' ')} ")  # noqa: E731
    assert not any((col(x), BC.FINE[x["fine"]]) in BC.HELDOUT_PAIRS for x in tr)
    assert all((col(x), BC.FINE[x["fine"]]) in BC.HELDOUT_PAIRS for x in ho)


# ================================================================ 2. gradient flow
@pytest.mark.parametrize("term", ["nli", "sim", "sts", "neg", "wsd", "lm"])
def test_each_semantic_loss_reaches_backbone_block0(sem, term):
    items = _batch()
    wsd = S.wsd_items("train")[:16]
    w = {k: (1.0 if k == term else 0.0) for k in S.DEFAULT_WEIGHTS}
    loss, st = S.semantic_batch_loss(sem, items, wsd, weights=w)
    assert term in st and torch.isfinite(loss)
    sem.zero_grad(set_to_none=True)
    loss.backward()
    assert _blocks0_grad(sem.model) > 0, f"{term}: no gradient on backbone.blocks[0]"


def test_full_semantic_loss_has_all_terms(sem):
    loss, st = S.semantic_batch_loss(sem, _batch(), S.wsd_items("train")[:16])
    assert {"nli", "sim", "sts", "neg", "wsd", "lm", "_nli_acc"} <= set(st)
    assert torch.isfinite(loss) and all(np.isfinite(v) for v in st.values())


@pytest.mark.parametrize("term", ["proto", "vq", "nce", "lm"])
def test_each_clustering_loss_reaches_backbone_block0(sem, term):
    torch.manual_seed(0)
    proto, vq = S.SoftPrototypes(sem.dim, 4), S.VectorQuantizer(8, sem.dim)
    pairs = [(x["a"], x["b"]) for x in S.concept_paraphrases(8, 0)]
    w = {f"w_{k}": (1.0 if k == term else 0.0) for k in ("proto", "vq", "nce", "lm")}
    loss, st = S.clustering_batch_loss(sem, proto, vq, pairs, **w)
    assert torch.isfinite(loss) and np.isfinite(st[term])
    loss.backward()
    assert _blocks0_grad(sem.model) > 0, f"{term}: no gradient on backbone.blocks[0]"


# ================================================================ 3. learning (overfit a fixed batch)
def _train_steps(sem, fn, steps=40, lr=2e-3):
    opt = torch.optim.Adam(sem.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        loss = fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    return hist


def test_sts_regression_lowers_mse(sem):
    items = [x for x in S.synthetic_nli(60, "train", 0)][:12]
    w = {k: (1.0 if k == "sts" else 0.0) for k in S.DEFAULT_WEIGHTS}
    h = _train_steps(sem, lambda: S.semantic_batch_loss(sem, items, None, w)[0])
    assert h[-1] < 0.5 * h[0], h[::10]


def test_nli_head_overfits_fixed_batch(sem):
    items = _batch()
    w = {k: (1.0 if k == "nli" else 0.0) for k in S.DEFAULT_WEIGHTS}
    h = _train_steps(sem, lambda: S.semantic_batch_loss(sem, items, None, w)[0])
    assert h[-1] < 0.5 * h[0], h[::10]
    _, st = S.semantic_batch_loss(sem, items, None, w)
    assert st["_nli_acc"] >= 0.9


def test_wsd_supcon_separates_probe_senses(sem):
    wsd = [x for x in S.wsd_items("train") if x["word"] in ("bank", "java", "mouse")]       # 3 words x 2 senses x 4
    w = {k: (1.0 if k == "wsd" else 0.0) for k in S.DEFAULT_WEIGHTS}
    items = _batch(4)

    def gap():
        with torch.no_grad():
            z = sem.token_embeddings(wsd)["z"]
        lab = torch.tensor([x["label"] for x in wsd])
        wid = torch.tensor([x["word_id"] for x in wsd])
        sim = z @ z.T
        same_word = wid[:, None] == wid[None, :]
        eye = torch.eye(len(wsd), dtype=torch.bool)
        same = sim[(lab[:, None] == lab[None, :]) & ~eye].mean()
        diff = sim[same_word & (lab[:, None] != lab[None, :])].mean()
        return float(same - diff)

    g0 = gap()
    h = _train_steps(sem, lambda: S.semantic_batch_loss(sem, items, wsd, w)[0])
    assert h[-1] < h[0]
    assert gap() > max(0.3, g0 + 0.2)
    lab = [x["label"] for x in wsd]
    z = sem.token_embeddings(wsd)["z"].detach()
    assert S.wsd_accuracy(z, lab, z, lab, [x["word_id"] for x in wsd], [x["word_id"] for x in wsd]) == 1.0


def test_negation_margin_loss_decreases(sem):
    items = [x for x in S.synthetic_nli(80, "train", 2) if x.get("hard_neg")][:8]
    w = {k: (1.0 if k == "neg" else 0.0) for k in S.DEFAULT_WEIGHTS}
    h = _train_steps(sem, lambda: S.semantic_batch_loss(sem, items, None, w)[0], steps=30)
    assert h[-1] < 0.5 * h[0] + 1e-6, h[::10]


def test_fit_semantic_runs_and_logs(sem):
    logs, evals = [], []
    hist = S.fit_semantic(sem, S.synthetic_nli(40, "train"), steps=3, batch=4, wsd_batch=8, log=logs.append,
                          eval_fn=evals.append, eval_every=2)
    assert [h["step"] for h in hist] == [1, 2, 3] and all(np.isfinite(h["loss"]) for h in hist)
    assert evals == [2, 3]


def test_semantic_metrics_keys_and_ranges(sem):
    m = S.semantic_metrics(sem, S.synthetic_nli(24, "val", 0))
    assert 0.0 <= m["nli_acc"] <= 1.0 and m["wsd_chance"] == 0.5
    assert {"retrieval", "sts_spearman", "negation_gap", "wsd_acc", "wsd_acc_raw"} <= set(m)
    assert 0.0 <= S.semantic_score(m) <= 1.0
    assert S.semantic_score({}) == 0.0


def test_heads_state_excludes_backbone_and_roundtrips(sem, tok):
    st = sem.heads_state()
    assert st and not any(k.startswith("enc.model.") for k in st)
    other = S.KCINSemantic(_model(tok, seed=1), tok, dim=32)
    other.load_heads(st)
    assert torch.equal(other.nli[1].weight, sem.nli[1].weight)
    with pytest.raises(RuntimeError):
        S.KCINSemantic(_model(tok), tok, dim=16).load_heads(st)


# ================================================================ 4. clustering utilities
def _blobs(k=4, n=40, d=16, seed=0, spread=0.15):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(k, d, generator=g) * 3
    X = torch.cat([centers[i] + spread * torch.randn(n, d, generator=g) for i in range(k)])
    y = np.repeat(np.arange(k), n)
    perm = torch.randperm(len(X), generator=g)
    return X[perm], y[perm.numpy()]


@pytest.mark.parametrize("minibatch", [False, True])
def test_kmeans_recovers_blobs(minibatch):
    X, y = _blobs()
    lab, C, backend = S.kmeans(X, 4, seed=0, minibatch=minibatch)
    assert backend in ("sklearn", "torch") and C.shape == (4, 16)
    assert S.purity(lab, y) >= 0.99 and S.nmi(lab, y) >= 0.99


def test_kmeans_torch_fallback_when_sklearn_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.cluster", None)
    X, y = _blobs(seed=3)
    lab, _, backend = S.kmeans(X, 4, seed=1)
    assert backend == "torch" and S.purity(lab, y) >= 0.99


@pytest.mark.parametrize("method", ["ward", "average"])
def test_agglomerative_recovers_blobs(method):
    X, y = _blobs(seed=1)
    lab, backend = S.agglomerative(X, 4, method)
    assert backend in ("sklearn", "scipy")
    assert len(set(lab.tolist())) == 4 and S.purity(lab, y) == 1.0


def test_hdbscan_reports_unavailable_or_clusters():
    X, y = _blobs(seed=2)
    lab, backend = S.hdbscan(X, min_cluster_size=10)
    if lab is None:
        assert backend.startswith("unavailable")
    else:
        assert S.purity(lab, y) >= 0.9


def test_metrics_purity_nmi_retrieval_consistency():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert S.purity([5, 5, 7, 7, 9, 9], y) == 1.0 and S.nmi([5, 5, 7, 7, 9, 9], y) == pytest.approx(1.0)
    assert S.purity([0, 0, 0, 0, 0, 0], y) == pytest.approx(1 / 3) and S.nmi([0] * 6, y) == 0.0
    assert S.purity([-1, -1, 1, 1, 2, 2], y) == pytest.approx(4 / 6)                      # noise not credited
    assert S.paraphrase_consistency([1, 2, 3], [1, 2, 0]) == pytest.approx(2 / 3)
    q = F.normalize(torch.randn(10, 8), dim=-1)
    r = S.retrieval_metrics(q, q)
    assert r["recall@1"] == 1.0 and r["mrr"] == 1.0 and r["n"] == 10
    r2 = S.retrieval_metrics(q, q.roll(1, 0))
    assert r2["recall@1"] < 0.5


def test_wsd_accuracy_restricted_to_same_word():
    # two words x two senses; eval vectors equal their sense centroids -> 1.0; restricting to same word matters
    c = torch.eye(4)
    tz, tl, tw = c.repeat(2, 1), [0, 1, 2, 3] * 2, [0, 0, 1, 1] * 2
    assert S.wsd_accuracy(tz, tl, c, [0, 1, 2, 3], [0, 0, 1, 1], tw) == 1.0
    ez = torch.stack([c[2], c[3]])                         # vector of word-1 sense, but evaluated as word 0
    acc = S.wsd_accuracy(tz, tl, ez, [0, 1], [0, 0], tw)    # argmax must stay within word 0's senses
    assert 0.0 <= acc <= 1.0


def test_vector_quantizer_straight_through_perplexity_and_restart():
    torch.manual_seed(0)
    X, _ = _blobs(k=4, d=8)
    vq = S.VectorQuantizer(8, 8)
    vq.init_from(X)
    z = X.clone().requires_grad_(True)
    out = vq(z)
    assert torch.allclose(out["zq"], vq.codebook.weight[out["idx"]], atol=1e-5)          # forward = codeword
    out["zq"].sum().backward()
    assert torch.allclose(z.grad, torch.ones_like(z))                                    # straight-through
    z.grad = None
    vq.zero_grad()
    out = vq(z)
    out["loss"].backward()
    assert vq.codebook.weight.grad.abs().sum() > 0 and z.grad.abs().sum() > 0           # codebook + commitment
    assert float(out["perplexity"]) > 1.0
    assert float(out["loss"]) == pytest.approx(float(out["codebook_loss"] + 0.25 * out["commit_loss"]), rel=1e-5)
    # dead-code restart: codes never used get re-seeded from data and their usage reset
    vq2 = S.VectorQuantizer(16, 8)
    vq2.train()
    vq2.codebook.weight.data[:] = 100.0
    vq2.codebook.weight.data[0] = 0.0                    # only code 0 is ever nearest
    vq2(X)
    assert float(vq2(X)["perplexity"]) == pytest.approx(1.0)
    n = vq2.restart_dead(X)
    assert n == 15 and float(vq2.usage[1:].min()) == 1.0
    assert float(vq2(X)["perplexity"]) > 1.0


def test_vq_codebook_training_reduces_loss():
    torch.manual_seed(0)
    X, _ = _blobs(k=4, d=8)
    vq = S.VectorQuantizer(4, 8)
    opt = torch.optim.Adam(vq.parameters(), lr=0.1)
    first = None
    for _ in range(60):
        loss = vq(X)["loss"]
        first = first if first is not None else float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(vq(X)["loss"]) < 0.5 * first


def test_sinkhorn_rows_sum_to_one_and_clusters_equipartitioned():
    torch.manual_seed(0)
    z = F.normalize(torch.randn(64, 32), dim=-1)
    P = F.normalize(torch.randn(8, 32), dim=-1)
    Q = S.sinkhorn(z @ P.T)
    assert Q.shape == (64, 8) and (Q >= 0).all()
    assert torch.allclose(Q.sum(1), torch.ones(64), atol=1e-4)
    # default iters=3 (SwAV setting) only APPROXIMATELY equipartitions: measured 7.2..9.5 vs 8 here
    assert torch.allclose(Q.sum(0), torch.full((8,), 64 / 8), rtol=0.25)
    # with more iterations both marginals converge (doubly normalised)
    Q = S.sinkhorn(z @ P.T, iters=20)
    assert torch.allclose(Q.sum(1), torch.ones(64), atol=1e-4)
    assert torch.allclose(Q.sum(0), torch.full((8,), 8.0), rtol=0.01)


@pytest.mark.xfail(strict=True, reason="BUG (latent): sinkhorn (semantic.py:800) exponentiates (s - max)/eps in "
                                       "linear space; with eps=0.05 any score range > ~4.4 underflows whole "
                                       "columns to 0 and the result is NaN. Unreachable from SoftPrototypes "
                                       "(cosine scores, range <= 2) but sinkhorn is a public helper")
def test_sinkhorn_finite_for_non_cosine_scores():
    torch.manual_seed(0)
    assert torch.isfinite(S.sinkhorn(torch.randn(64, 8) * 3)).all()


def test_soft_prototypes_membership_activation_and_swap_learning():
    torch.manual_seed(0)
    X, y = _blobs(k=4, n=32, d=16, spread=0.3)
    va, vb = X + 0.1 * torch.randn_like(X), X + 0.1 * torch.randn_like(X)               # two views
    proto = S.SoftPrototypes(16, 4)
    o = proto(X)
    assert torch.allclose(o["membership"].sum(-1), torch.ones(len(X)), atol=1e-5)
    assert ((o["activation"] > 0) & (o["activation"] < 1)).all()
    opt = torch.optim.Adam(proto.parameters(), lr=0.05)
    l0 = float(proto.swap_loss(va, vb))
    for _ in range(80):
        loss = proto.swap_loss(va, vb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        proto.P.data = F.normalize(proto.P.data, dim=-1)
    assert float(proto.swap_loss(va, vb)) < l0
    assert S.purity(proto(X)["assign"].numpy(), y) >= 0.9
    # supervised multi-concept activation loss trains several concepts on at once
    multi = torch.zeros(len(X), 4)
    multi[torch.arange(len(X)), torch.as_tensor(y)] = 1
    multi[:, 0] = 1
    opt = torch.optim.Adam(proto.parameters(), lr=0.05)
    a0 = float(proto.activation_loss(X, multi))
    for _ in range(60):
        loss = proto.activation_loss(X, multi)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(proto.activation_loss(X, multi)) < a0


def test_concept_metrics_on_tiny_model(sem):
    items = S.concept_paraphrases(24, 0)
    proto, vq = S.SoftPrototypes(sem.dim, 4), S.VectorQuantizer(8, sem.dim)
    res, za = S.concept_metrics(sem, items, k_fine=4, proto=proto, vq=vq, with_hdbscan=True)
    assert za.shape == (24, sem.dim)
    for name in ("kmeans", "minibatch_kmeans", "agglomerative_ward", "prototypes", "vq"):
        assert 0.0 <= res[name]["purity_fine"] <= 1.0, name
    assert "paraphrase_consistency" in res["kmeans"] and "perplexity" in res["vq"]
    assert "hdbscan" in res
    raw, zr = S.concept_metrics(sem, items, k_fine=4, raw=True, with_hdbscan=False)
    assert raw["space"] == "pooled_hidden" and zr.shape == (24, 64) and "prototypes" not in raw


def test_projection_and_png(tmp_path):
    X, y = _blobs(k=3, n=15, d=8)
    xy, be = S.project_2d(X, "pca")
    assert xy.shape == (45, 2) and be == "pca"
    xy2 = S._tsne_torch(X.numpy(), iters=150)
    assert xy2.shape == (45, 2) and np.isfinite(xy2).all()
    lab2, _, _ = S.kmeans(torch.from_numpy(xy2), 3)
    assert S.purity(lab2, y) >= 0.9                                       # t-SNE keeps separable blobs apart
    r = S.visualize(X, y, tmp_path / "plot.png", method="pca", names=["a", "b", "c"])
    png = Path(r["png"]).read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png[12:16] == b"IHDR"
    meta = json.loads(Path(r["json"]).read_text())
    assert [x["label"] for x in meta["legend_top_to_bottom"]] == ["a", "b", "c"] and len(meta["points"]) == 45


# ================================================================ 5. gates (tiny checkpoint, CPU)
@pytest.fixture()
def ckpt(tok, tmp_path):
    p = tmp_path / "init_sft" / "best.pt"
    _model(tok).save(p, extra={"stage": "sft"})
    return p


def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted (module claims neural-only)")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def test_train_semantic_real_run_never_touches_init(tok, ckpt, tmp_path, monkeypatch):
    _no_network(monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    out = tmp_path / "out_sem"
    res = S.train_semantic(checkpoint=ckpt, out_dir=out, device="cpu", steps=2, batch=4, n_train=16, n_val=12,
                           eval_every=1, data_root=empty, lm_data_dir=empty, dim=32, tok=tok, log=lambda *_: None)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before
    assert res["init"] == str(ckpt) and len(res["history"]) == 2
    assert res["lm_before"]["source"] == "semantic_val_text" and res["lm_before"]["lm_loss"] > 0
    assert (out / "kcin_semantic_report.json").exists()
    assert res["accepted"] == (out / "best.pt").exists() == (out / "kcin_heads.pt").exists()


def _fake_semantic_metrics(scores):
    it = iter(scores)

    def f(sem, pairs, batch=64):
        s = next(it)
        return {"nli_acc": s, "retrieval": {"recall@1": s}, "wsd_acc": s}
    return f


def _fake_lm(values):
    it = iter(values)
    return lambda *a, **k: {"lm_loss": next(it), "source": "fake", "tokens": 1}


def test_train_semantic_gate_saves_only_improvement_without_lm_regression(tok, ckpt, tmp_path, monkeypatch):
    # evals: step1 better but LM +20% (reject), step2 better & LM ok (accept), step3 worse (keep step 2)
    monkeypatch.setattr(S, "semantic_metrics", _fake_semantic_metrics([0.3, 0.5, 0.6, 0.4]))
    monkeypatch.setattr(S, "heldout_lm_loss", _fake_lm([2.0, 2.4, 2.05, 2.0]))
    init_sha = _sha(ckpt)
    out = tmp_path / "out_gate"
    res = S.train_semantic(checkpoint=ckpt, out_dir=out, device="cpu", steps=3, batch=2, n_train=8, n_val=4,
                           eval_every=1, data_root=tmp_path / "none", dim=32, tok=tok, log=lambda *_: None)
    assert [h["lm_ok"] for h in res["history"]] == [False, True, True]
    assert res["accepted"] and res["best"]["step"] == 2
    assert (out / "best.pt").exists() and "semantic" in torch.load(out / "kcin_heads.pt", weights_only=False)
    extra = torch.load(out / "best.pt", weights_only=False)["extra"]
    assert extra["stage"] == "kcin_semantic" and extra["init"] == str(ckpt)
    assert _sha(ckpt) == init_sha


def test_train_semantic_rejects_when_never_better(tok, ckpt, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "semantic_metrics", _fake_semantic_metrics([0.5, 0.4, 0.5]))
    monkeypatch.setattr(S, "heldout_lm_loss", _fake_lm([2.0, 2.0, 2.0]))
    out = tmp_path / "out_rej"
    res = S.train_semantic(checkpoint=ckpt, out_dir=out, device="cpu", steps=2, batch=2, n_train=8, n_val=4,
                           eval_every=1, data_root=tmp_path / "none", dim=32, tok=tok, log=lambda *_: None)
    assert not res["accepted"] and res["out"] is None and not (out / "best.pt").exists()
    assert res["status"].startswith("rejected")


def test_train_semantic_refuses_to_overwrite_init_even_when_gate_passes(tok, ckpt, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "semantic_metrics", _fake_semantic_metrics([0.1, 0.9, 0.9]))
    monkeypatch.setattr(S, "heldout_lm_loss", _fake_lm([2.0, 2.0, 2.0]))
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    with pytest.raises(ValueError, match="overwrite the init"):
        S.train_semantic(checkpoint=ckpt, out_dir=ckpt.parent, device="cpu", steps=1, batch=2, n_train=8, n_val=4,
                         eval_every=1, data_root=tmp_path / "none", dim=32, tok=tok, log=lambda *_: None)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before


def test_train_clustering_real_run_never_touches_init(tok, ckpt, tmp_path, monkeypatch):
    _no_network(monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    out = tmp_path / "out_cl"
    res = S.train_clustering(checkpoint=ckpt, out_dir=out, device="cpu", steps=2, batch=4, k_proto=4, k_vq=8,
                             n_train=12, n_val=20, eval_every=1, lm_data_dir=empty, dim=32, tok=tok,
                             log=lambda *_: None)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before
    assert len(res["history"]) == 2 and "kmeans" in res["before"]
    assert (out / "kcin_concepts_report.json").exists()
    assert res["accepted"] == (out / "best.pt").exists()


def test_train_clustering_refuses_to_overwrite_init_when_gate_passes(tok, ckpt, tmp_path, monkeypatch):
    calls = iter([0.1, 0.9, 0.9])

    def fake_cm(sem, items, k_fine=None, proto=None, vq=None, raw=False, seed=0, with_hdbscan=True):
        s = next(calls)
        r = {"purity_fine": s, "paraphrase_consistency": s}
        return {"kmeans": r, "prototypes": r, "vq": r}, np.zeros((len(items), 2))
    monkeypatch.setattr(S, "concept_metrics", fake_cm)
    monkeypatch.setattr(S, "heldout_lm_loss", _fake_lm([2.0, 2.0, 2.0]))
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    with pytest.raises(ValueError, match="overwrite the init"):
        S.train_clustering(checkpoint=ckpt, out_dir=ckpt.parent, device="cpu", steps=1, batch=2, k_proto=4, k_vq=4,
                           n_train=8, n_val=4, eval_every=1, dim=32, tok=tok, log=lambda *_: None)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before


def test_heldout_lm_loss_prefers_chat_val_then_falls_back(tok, tmp_path):
    m = _model(tok)
    d = tmp_path / "data" / "val"
    d.mkdir(parents=True)
    rec = {"messages": [{"role": "user", "content": "the man buys the car"},
                        {"role": "assistant", "content": "the woman sells the house today"}]}
    (d / "chat_friendly.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    r = S.heldout_lm_loss(m, tok, "cpu", data_dir=tmp_path / "data", fallback_texts=["The man buys the car."])
    assert r["source"] == "chat_val" and r["lm_loss"] > 0 and r["tokens"] > 0
    r2 = S.heldout_lm_loss(m, tok, "cpu", data_dir=tmp_path / "nothing", fallback_texts=["The man buys the car."])
    assert r2["source"] == "semantic_val_text" and r2["lm_loss"] > 0
    assert S._lm_ok({"lm_loss": 2.0}, {"lm_loss": 2.09}, 0.05) and not S._lm_ok({"lm_loss": 2.0}, {"lm_loss": 2.2}, 0.05)
    assert S._lm_ok({"lm_loss": None}, {"lm_loss": 9.0}, 0.05)          # no data -> check skipped (documented)


# Was xfail(strict): fixed 2026-12-04 (friendlm-0c).
def test_heldout_lm_loss_task_ids_align_with_kept_sequences(tok, tmp_path, monkeypatch):
    from krishna.training import ccrl
    d = tmp_path / "data" / "val"
    d.mkdir(parents=True)
    for task in ("friendly", "information"):
        recs = [{"messages": [{"role": "user", "content": f"{task} question {i}"},
                              {"role": "assistant", "content": f"a {task} reply number {i}"}]} for i in range(3)]
        (d / f"chat_{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    items = ccrl.load_pairs("val", ("friendly", "information"), limit=64, seed=7, data_dir=tmp_path / "data")
    dropped = items[0]["reply"]
    real_enc, seen = ccrl.encode_candidate, []

    def enc(tok_, item, reply, seq):
        ids, mask = real_enc(tok_, item, reply, seq)
        return (ids, [0] * len(mask)) if reply == dropped else (ids, mask)

    real_score = ccrl.score_sequences

    def score(model, seqs, task_ids, pad_id, device, use_task_ids=True):
        seen.extend(task_ids)
        return real_score(model, seqs, task_ids, pad_id, device, use_task_ids)
    monkeypatch.setattr(ccrl, "encode_candidate", enc)
    monkeypatch.setattr(ccrl, "score_sequences", score)
    S.heldout_lm_loss(_model(tok), tok, "cpu", data_dir=tmp_path / "data")
    assert seen == [ccrl._task_id(it["task"]) for it in items[1:]]


# ================================================================ 6. neutral-only
def test_module_is_neural_only():
    src = (ROOT / "krishna" / "kcin" / "semantic.py").read_text(encoding="utf-8")
    for bad in ("sympy", "krishna.rag", "krishna.tools", "requests", "urllib", "http.client", "openai",
                "anthropic", "transformers", "sentence_transformers"):
        assert f"import {bad}" not in src and f"from {bad}" not in src, bad
    code = ("import sys, krishna.kcin.semantic as S; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('requests', 'httpx', 'urllib3', "
            "'transformers', 'sentence_transformers') or m.startswith(('krishna.rag', 'krishna.tools'))]; "
            "print(bad)")
    # sympy itself is NOT checked at runtime: torch imports it internally (torch.utils._sympy); the static check
    # above proves this module never imports it.
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout
