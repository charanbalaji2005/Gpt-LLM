"""KCIN emotional / social intelligence (krishna/kcin/emotion.py) on tiny CPU models.

Checks the module docstring's claims with tmp data only: GoEmotions (+ per-rater votes), DailyDialog (numpy-repr
turns), factual neutral path, weak social-intent rules, turn spans / truncation, causal turn pooling, recurrent
state vs reset_history, gated reply-only conditioning that is bit-identical at init, gradient flow of every head
into backbone.blocks[0], loss decrease on a fixed batch, calibration utilities, persistence, and the train_emotion
gate (never writes the init checkpoint; saves only when LM / neutral / F1 conditions hold).
"""
import hashlib
import json
import random
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import emotion as E
from krishna.model.friendlm import FriendLM

ROOT = Path(__file__).resolve().parents[1]
WORDS = ("i am so sad my dog died today what is the capital of france please help me hello hi there got the job "
         "happy angry tired thanks great news sorry to hear that how are you fine good").split()
GOEMO_DIR = ("emotion", "debarshichanda__goemotions", "data")
VOTES_DIR = ("emotion", "shivamb__go-emotions-google-emotions-dataset")
DD_DIR = ("friendly", "thedevastator__dailydialog-multi-turn-dialog-with-intention-and")


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    from krishna.training.data import SYSTEM_PROMPT
    r = random.Random(0)
    texts = [" ".join(r.choices(WORDS, k=10)) for _ in range(300)] + [SYSTEM_PROMPT] * 5
    return KrishnaTokenizer.train(texts, 500, tmp_path_factory.mktemp("emotok") / "tok.json", min_frequency=1)


def _model(tok, seed=0):
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=256, lstm_hidden=32, use_lstm_memory=False)
    torch.manual_seed(seed)
    return FriendLM(cfg)


@pytest.fixture()
def model(tok):
    return _model(tok)


@pytest.fixture()
def emo():
    torch.manual_seed(0)
    return E.EmotionModule(64)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _b0grad(model) -> float:
    return float(sum(p.grad.abs().sum() for p in model.backbone.blocks[0].parameters() if p.grad is not None))


GOEMO_ROWS = [("I am so happy, I got the job!", "17", "e1"),          # joy
              ("my dog died today", "25", "e2"),                     # sadness
              ("what is the capital of france", "27", "e3"),         # neutral
              ("thanks, great news, so happy", "15,17", "e4"),       # gratitude + joy (mixed)
              ("i am so angry", "2", "e5"),                          # anger
              ("hello how are you", "27", "e6")]


def _raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    g = raw.joinpath(*GOEMO_DIR)
    g.mkdir(parents=True)
    for split in ("train", "dev", "test"):
        (g / f"{split}.tsv").write_text("".join(f"{t}\t{l}\t{i}\n" for t, l, i in GOEMO_ROWS), encoding="utf-8")
    v = raw.joinpath(*VOTES_DIR)
    v.mkdir(parents=True)
    head = ["id", "text", "example_very_unclear"] + E.FINE
    rows = []

    def vote(i, labs, unclear=False):
        rows.append([i, "t", "TRUE" if unclear else "FALSE"] + ["1" if f in labs else "0" for f in E.FINE])
    vote("e1", {"joy"}), vote("e1", {"joy"}), vote("e1", {"neutral"}), vote("e1", {"anger"}, unclear=True)
    vote("e2", {"sadness"}), vote("e2", {"sadness", "grief"})
    (v / "go_emotions_dataset.csv").write_text("\n".join(",".join(r) for r in [head] + rows) + "\n",
                                               encoding="utf-8")
    d = raw.joinpath(*DD_DIR)
    d.mkdir(parents=True)
    dd = [("['Hello , how are you ? ' ' I am so happy , I got the job ! '\n ' Great news ! ']", "[2 1 1]", "[0 4 4]"),
          ("['My dog died today . ' \"I'm so sorry to hear that . \"]", "[1 1]", "[5 5]"),
          ("['Please help me . ' ' Sure . ' ' Thanks ! ']", "[3 4 1]", "[0 0 9]"),   # emotion 9 invalid -> cut
          ("['Only one turn . ']", "[1]", "[0]"),                                        # < 2 turns -> dropped
          ("['a' 'b']", "[1 1 1]", "[0 0 0]")]                                         # length mismatch -> dropped
    for name in ("train.csv", "validation.csv", "test.csv"):
        with open(d / name, "w", encoding="utf-8", newline="") as fh:
            import csv
            w = csv.writer(fh)
            w.writerow(["dialog", "act", "emotion"])
            w.writerows(dd)
    return raw


def _processed(tmp: Path) -> Path:
    data = tmp / "data"
    for split in ("train", "val", "test"):
        d = data / split
        d.mkdir(parents=True)
        info = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "it is paris for sure"}]}
                for q in ("what is the capital of france", "i am so sad, what is the capital of france",
                          "how are you fine good")]
        (d / "chat_information.jsonl").write_text("".join(json.dumps(r) + "\n" for r in info), encoding="utf-8")
        fr = [{"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}
              for u, a in (("my dog died today", "i am so sorry to hear that"),
                           ("i got the job", "great news, i am so happy for you"),
                           ("hello how are you", "i am fine thanks how are you"))]
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fr), encoding="utf-8")
    return data


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return _raw(tmp_path_factory.mktemp("emoraw"))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _processed(tmp_path_factory.mktemp("emodata"))


# ================================================================ 1. data + weak labels
def test_load_goemotions_with_rater_votes(raw):
    ex = {e["messages"][0]["content"]: e for e in E.load_goemotions("train", raw)}
    assert len(ex) == len(GOEMO_ROWS) and len(E.load_goemotions("val", raw)) == len(GOEMO_ROWS)   # val -> dev.tsv
    j = ex["I am so happy, I got the job!"]
    lab = j["turn_labels"][0]
    assert j["gold28"] == [E.FINE.index("joy")] and lab["fine"][E.FINE.index("joy")] == 1.0 and sum(lab["fine"]) == 1
    assert lab["fine_mask"] == [1.0] * 28
    # 3 clear raters (the 'very unclear' anger rater is skipped): joy, joy, neutral
    assert lab["intensity"] == pytest.approx(2 / 3)
    assert sum(lab["coarse"]) == pytest.approx(1.0)
    assert lab["coarse"][E.NEUTRAL_COARSE] == pytest.approx(1 / 3)
    assert lab["coarse"][E.FINE_TO_COARSE[E.FINE.index("joy")]] == pytest.approx(2 / 3)
    assert lab["coarse"][E.FINE_TO_COARSE[E.FINE.index("anger")]] == 0.0
    assert all(-1.0 <= v <= 1.0 for v in lab["vad"])
    # no votes: hard gold -> intensity 1 for emotional, 0 for neutral; mixed gold keeps both labels on
    assert ex["i am so angry"]["turn_labels"][0]["intensity"] == 1.0
    neu = ex["what is the capital of france"]["turn_labels"][0]
    assert neu["intensity"] == 0.0 and neu["coarse"][E.NEUTRAL_COARSE] == 1.0
    mixed = ex["thanks, great news, so happy"]["turn_labels"][0]
    assert sum(mixed["fine"]) == 2.0
    assert E.load_goemotions("train", raw.parent / "nothing") == []
    assert len(E.load_goemotions("train", raw, limit=3)) == 3


def test_load_dailydialog_numpy_repr_turns(raw):
    dd = E.load_dailydialog("train", raw)
    assert len(dd) == 3 and len(E.load_dailydialog("val", raw)) == 3
    d0 = dd[0]
    assert [m["content"] for m in d0["messages"]] == ["Hello , how are you ?", "I am so happy , I got the job !",
                                                       "Great news !"]
    assert [m["role"] for m in d0["messages"]] == ["user", "assistant", "user"]
    l0, l1 = d0["turn_labels"][0], d0["turn_labels"][1]
    assert l0["fine"][E.FINE.index("neutral")] == 1.0 and l1["fine"][E.FINE.index("joy")] == 1.0
    assert sum(l0["fine_mask"]) == 7 and all(l0["fine_mask"][E.FINE.index(e)] == 1.0 for e in E.DD_EMOTIONS)
    assert l0["intent"][E.SOCIAL_INTENTS.index("question")] == 1                     # act 2 = question
    assert dd[1]["messages"][1]["content"] == "I'm so sorry to hear that ."              # double-quoted numpy item
    assert dd[1]["turn_labels"][0]["fine"][E.FINE.index("sadness")] == 1.0
    assert len(dd[2]["messages"]) == 2                                                   # invalid emotion id cuts
    assert dd[2]["turn_labels"][0]["intent"][E.SOCIAL_INTENTS.index("request")] == 1     # act 3 = directive
    assert E._parse_np_strlist("['a' 'b'\n \"c'd\"]") == ["a", "b", "c'd"]
    assert E._parse_np_strlist("['unterminated") == []


def test_load_factual_neutral_path(data):
    f = E.load_factual("train", data, tasks=("information",), limit=10)
    texts = [x["messages"][0]["content"] for x in f]
    assert "what is the capital of france" in texts
    assert not any("sad" in t for t in texts)                                          # emotion vocabulary excluded
    lab = f[0]["turn_labels"][0]
    assert lab["coarse"][E.NEUTRAL_COARSE] == 1.0 and sum(lab["coarse"]) == 1.0
    assert lab["fine"][E.NEUTRAL_FINE] == 1.0 and sum(lab["fine"]) == 1.0 and lab["intensity"] == 0.0


@pytest.mark.parametrize("text,on", [
    ("Why is the sky blue?", {"question"}),
    ("Please help me write a letter", {"request"}),
    ("Ugh, I hate this, I'm so tired of everything", {"venting"}),
    ("hi there", {"greeting"}),
    ("I got the job! Good news everyone", {"sharing_good_news"}),
    ("My dog died yesterday", {"sharing_bad_news"}),
    ("The report is on the table", set()),
])
def test_social_intent_weak_rules(text, on):
    got = {k for k, v in zip(E.SOCIAL_INTENTS, E.social_intent(text)) if v}
    assert on <= got and (got == on or not on)


def test_label_space_and_vad_lexicon():
    assert len(E.FINE) == 28 and len(E.COARSE) == 8 and E.COARSE[E.NEUTRAL_COARSE] == "neutral"
    assert E.VAD_LEXICON.shape == (28, 3) and float(E.VAD_LEXICON.abs().max()) <= 1.0
    assert not any("sarcas" in n or "irony" in n for n, _ in E.EmotionModule(16).named_children())  # documented omission
    assert E.vad_of([0.0] * 28) == E.VAD_LEXICON[E.NEUTRAL_FINE].tolist()
    assert E.is_factual_prompt("What is 2 + 2?") and not E.is_factual_prompt("I feel sad, what is 2 + 2?")


# ================================================================ 2. encoding
def test_turn_spans_and_encode_example(tok):
    msgs = [{"role": "user", "content": "my dog died today"}, {"role": "assistant", "content": "i am so sad"},
            {"role": "user", "content": "what is the capital of france"}]
    labs = {0: E.neutral_label("a"), 1: E.neutral_label("b"), 2: E.neutral_label("c")}
    ids, spans, new = E.encode_example(tok, {"messages": msgs, "turn_labels": labs}, 256)
    assert [r for _, _, r in spans] == [0, 1, 0]                                     # system / gen prompt not turns
    for (s, e, _), m in zip(spans, msgs):
        assert ids[e] == tok.end_turn_id
        assert tok.decode(ids[s:e + 1]).strip() == m["content"]
    assert sorted(new) == [0, 1, 2]
    # truncation drops the OLDEST turns first and re-indexes the labels onto the remaining spans
    full = len(ids)
    one_less = len(E.encode_example(tok, {"messages": msgs[1:]}, 256)[0])
    ids2, spans2, new2 = E.encode_example(tok, {"messages": msgs, "turn_labels": labs}, one_less)
    assert len(ids2) <= one_less < full and len(spans2) == 2 and sorted(new2) == [0, 1]
    assert new2[0] is labs[1] and new2[1] is labs[2]
    assert tok.decode(ids2[spans2[1][0]:spans2[1][1] + 1]).strip() == msgs[2]["content"]


# ================================================================ 3. module behaviour
def _ex(text, fine_name, **only):
    lab = E.goemotion_label(text, [E.FINE.index(fine_name)], None)
    if only:
        lab = {**{k: None for k in ("fine", "coarse", "intensity", "vad", "intent")}, "fine_mask": None, **only}
        if lab.get("fine") is not None:
            lab["fine_mask"] = [1.0] * 28
    return {"messages": [{"role": "user", "content": text}], "turn_labels": {0: lab}}


@pytest.mark.parametrize("head", ["fine", "coarse", "intensity", "vad", "intent"])
def test_each_emotion_head_loss_reaches_backbone_block0(tok, model, emo, head):
    full = E.goemotion_label("my dog died today", [E.FINE.index("sadness")], None)
    ex = _ex("my dog died today", "sadness", **{head: full[head]})
    loss, st = E.emotion_batch_loss(model, emo, tok, [ex, _ex("i got the job", "joy", **{head: full[head]})],
                                    160, "cpu")
    assert torch.isfinite(loss) and st[head] > 0
    others = [k for k in st if k != head]
    assert all(st[k] == 0.0 for k in others)                                         # only that head supervised
    loss.backward()
    assert _b0grad(model) > 0, head


def test_conditioned_lm_identical_at_init_and_gradients(tok, model, emo, data):
    from krishna.training.ccrl import load_pairs
    items = load_pairs("train", ("friendly",), data_dir=data)
    loss, st = E.lm_loss(model, emo, tok, items, 160, "cpu")
    assert torch.equal(st["logits"], st["plain_logits"])                             # alpha = 0: bit-identical
    assert st["lm"] == st["lm_plain"]
    loss.backward()
    assert _b0grad(model) > 0
    assert emo.alpha.grad is not None and float(emo.alpha.grad.abs()) > 0             # the gate itself can learn


def test_conditioning_only_at_reply_positions_and_reply_does_not_leak(tok, model, emo):
    from krishna.training.data import SYSTEM_PROMPT
    with torch.no_grad():
        emo.alpha.fill_(1.0)
    base = [{"role": "user", "content": "my dog died today"}]
    x1 = tok.encode_chat(base + [{"role": "assistant", "content": "i am so sorry"}], task="friendly",
                         system=SYSTEM_PROMPT)[0]
    x2 = tok.encode_chat(base + [{"role": "assistant", "content": "great news happy"}], task="friendly",
                         system=SYSTEM_PROMPT)[0]
    T = min(len(x1), len(x2))
    X = torch.tensor([x1[:T], x2[:T]])
    with torch.no_grad():
        lg, info = E.conditioned_lm(model, emo, tok, X, torch.zeros(2, dtype=torch.long), return_plain=True)
    b = int(info["boundary"][0])
    assert tok.decode([x1[b - 1]], skip_special=False).strip() == "<ASSISTANT>"
    assert torch.equal(lg[:, :b], info["plain_logits"][:, :b])                       # prompt untouched
    assert not torch.allclose(lg[:, b:], info["plain_logits"][:, b:])                # reply conditioned
    # delta comes from the last USER turn before the boundary: reply tokens never change it
    assert torch.allclose(info["gate"][0], info["gate"][1], atol=1e-6)
    d = (lg - info["plain_logits"])[:, b]
    assert torch.allclose(d[0], d[1], atol=1e-5)


def test_turn_vector_is_causal(tok, model, emo):
    a = [{"role": "user", "content": "my dog died today"}, {"role": "assistant", "content": "i am so sorry"},
         {"role": "user", "content": "thanks"}]
    b = [a[0], {"role": "assistant", "content": "great news happy hello"}, {"role": "user", "content": "what"}]
    outs = []
    for msgs in (a, b):
        ids, spans, _ = E.encode_example(tok, {"messages": msgs}, 256)
        with torch.no_grad():
            _, h = E.emotion_forward(model, emo, torch.tensor([ids]), [spans])
        outs.append(h)
    assert torch.allclose(outs[0]["coarse"][0, 0], outs[1]["coarse"][0, 0], atol=1e-5)   # turn 0 unaffected
    assert torch.allclose(outs[0]["state"][0, 0], outs[1]["state"][0, 0], atol=1e-5)
    assert not torch.allclose(outs[0]["state"][0, 1], outs[1]["state"][0, 1], atol=1e-4)


def test_recurrent_state_vs_reset_history(emo):
    torch.manual_seed(0)
    pooled = torch.randn(1, 3, 64)
    roles = torch.tensor([[0, 1, 0]])
    tm = torch.ones(1, 3, dtype=torch.bool)
    p2 = pooled.clone()
    p2[0, 0] += 5.0                                                                  # change only turn 0
    with torch.no_grad():
        h1, h2 = emo.turns(pooled, roles, tm), emo.turns(p2, roles, tm)
        r1, r2 = emo.turns(pooled, roles, tm, reset_history=True), emo.turns(p2, roles, tm, reset_history=True)
    assert not torch.allclose(h1["coarse"][0, 2], h2["coarse"][0, 2])                # history carried
    assert torch.allclose(r1["coarse"][0, 2], r2["coarse"][0, 2])                    # reset: s_0 = 0 per turn
    assert torch.allclose(r1["coarse"][0, 0], h1["coarse"][0, 0], atol=1e-6)         # first turn identical
    assert ((h1["intensity"] >= 0) & (h1["intensity"] <= 1)).all() and h1["vad"].abs().max() <= 1


def test_neutral_gate_suppresses_conditioning(emo):
    with torch.no_grad():
        emo.alpha.fill_(2.0)
    N, d_e = 2, emo.d_e
    coarse = torch.zeros(2, N, 8)
    coarse[0, :, E.NEUTRAL_COARSE] = 30.0                                            # row 0 confidently neutral
    coarse[1, :, 1] = 30.0
    heads = {"coarse": coarse, "state": torch.randn(2, N, d_e), "vad": torch.zeros(2, N, 3),
             "intensity": torch.zeros(2, N)}
    delta, gate = emo.condition(heads, torch.tensor([1, 1]))
    assert float(gate[0]) < 1e-6 and float(delta[0].abs().max()) < 1e-5
    assert float(gate[1]) > 0.99 and float(delta[1].abs().max()) > 1e-4


def test_emotion_loss_decreases_on_fixed_batch(tok, model, emo, raw):
    batch = E.load_goemotions("train", raw)
    opt = torch.optim.Adam(list(model.parameters()) + list(emo.parameters()), lr=2e-3)
    hist = []
    for _ in range(40):
        loss, _ = E.emotion_batch_loss(model, emo, tok, batch, 160, "cpu")
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    assert hist[-1] < 0.5 * hist[0], hist[::10]
    p = E.predict(model, emo, tok, batch, "cpu", seq=160)
    gold = torch.tensor([max(range(8), key=lambda i: lab["coarse"][i]) for lab in p["labels"]])
    assert float((p["coarse"].argmax(-1) == gold).float().mean()) >= 0.8


# ================================================================ 4. metrics / calibration / runtime
def test_metric_utilities():
    assert E.macro_f1([{0}, {1}], [{0}, {1}], 5) == 1.0                              # absent labels excluded
    assert E.macro_f1([{0}, {0}], [{0}, {1}], 2) == pytest.approx((2 / 3 + 0) / 2)
    a = torch.arange(10.0)
    assert E.pearson(a, 2 * a + 1) == pytest.approx(1.0) and E.pearson(a, torch.ones(10)) == 0.0
    torch.manual_seed(0)
    gold = torch.randint(0, 8, (400,))
    noisy = torch.where(torch.rand(400) < 0.6, gold, torch.randint(0, 8, (400,)))
    logits = 10.0 * torch.nn.functional.one_hot(noisy, 8).float()                    # over-confident
    assert E.fit_temperature(logits, gold) > 1.5
    probs = torch.tensor([[0.3, 0.9], [0.1, 0.8], [0.35, 0.2]])
    g = torch.tensor([[1, 1], [0, 1], [1, 0]])
    thr = E.fit_thresholds(probs, g)
    assert 0.1 < float(thr[0]) <= 0.3 and E.fine_sets(probs, thr)[1] == {1}
    assert E.fine_sets(torch.tensor([[0.1, 0.2]]), torch.tensor([0.5, 0.5])) == [{1}]   # argmax fallback
    u = E.uncertainty(torch.tensor([[10.0] + [0.0] * 7, [0.0] * 8]))
    assert u["uncertain"].tolist() == [False, True]
    assert float(u["entropy"][1]) == pytest.approx(1.0) and float(u["entropy"][0]) < 0.05


def test_validate_reports_all_metrics(tok, model, emo, raw, data):
    from krishna.training.ccrl import load_pairs
    sets = {"goemo": E.load_goemotions("dev", raw), "dd": E.load_dailydialog("val", raw),
            "factual": E.load_factual("val", data), "lm": load_pairs("val", ("friendly",), data_dir=data)}
    res = E.validate(model, emo, tok, sets, "cpu", seq=160, fit_calibration=True)
    for k in ("macro_f1_28", "macro_f1_28_tuned", "macro_f1_8", "acc_8", "vad_r_valence", "intensity_r",
              "ece_8_raw", "ece_8_calibrated", "mean_norm_entropy", "pred_mixed_rate", "gold_mixed_rate",
              "dd_macro_f1_7_history", "dd_macro_f1_7_no_history", "history_gain_f1", "intent_macro_f1_weak",
              "neutral_on_factual", "mean_cond_gate_factual", "lm_cond", "lm_plain", "emotion_dependence_kl",
              "cond_gate_alpha"):
        assert k in res, k
    assert res["gold_mixed_rate"] == pytest.approx(1 / 6, abs=1e-3)
    assert res["lm_cond"] == res["lm_plain"] and res["emotion_dependence_kl"] == 0.0  # alpha=0 at init
    assert 0.5 <= float(emo.temperature) <= 5.0


def test_analyze_generate_and_persistence(tok, model, emo, tmp_path):
    msgs = [{"role": "user", "content": "my dog died today"}, {"role": "assistant", "content": "i am so sorry"},
            {"role": "user", "content": "thanks"}]
    out = E.analyze(model, emo, tok, msgs, "cpu")
    assert [o["role"] for o in out] == ["user", "assistant", "user"]
    for o in out:
        assert sum(o["coarse"].values()) == pytest.approx(1.0, abs=1e-3) and len(o["top_fine"]) == 3
        assert o["uncertain"] == (o["confidence"] < 0.5)
    s = E.generate_reply(model, emo, tok, msgs, max_new_tokens=4)
    assert isinstance(s, str)
    with torch.no_grad():
        emo.alpha.fill_(0.3)
        emo.temperature.fill_(1.7)
    E.save_emotion(emo, tmp_path / "e.pt", {"k": 1})
    e2, extra = E.load_emotion(tmp_path / "e.pt")
    assert extra == {"k": 1} and float(e2.temperature) == pytest.approx(1.7)
    assert all(torch.equal(a, b) for a, b in zip(emo.state_dict().values(), e2.state_dict().values()))


# ================================================================ 5. train_emotion gate
@pytest.fixture()
def ckpt(tok, tmp_path):
    p = tmp_path / "knb_sft" / "best.pt"
    _model(tok).save(p, extra={"stage": "sft"})
    return p


def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted (module claims neural-only)")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def test_train_emotion_real_tiny_run_never_touches_init(tok, ckpt, raw, data, tmp_path, monkeypatch):
    _no_network(monkeypatch)
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    out = tmp_path / "out_emo"
    res = E.train_emotion(init=ckpt, out_dir=out, device="cpu", tok=tok, steps=2, batch=2, lm_batch=2, seq=160,
                          eval_every=1, eval_n=6, eval_dd=3, eval_factual=3, eval_lm=3, raw_dir=raw, data_dir=data,
                          n_train=8, log=lambda *_: None)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before
    assert len(res["history"]) == 2 and (out / "emotion_train_report.json").exists()
    assert res["accepted"] == (out / "best.pt").exists() == (out / "emotion.pt").exists()
    if res["accepted"]:
        e2, meta = E.load_emotion(out / "emotion.pt")
        assert float(e2.trained) == 1.0 and meta["init"] == str(ckpt)


def test_train_emotion_refuses_out_dir_equal_to_init(tok, ckpt, raw, data):
    before = {p.name: _sha(p) for p in ckpt.parent.iterdir()}
    with pytest.raises(ValueError, match="overwrite the init"):
        E.train_emotion(init=ckpt, out_dir=ckpt.parent, device="cpu", tok=tok, steps=1, raw_dir=raw, data_dir=data)
    assert {p.name: _sha(p) for p in ckpt.parent.iterdir()} == before


def test_train_emotion_gate_conditions(tok, ckpt, raw, data, tmp_path, monkeypatch):
    # evals: 1 LM regressed, 2 neutral-on-factual too low, 3 passes, 4 passes but lower F1 (not saved)
    evs = iter([{"lm_plain": 2.0},
                {"lm_cond": 2.5, "neutral_on_factual": 0.9, "macro_f1_8": 0.5, "macro_f1_28": 0.5},
                {"lm_cond": 2.0, "neutral_on_factual": 0.3, "macro_f1_8": 0.5, "macro_f1_28": 0.5},
                {"lm_cond": 2.05, "neutral_on_factual": 0.9, "macro_f1_8": 0.3, "macro_f1_28": 0.2},
                {"lm_cond": 2.0, "neutral_on_factual": 0.9, "macro_f1_8": 0.2, "macro_f1_28": 0.2}])

    def fake_validate(model, emo, tok_, sets, device, seq=256, fit_calibration=False):
        return {"macro_f1_8": 0.0} if fit_calibration else next(evs)
    monkeypatch.setattr(E, "validate", fake_validate)
    init_sha = _sha(ckpt)
    out = tmp_path / "gate"
    res = E.train_emotion(init=ckpt, out_dir=out, device="cpu", tok=tok, steps=4, batch=2, lm_batch=2, seq=160,
                          eval_every=1, raw_dir=raw, data_dir=data, n_train=8, log=lambda *_: None)
    assert [(h["lm_ok"], h["neutral_ok"]) for h in res["history"]] == [(False, True), (True, False), (True, True),
                                                                      (True, True)]
    assert res["accepted"] and res["best"]["step"] == 3
    assert torch.load(out / "best.pt", weights_only=False)["extra"]["step"] == 3
    assert _sha(ckpt) == init_sha


def test_evaluate_emotion_needs_both_files(tok, tmp_path):
    with pytest.raises(FileNotFoundError):
        E.evaluate_emotion(checkpoint=tmp_path / "nope" / "best.pt", device="cpu", tok=tok)


# ================================================================ 6. neutral-only
def test_module_is_neural_only():
    src = (ROOT / "krishna" / "kcin" / "emotion.py").read_text(encoding="utf-8")
    for bad in ("sympy", "krishna.rag", "krishna.tools", "requests", "urllib", "http.client", "openai",
                "anthropic", "transformers"):
        assert f"import {bad}" not in src and f"from {bad}" not in src, bad
    code = ("import sys, krishna.kcin.emotion as E; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('requests', 'httpx', 'urllib3', "
            "'transformers') or m.startswith(('krishna.rag', 'krishna.tools'))]; print(bad)")
    # sympy itself is NOT checked at runtime: torch imports it internally (torch.utils._sympy); the static check
    # above proves this module never imports it.
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout
