"""Learning cortex: feedback lifecycle, approved-only learning, validation gate, rollback."""
import json
import random

import pytest
import torch

from krishna.config import ModelConfig


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    import krishna.training.data as D
    import krishna.tracking as tr
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    words = "hello how are you sad happy exam paris capital what why yes no python list sorry great".split()
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(words, k=10)) for _ in range(300)], 500,
                                 tmp_path / "tok.json", min_frequency=1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = [{"task": "friendly", "messages": [{"role": "user", "content": " ".join(rnd.choices(words, k=5))},
                                                   {"role": "assistant", "content": "hello how are you"}]}
                for _ in range(40)]
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(D, "PROCESSED_DIR", tmp_path / "data")
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=256, lstm_hidden=32)
    torch.manual_seed(0)
    m = FriendLM(cfg)
    ck = tmp_path / "ck" / "best.pt"
    m.save(ck)
    from krishna.brain.learning import FeedbackStore
    return tok, ck, FeedbackStore(tmp_path / "fb.sqlite")


def test_feedback_lifecycle(setup):
    _, _, st = setup
    a = st.add("hi", "Good luck!", -1, "Hello! How are you?")
    b = st.add("thanks", "You're welcome!", 1)
    assert [f["status"] for f in st.list()] == ["pending", "pending"]
    assert st.set_status(a, "approved") and st.set_status(b, "rejected")
    assert [f["id"] for f in st.list("approved")] == [a]


def test_nothing_learned_without_approval(setup):
    from krishna.brain.learning import learn_from_feedback
    tok, ck, st = setup
    st.add("hi", "Good luck!", -1, "Hello! How are you?")                 # pending only
    before = ck.read_bytes()
    res = learn_from_feedback(ck, tok, torch.device("cpu"), log=lambda *a: None, store=st, steps=3, seq=200)
    assert res["status"] == "nothing_to_learn" and ck.read_bytes() == before


def test_learn_accept_and_rollback(setup):
    from krishna.brain.learning import learn_from_feedback, rollback
    tok, ck, st = setup
    i = st.add("hello how", "sad exam", -1, "hello how are you")
    st.set_status(i, "approved")
    res = learn_from_feedback(ck, tok, torch.device("cpu"), log=lambda *a: None, store=st, steps=5, lr=1e-3,
                              seq=200, max_regress=10.0, ewc_lambda=1.0)
    assert res["status"] == "accepted" and "ewc" in res["last_losses"] and "unlikelihood" in res["last_losses"]
    assert (ck.parent / "best.prev.pt").exists()
    assert st.list("used") and not st.list("approved")
    assert rollback(ck) and ck.read_bytes() == (ck.parent / "best.prev.pt").read_bytes()


def test_regression_is_rejected(setup):
    from krishna.brain.learning import learn_from_feedback
    tok, ck, st = setup
    i = st.add("hello", "x", -1, "python list python list python list")
    st.set_status(i, "approved")
    before = ck.read_bytes()
    res = learn_from_feedback(ck, tok, torch.device("cpu"), log=lambda *a: None, store=st, steps=30, lr=5e-2,
                              seq=200, max_regress=-1.0)                    # impossible gate: must reject
    assert res["status"] == "rejected" and ck.read_bytes() == before
    assert (ck.parent / "learn_rejected.pt").exists() and st.list("approved")
