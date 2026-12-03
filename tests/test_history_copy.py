"""History copying (root-cause audit 2026-12-04): the SFT model preferred repeating its own previous reply over
answering the new message. Tests the measurement (`prev_copy_beats_true`), the previous-reply extraction, the
CLI-reachable negative mix (`--neg-mix`, so the existing `multi_turn` negative can actually be trained) and that a
typed mix reaches train_ccrl."""
import pytest
from typer.testing import CliRunner

from krishna.training import ccrl as K
from tests.test_ccrl import _data, _model, _tok


def test_previous_reply_is_latest_earlier_assistant_turn():
    it = {"msgs": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there friend"},
                   {"role": "user", "content": "how are you"}, {"role": "assistant", "content": "I am fine thanks"},
                   {"role": "user", "content": "my dog died"}], "reply": "I am so sorry for your loss."}
    assert K.previous_reply(it) == "I am fine thanks"
    single = {"msgs": [{"role": "user", "content": "hi"}], "reply": "hello"}
    assert K.previous_reply(single) is None
    same = {"msgs": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "I am so sorry for your loss."},
                     {"role": "user", "content": "b"}], "reply": "I am so sorry for your loss."}
    assert K.previous_reply(same) is None                     # identical to the true reply: not a negative


def test_parse_neg_mix():
    assert K.parse_neg_mix("original") is None and K.parse_neg_mix(None) is None and K.parse_neg_mix("") is None
    assert K.parse_neg_mix("default") == K.DEFAULT_NEG_MIX
    assert K.parse_neg_mix("multi_turn=0.5, context_swap=0.5") == {"multi_turn": 0.5, "context_swap": 0.5}
    for bad in ("copy=1", "multi_turn=x", "multi_turn=-1", "multi_turn=0"):
        with pytest.raises(ValueError):
            K.parse_neg_mix(bad)


def test_evaluate_reports_prev_copy(tmp_path):
    tok = _tok(tmp_path)
    data = _data(tmp_path)
    r = K.evaluate_context_sensitivity(_model(tok), tok, "cpu", n=6, k=3, seq=200, tasks=("friendly",),
                                       data_dir=data)
    assert r["n_prev"] == r["n"] == 6                          # every toy dialogue has an earlier reply
    assert 0.0 <= r["prev_copy_beats_true"] <= 1.0


def test_neg_mix_reaches_train_ccrl(tmp_path, monkeypatch):
    import krishna.cli as cli
    import krishna.training.ccrl as ccrl
    seen = {}

    def fake_train(*a, **kw):
        seen.update(kw)
        return {"before": {}, "best": None, "accepted": False}

    monkeypatch.setattr(ccrl, "train_ccrl", fake_train)
    monkeypatch.setattr(cli, "_tok", lambda: None)
    ck = tmp_path / "sft.pt"
    ck.write_bytes(b"")
    res = CliRunner().invoke(cli.app, ["train", "contrastive-response", "--checkpoint", str(ck), "--device", "cpu",
                                       "--neg-mix", "multi_turn=0.4,context_swap=0.6", "--loss", "both"])
    assert res.exit_code == 0, res.output
    assert seen["neg_mix"] == {"multi_turn": 0.4, "context_swap": 0.6} and seen["loss"] == "both"
    bad = CliRunner().invoke(cli.app, ["train", "contrastive-response", "--checkpoint", str(ck), "--neg-mix", "x=1"])
    assert bad.exit_code != 0
