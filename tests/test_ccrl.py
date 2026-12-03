"""CCRL: false-negative filter, candidate construction, final-reply masking, gradient flow, gate, CLI wiring."""
import json
import random

import torch

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM
from krishna.training import ccrl as K

WORDS = "hello how are you sad happy exam dog cat job new died lost won great sorry loss congrats".split()


def _tok(tmp_path):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    return KrishnaTokenizer.train([" ".join(rnd.choices(WORDS, k=10)) for _ in range(300)], 500,
                                  tmp_path / "tok.json", min_frequency=1)


def _data(tmp_path, n=40):
    """Replies that DEPEND on the message: sad news -> sorry, good news -> congrats."""
    rnd = random.Random(1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = []
        for i in range(n):
            if i % 2:
                u, a = f"my {rnd.choice(['dog', 'cat'])} died", "I am so sorry for your loss."
            else:
                u, a = f"I won a new {rnd.choice(['job', 'exam'])}", "Congrats, that is great news!"
            recs.append({"task": "friendly", "messages": [{"role": "user", "content": "hello how are you"},
                                                          {"role": "assistant", "content": "I am good thanks"},
                                                          {"role": "user", "content": u},
                                                          {"role": "assistant", "content": a}]})
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return tmp_path / "data"


def _model(tok):
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=192, lstm_hidden=32, use_lstm_memory=False)
    torch.manual_seed(0)
    return FriendLM(cfg)


def test_false_negative_filter():
    assert K.is_false_negative("I'm sorry to hear that.", "i'm sorry to hear that.")
    assert K.is_false_negative("I am so sorry for your loss", "so sorry for your loss")
    assert not K.is_false_negative("Congrats, great news!", "I am so sorry for your loss.")


def test_candidates_put_true_reply_first_and_drop_overlaps():
    items = [{"reply": "I am so sorry for your loss.", "task": "friendly"},
             {"reply": "I am so sorry for your loss!", "task": "friendly"},      # duplicate -> false negative
             {"reply": "Congrats, that is great news!", "task": "friendly"},
             {"reply": "Paris is the capital.", "task": "information"}]
    c = K.candidates_for(items, 0, 3, random.Random(0))
    assert c[0] == items[0]["reply"]
    assert items[1]["reply"] not in c
    assert all(not K.is_false_negative(c[0], x) for x in c[1:])


def test_mask_covers_only_final_reply(tmp_path):
    tok = _tok(tmp_path)
    item = {"msgs": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello how are you"},
                     {"role": "user", "content": "my dog died"}], "task": "friendly", "ctx": None}
    ids, mask = K.encode_candidate(tok, item, "sorry for your loss", 180)
    last_a = max(i for i, t in enumerate(ids) if t == tok.special["<ASSISTANT>"])
    assert sum(mask) > 0 and all(m == 0 for m in mask[:last_a + 1])
    assert tok.decode([t for t, m in zip(ids, mask) if m]).strip().startswith("sorry")


def test_batch_loss_reaches_backbone(tmp_path):
    tok = _tok(tmp_path)
    m = _model(tok)
    items = K.load_pairs("train", ("friendly",), limit=6, data_dir=_data(tmp_path))
    loss, st = K.ccrl_batch_loss(m, tok, items, k=3, seq=180, tau=0.1, lam=1.0, device="cpu",
                                 rng=random.Random(0))
    assert loss is not None and torch.isfinite(loss) and st["groups"] >= 2
    loss.backward()
    g = m.backbone.blocks[0].attn.wq.weight.grad
    assert g is not None and g.abs().sum() > 0          # contrastive gradient reaches the shared Transformer


def test_train_gate_never_touches_init_and_reports(tmp_path):
    tok = _tok(tmp_path)
    data = _data(tmp_path)
    m = _model(tok)
    init = tmp_path / "sft" / "best.pt"
    m.save(init)
    before = init.read_bytes()
    res = K.train_ccrl(init, tok, "cpu", tmp_path / "ccrl", steps=6, batch=4, k=2, seq=180, lr=3e-3,
                       eval_every=3, eval_n=8, data_dir=data, tasks=("friendly",), log=lambda *a: None)
    assert init.read_bytes() == before                                   # never overwrites the SFT checkpoint
    assert (tmp_path / "ccrl" / "ccrl_report.json").exists()
    assert {"rank1", "ctx_gain", "generic_beats_true", "lm_loss_true_reply"} <= set(res["before"])
    assert res["accepted"] == (tmp_path / "ccrl" / "best.pt").exists()


def test_cli_commands_registered():
    from typer.testing import CliRunner
    from krishna.cli import app
    r = CliRunner()
    assert r.invoke(app, ["train", "contrastive-response", "--help"]).exit_code == 0
    assert r.invoke(app, ["evaluate", "context-sensitivity", "--help"]).exit_code == 0
