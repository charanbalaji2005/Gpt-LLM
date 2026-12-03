"""KCIN neural math: exact labels, digit spacing, held-out split, gradient flow into the backbone, place-value
hook identity, NAC extrapolation, curriculum training gate (tiny CPU models only)."""
import json
import random
from fractions import Fraction

import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import neural_math as N
from krishna.model.friendlm import FriendLM

WORDS = "hello how are you sad happy exam dog cat job new died lost won great sorry loss congrats".split()


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    texts = [" ".join(rnd.choices(WORDS, k=10)) for _ in range(200)]
    r = random.Random(1)
    for _ in range(200):
        p = N.make_problem(r.choice(N.OPS), r.randint(1, 3), r)
        texts.append(p.user_text() + " " + p.reply_text(True))
    return KrishnaTokenizer.train(texts, 600, tmp_path_factory.mktemp("tok") / "tok.json", min_frequency=1)


def _model(tok, seq=256):
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=seq, lstm_hidden=32, use_lstm_memory=False)
    torch.manual_seed(0)
    return FriendLM(cfg)


def test_digit_space_roundtrip():
    s = "Q: 27 + 305 = A: 332 and 3/4"
    sp = N.digit_space(s)
    assert sp == "Q: 2 7 + 3 0 5 = A: 3 3 2 and 3/4"
    assert N.undigit_space(sp) == s
    assert N.extract_answer("Work: 7 + 5 = 1 2 carry 1 . A: 6 2.") == "62"


def test_labels_are_exact():
    r = random.Random(3)
    for _ in range(300):
        op, d = r.choice(N.OPS), r.randint(1, 4)
        p = N.make_problem(op, d, r)
        q = p.question
        if op in ("add", "sub", "mul", "multi"):
            nums = [int(x) for x in q.rstrip(" =").split()[::2]]
            ops = q.rstrip(" =").split()[1::2]
            want = nums[0]
            # independent check: Python's own precedence on a whitelisted expression
            want = eval(q.rstrip(" ="), {"__builtins__": {}})  # noqa: S307 - generated digits/operators only
            assert int(p.answer) == want
        elif op == "div":
            a, b = [int(x) for x in q.split(" = ")[0].split(" ÷ ")]
            assert p.answer == f"{a // b} R {a % b}"
        elif op == "frac":
            x, sym, y = q.rstrip(" =").split()
            v = Fraction(x) + Fraction(y) if sym == "+" else Fraction(x) - Fraction(y)
            assert Fraction(p.answer) == v
        elif op == "pct":
            pc, base = q.split("% of ")
            assert Fraction(int(pc) * int(base.rstrip(" =")), 100) == int(p.answer)
        elif op == "cmp":
            a, sym, b = p.answer.split()
            assert sym == ("<" if int(a) < int(b) else ">" if int(a) > int(b) else "=")
    assert N.eval_expr([2, 3, 4], ["+", "*"]) == 14 and N.eval_expr([10, 3, 2], ["-", "-"]) == 5


def test_scratchpad_carries_are_correct():
    assert N.add_scratch(27, 35) == "7 + 5 = 12 carry 1 ; 2 + 3 + 1 = 6 carry 0 ."
    assert "borrow" in N.sub_scratch(43, 15) and N.sub_scratch(43, 15).startswith("3 - 5 = 8 borrow 1")


def test_heldout_split_disjoint_and_ood_combos_never_trained():
    r = random.Random(0)
    train = [N.sample_problem(N.OPS[i % len(N.OPS)], 2, r, "train") for i in range(400)]
    assert not any(N.is_heldout(p) for p in train)
    assert not any(p.meta.get("combo") in N.HELDOUT_COMBOS for p in train)
    suite = N.heldout_suite(2, 1, 3)
    train_q = {p.question for p in train}
    assert not any(p.question in train_q for p in suite["in_dist"] if N.is_heldout(p))
    assert all(p.digits == 3 for p in suite["ood_len"])
    assert {p.meta["combo"] for p in suite["ood_combo"]} == N.HELDOUT_COMBOS


def test_digit_index_place_values(tok):
    d = N.DigitIndex(tok)
    p = N.make_problem("add", 3, random.Random(5))
    ids = N.prompt_ids(tok, p)
    a, b = d.operand_positions(ids)
    assert len(a) == len(str(p.operands[0])) and len(b) == len(str(p.operands[1]))
    pv = d.place_ids(ids, 24)
    assert [pv[i] for i in a] == list(range(len(a), 0, -1))
    full, _ = N.encode_problem(tok, p, 200)
    pvf = d.place_ids(full, 24)
    assert all(v == 0 for v in pvf[d.prompt_end(full):])          # reply digits never get place values


def test_place_value_hook_identity_at_init_and_removed(tok):
    m = _model(tok)
    m.eval()
    nm = N.NeuralMath(64)
    x = torch.randint(0, tok.vocab_size, (2, 12))
    base = m(x)["logits"]
    pv = torch.randint(0, 5, (2, 12))
    with nm.attached(m, pv):
        same = m(x)["logits"]
        nn_ = torch.nn
        nn_.init.normal_(nm.pv_emb.weight, 0, 1.0)
        diff = m(x)["logits"]
    assert torch.allclose(base, same)                              # zero-init -> exact identity
    assert not torch.allclose(base, diff)
    assert torch.allclose(m(x)["logits"], base)                    # hook removed on exit


def test_aux_and_lm_gradients_reach_backbone(tok):
    m = _model(tok)
    nm = N.NeuralMath(64)
    d = N.DigitIndex(tok)
    r = random.Random(2)
    probs = [N.make_problem(op, 2, r) for op in ("add", "sub", "mul", "add", "sub")]
    b = N.build_batch(tok, d, nm, probs, [], 200, "cpu", [True, False, False, True, False])
    assert b["head"] is not None and b["head"]["op"].tolist() == [0, 1, 2, 0, 1]
    # head loss ALONE must reach the first backbone block
    with nm.attached(m, b["PV"]):
        out = m(b["X"][:, :-1], return_hidden=True, task_ids=b["tids"])
    hl, st = nm.head.loss(nm.head(out["hidden"], b["head"]), b["head"])
    assert torch.isfinite(hl) and st["digit"] > 0 and st["probe"] > 0
    hl.backward()
    g = m.backbone.blocks[0].attn.wq.weight.grad
    assert g is not None and g.abs().sum() > 0
    m.zero_grad()
    nm.zero_grad()
    loss, st = N.batch_loss(m, nm, b, aux_weight=0.5)
    loss.backward()
    assert m.backbone.blocks[0].ffn.w1.weight.grad.abs().sum() > 0
    assert nm.pv_emb.weight.grad is not None and nm.pv_emb.weight.grad.abs().sum() > 0
    assert nm.head.nac[0].W_hat.grad is not None and nm.head.nalu.G.grad is not None


def test_nac_learns_addition_and_extrapolates():
    res = N.run_nalu_experiment("add", "nac", in_dim=4, steps=1200, seed=0, baseline=False)
    w = res["learned_W"]
    assert abs(w[0] - 1) < 0.1 and abs(w[1] - 1) < 0.1 and abs(w[2]) < 0.1 and abs(w[3]) < 0.1
    assert res["nac"]["rel_err_extrap"] < 0.05                     # trained on [0,10], tested on [10,100]


def test_head_predict_and_evaluate_report_structure(tok):
    m = _model(tok)
    nm = N.NeuralMath(64)
    suite = N.heldout_suite(1, 1, 1, ops=["add", "sub", "multi"])
    res = N.evaluate_problems(m, nm, tok, suite["in_dist"] + suite["ood_len"], "cpu")
    assert res["n"] == len(suite["in_dist"]) + len(suite["ood_len"])
    assert "add/1d" in res["per_cell"] and "add/2d" in res["per_cell"] and "head_acc_add_sub" in res
    assert 0.0 <= res["acc"] <= 1.0


def _data(tmp_path, n=24):
    rnd = random.Random(1)
    for split in ("train", "val"):
        dd = tmp_path / "data" / split
        dd.mkdir(parents=True)
        recs = []
        for i in range(n):
            u, a = (f"my {rnd.choice(['dog', 'cat'])} died", "I am so sorry for your loss.") if i % 2 else \
                   (f"I won a new {rnd.choice(['job', 'exam'])}", "Congrats, that is great news!")
            recs.append({"task": "friendly", "messages": [{"role": "user", "content": u},
                                                          {"role": "assistant", "content": a}]})
        (dd / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return tmp_path / "data"


def test_train_gate_never_touches_init(tok, tmp_path):
    m = _model(tok)
    init = tmp_path / "sft" / "best.pt"
    m.save(init)
    before = init.read_bytes()
    out = tmp_path / "nm"
    res = N.train_neural_math("t", steps=4, batch=6, lr=3e-3, seq=200, max_train_digits=1, eval_every=2,
                              eval_n_per_cell=1, lm_eval_n=6, ops=("add", "sub"), init=init, out_dir=out,
                              device="cpu", tok=tok, data_dir=_data(tmp_path), log=lambda *a: None)
    assert init.read_bytes() == before
    assert (out / "neural_math_report.json").exists()
    assert res["before"]["lm_loss"] is not None and "add" in res["before"]["per_op"]
    assert res["accepted"] == (out / "best.pt").exists() == (out / "neural_math.pt").exists()
    with pytest.raises(ValueError):
        N.train_neural_math("t", steps=1, init=init, out_dir=init.parent, device="cpu", tok=tok)
    if res["accepted"]:
        model, nm, _ = N.load_with_neural_math(out / "best.pt")
        assert nm is not None
