"""KCIN ccrl_rl package: typed CCRL negatives, margin loss, context ablation, PMI reranking, RL (REINFORCE / GRPO /
PPO-clip, KL, reward normalisation, hacking monitor). Tiny CPU models only."""
import json
import random

import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import rl as RL
from krishna.model.friendlm import FriendLM
from krishna.training import ccrl as K

WORDS = ("hello how are you sad happy exam dog cat job new died lost won great sorry loss congrats the answer is "
         "1 2 3 4 5 6 7 8 9 0 yes no compute solve reverse string").split()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    import krishna.tracking as tr
    from krishna.tokenizer.bpe import KrishnaTokenizer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(WORDS, k=10)) for _ in range(300)], 500, tmp_path / "t.json",
                                 min_frequency=1)
    rnd = random.Random(1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = []
        for i in range(40):
            if i % 2:
                u, a = f"my {rnd.choice(['dog', 'cat'])} died", "I am so sorry for your loss."
            else:
                u, a = f"I won a new {rnd.choice(['job', 'exam'])}", "Congrats, that is great news!"
            recs.append({"task": "friendly", "messages": [{"role": "user", "content": "hello how are you"},
                                                          {"role": "assistant", "content": "I am good thanks"},
                                                          {"role": "user", "content": u},
                                                          {"role": "assistant", "content": a}]})
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    torch.manual_seed(0)
    m = FriendLM(ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                             max_seq_len=256, use_lstm_memory=False))
    ck = tmp_path / "ck" / "tiny_sft" / "best.pt"
    m.save(ck)
    return tok, m, ck, tmp_path / "data"


def _items():
    hi = [{"role": "user", "content": "hello how are you"}, {"role": "assistant", "content": "I am good thanks"}]
    return [
        {"msgs": hi + [{"role": "user", "content": "my dog died"}], "reply": "I am so sorry about your dog.",
         "task": "friendly"},
        {"msgs": hi + [{"role": "user", "content": "I won a new job"}], "reply": "Congrats, that is great news!",
         "task": "friendly"},
        {"msgs": hi + [{"role": "user", "content": "my cat died yesterday"}], "reply": "That is sad, poor cat.",
         "task": "friendly"},
        {"msgs": [{"role": "user", "content": "capital of france"}], "reply": "Paris is the capital of France.",
         "task": "information"},
    ]


# ---------------------------------------------------------------- CCRL negatives / losses
def test_reply_valence_lexicon():
    assert K.reply_valence("I am so sorry for your loss.") == -1
    assert K.reply_valence("Congrats, that is great news!") == 1
    assert K.reply_valence("Paris is the capital.") == 0
    assert K.reply_valence("That is not good.") == -1                  # negator flips


@pytest.mark.parametrize("kind", ["context_swap", "emotion_contradict", "entity_sub", "related_wrong", "multi_turn",
                                  "generic"])
def test_each_negative_type(kind):
    items = _items()
    c, t = K.build_negatives(items, 0, 1, random.Random(0), {kind: 1.0}, with_types=True)
    assert c[0] == items[0]["reply"] and len(c) == 2 and t[1] == kind, (c, t)
    neg = c[1]
    assert neg.strip().lower() != c[0].strip().lower()
    if kind == "emotion_contradict":
        assert K.reply_valence(neg) == -K.reply_valence(c[0]) == 1
    if kind == "entity_sub":
        assert "dog" not in neg.lower() and neg.startswith("I am so sorry about your ")
        assert len(neg.split()) == len(c[0].split())                   # one grounded word swapped
    if kind == "multi_turn":
        assert neg == "I am good thanks"                               # reply to an EARLIER turn
    if kind in ("context_swap", "related_wrong", "generic", "emotion_contradict", "multi_turn"):
        assert not K.is_false_negative(c[0], neg)


def test_negative_mix_fallback_and_validation():
    items = _items()
    # info item has neutral valence and no earlier turns: types fall back but still produce k distinct negatives
    c, t = K.build_negatives(items, 3, 3, random.Random(0), {"emotion_contradict": 1, "multi_turn": 1},
                             with_types=True)
    assert len(c) == 4 and len(set(x.lower() for x in c)) == 4
    with pytest.raises(ValueError):
        K.build_negatives(items, 0, 2, random.Random(0), {"bogus": 1.0})


def test_contrastive_loss_variants():
    good = torch.tensor([2.0, -1.0, -1.5])
    bad = torch.tensor([-1.0, 2.0, 1.5])
    for loss in ("infonce", "margin", "both"):
        assert float(K.contrastive_loss(good, 0.1, loss)) < float(K.contrastive_loss(bad, 0.1, loss))
    assert float(K.contrastive_loss(good, 0.1, "margin", margin=0.2)) == 0.0
    both = K.contrastive_loss(bad, 0.1, "both")
    assert torch.isclose(both, K.contrastive_loss(bad, 0.1, "infonce") + K.contrastive_loss(bad, 0.1, "margin"))
    with pytest.raises(ValueError):
        K.contrastive_loss(good, 0.1, "hinge")


@pytest.mark.parametrize("loss", ["margin", "both"])
def test_typed_batch_loss_reaches_backbone(env, loss):
    tok, m, _, data = env
    items = K.load_pairs("train", ("friendly",), limit=6, data_dir=data)
    tot, st = K.ccrl_batch_loss(m, tok, items, k=3, seq=200, tau=0.1, lam=1.0, device="cpu", rng=random.Random(0),
                                mix=K.DEFAULT_NEG_MIX, loss=loss)
    assert tot is not None and torch.isfinite(tot) and st["groups"] >= 2
    tot.backward()
    g = m.backbone.blocks[0].attn.wq.weight.grad
    assert g is not None and g.abs().sum() > 0


def test_context_ablation_metrics(env):
    tok, m, _, data = env
    r = K.evaluate_context_sensitivity(m, tok, "cpu", n=6, k=3, seq=200, tasks=("friendly",), data_dir=data)
    assert r["n"] > 0
    for key in ("ctx_gain", "ctx_gain_swapped", "ctx_gain_removed", "ctx_gain_shuffled"):
        assert isinstance(r[key], float)
    assert r["ctx_gain"] == r["ctx_gain_swapped"]
    it = {"msgs": [{"role": "user", "content": "a b c d e f"}], "task": "friendly", "ctx": "doc"}
    assert K.removed_context(it)["ctx"] is None and K.removed_context(it)["msgs"][0]["content"] == ""
    sh = K.shuffled_context(it, random.Random(0))["msgs"][0]["content"]
    assert sorted(sh.split()) == sorted("a b c d e f".split())


def test_rerank_and_generate_contextual(env):
    tok, m, _, _ = env
    msgs = [{"role": "user", "content": "my dog died"}]
    cands = ["I am so sorry for your loss.", "Congrats, that is great news!", "I'm not sure what you mean.",
             "I am so sorry for your loss."]
    r0 = K.rerank_replies(m, tok, msgs, cands, lam=0.0, seq=200)
    r1 = K.rerank_replies(m, tok, msgs, cands, lam=1.0, seq=200)
    assert len(r0) == 3 and {"reply", "score", "cond", "uncond"} <= set(r0[0])      # duplicates removed
    assert [x["score"] for x in r0] == sorted((x["score"] for x in r0), reverse=True)
    assert all(abs(x["score"] - x["cond"]) < 1e-6 for x in r0)
    assert all(abs(x["score"] - (x["cond"] - x["uncond"])) < 1e-5 for x in r1)
    from krishna.inference.generate import GenConfig
    out = K.generate_contextual(m, tok, msgs, n=3, gen=GenConfig(max_new_tokens=4, temperature=1.0), seq=200)
    assert len(out["samples"]) == 3 and isinstance(out["reply"], str)


def test_train_contrastive_gate(env):
    from krishna.kcin.contrastive import evaluate_contrastive, parse_mix, train_contrastive
    tok, _, ck, data = env
    assert parse_mix("context_swap=0.5,entity_sub=0.5") == {"context_swap": 0.5, "entity_sub": 0.5}
    assert parse_mix("none") is None and parse_mix("default") == K.DEFAULT_NEG_MIX
    before = ck.read_bytes()
    res = train_contrastive("tiny", steps=4, neg_mix="default", loss="both", batch=4, k=3, seq=200, lr=3e-3,
                            eval_every=2, eval_n=6, ckpt_dir=ck.parent.parent, tok=tok, device="cpu",
                            data_dir=data, tasks=("friendly",), log=lambda *a: None)
    assert ck.read_bytes() == before
    out = ck.parent.parent / "tiny_kcin_ccrl"
    assert (out / "ccrl_report.json").exists() and res["accepted"] == (out / "best.pt").exists()
    assert "ctx_gain_removed" in res["before"]
    ev = evaluate_contrastive("tiny", checkpoint=ck, n=4, k=4, seq=200, tok=tok, device="cpu", data_dir=data,
                              tasks=("friendly",), log=lambda *a: None)
    neg = ev["tiny_sft"]["negatives"]
    assert neg["n"] > 0 and {"rank1_plain", "rank1_pmi", "true_beats"} <= set(neg)


# ---------------------------------------------------------------- RL
def test_advantages_grpo_reinforce_and_running_norm():
    R = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    A = RL.compute_advantages(R, RL.RLConfig(algo="grpo"), RL.RLState()).view(2, 4)
    assert torch.allclose(A[0].mean(), torch.tensor(0.0), atol=1e-6) and A[0, 0] > 0 > A[0, 1]
    assert torch.allclose(A[1], torch.zeros(4))                       # no signal from a uniform group
    st = RL.RLState()
    cfg = RL.RLConfig(algo="reinforce", reward_norm="none", baseline_momentum=0.5)
    A1 = RL.compute_advantages(torch.tensor([[1.0, 0.0]]), cfg, st)
    assert torch.allclose(A1, torch.tensor([0.5, -0.5])) and st.baseline == 0.5
    A2 = RL.compute_advantages(torch.tensor([[1.0, 1.0]]), cfg, st)
    assert torch.allclose(A2, torch.tensor([0.5, 0.5])) and st.baseline == 0.75   # EMA baseline lags
    rs = RL.RunningStats()
    rs.update([0.0, 1.0, 0.0, 1.0])
    assert abs(rs.mean - 0.5) < 1e-9 and abs(rs.std - 0.5) < 1e-9
    with pytest.raises(ValueError):
        RL.RLConfig(algo="a2c")


def test_ppo_clip_and_kl_estimator():
    cfg = RL.RLConfig(algo="ppo", clip_eps=0.2)
    m = torch.ones(1, 3)
    old = torch.zeros(1, 3)
    A = torch.tensor([1.0])
    big = torch.full((1, 3), 1.0, requires_grad=True)                 # ratio e^1 > 1.2 -> clipped, no gradient
    RL.policy_loss(big, old, m, A, cfg).backward()
    assert big.grad.abs().sum() == 0
    small = torch.full((1, 3), 0.05, requires_grad=True)              # inside the trust region -> gradient
    RL.policy_loss(small, old, m, A, cfg).backward()
    assert small.grad.abs().sum() > 0
    lp = torch.log(torch.tensor([[0.5, 0.2, 0.9]]))
    assert float(RL.kl_k3(lp, lp, m)) == 0.0
    assert float(RL.kl_k3(lp, lp - 0.3, m)) > 0


def _len_verifier(task, text):
    return len(text) / 50.0, {"format": True}


@pytest.mark.parametrize("algo", ["grpo", "ppo", "reinforce"])
def test_rl_step_updates_backbone_and_computes_kl(env, monkeypatch, algo):
    import copy
    from krishna.training import selfplay as SP
    tok, m, _, _ = env
    monkeypatch.setattr(SP, "verify", _len_verifier)                 # graded reward -> non-zero advantages
    ref = copy.deepcopy(m).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    w0 = m.backbone.blocks[0].attn.wq.weight.detach().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    cfg = RL.RLConfig(algo=algo, group=3, prompts_per_step=2, max_new_tokens=8, seq=200, temperature=1.0)
    st = RL.RLState()
    tasks = SP.task_batch(2, 1, ["arithmetic"], seed=0)
    h1 = RL.rl_step(m, ref, opt, tok, tasks, cfg, st, "cpu", step=0)
    assert h1["adv_abs"] > 0 and h1["grad_norm"] > 0
    assert not torch.equal(w0, m.backbone.blocks[0].attn.wq.weight)  # the shared Transformer moved
    h2 = RL.rl_step(m, ref, opt, tok, tasks, cfg, st, "cpu", step=1)
    assert h2["kl"] > 0 and torch.isfinite(torch.tensor(h2["kl"]))   # policy has drifted from the frozen ref
    for k in ("reward", "entropy", "len", "unique_frac", "trunc_frac", "format_rate", "clip_frac",
              "reward_running_mean"):
        assert k in h2


def test_reward_hacking_monitor():
    mon = RL.RewardHackingMonitor()
    for i in range(10):
        mon.update({"reward": i / 10, "len": 20 - 1.9 * i, "lens": [20 - 1.9 * i] * 4, "unique_frac": 1.0,
                    "trunc_frac": 0.0, "entropy": 3.0})
    sig = mon.signals(acc_before=0.5, acc_after=0.3)
    assert "response length collapsed" in sig
    assert "training reward rose while held-out verified accuracy fell" in sig
    assert any("distribution shifted" in s for s in sig)
    ok = RL.RewardHackingMonitor()
    for i in range(10):
        ok.update({"reward": 0.5, "len": 10, "lens": [9, 10, 11], "unique_frac": 0.9, "trunc_frac": 0.0,
                   "entropy": 3.0})
    assert ok.signals(0.5, 0.5) == []


def test_train_kcin_rl_gate_and_eval(env):
    tok, _, ck, data = env
    before = ck.read_bytes()
    res = RL.train_kcin_rl("tiny", steps=2, algo="ppo", group=2, prompts_per_step=2, max_new_tokens=6, seq=200,
                           domains=["string_reverse"], eval_n=2, max_regress=10.0, ckpt_dir=ck.parent.parent, tok=tok,
                           device="cpu", data_dir=data, log=lambda *a: None)
    assert ck.read_bytes() == before                                  # init never overwritten
    out = ck.parent.parent / "tiny_kcin_rl"
    assert (out / "kcin_rl_report.json").exists()
    assert res["status"] in ("accepted", "rejected")
    assert (out / ("best.pt" if res["status"] == "accepted" else "rejected.pt")).exists()
    assert {"accuracy", "format_rate", "per_domain"} <= set(res["heldout_after"])
    assert {"kl", "entropy", "reward"} <= set(res["last"])
    ev = RL.evaluate_kcin_rl("tiny", n=2, domains=["arithmetic"], max_new_tokens=4, ckpt_dir=ck.parent.parent,
                             tok=tok, device="cpu", log=lambda *a: None)
    assert "tiny_sft" in ev and 0.0 <= ev["tiny_sft"]["accuracy"] <= 1.0
