"""HCCE extensions: PersonaChat negatives, memory labels, hard-negative losses, candidate scoring, cognitive
state, neural memory selection, end-to-end training mechanics and backward-compatible loading."""
import json
import random

import pytest
import torch

from krishna.brain import hcce as H
from krishna.brain import labels as L
from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM

WORDS = ("hello how are you i like hunting dogs cats paris music guitar play love my favorite food pizza "
         "work teacher school yes no why really great sad happy").split()


def _cfg(vocab, **kw):
    base = dict(vocab_size=vocab, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=192, lstm_hidden=32,
                brain=True)
    base.update(kw)
    return ModelConfig("t", **base)


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    return KrishnaTokenizer.train([" ".join(rnd.choices(WORDS, k=10)) for _ in range(300)], 500,
                                  tmp_path_factory.mktemp("tok") / "tok.json", min_frequency=1)


def _personachat(path, n_dialogs=12, seed=0):
    rnd = random.Random(seed)
    facts_pool = ["i like hunting .", "i play the guitar .", "my favorite food is pizza .", "i love cats .",
                  "i work as a teacher .", "i live in paris .", "i love music .", "i have two dogs ."]
    data = {}
    for split in ("train", "valid"):
        dl = []
        for _ in range(n_dialogs):
            persona = rnd.sample(facts_pool, 4)
            golds = [f"yes , {persona[k % 4].replace(' .', '')} !" for k in range(4)]
            utts, hist = [], []
            for k in range(4):
                hist = hist + [" ".join(rnd.choices(WORDS, k=5)) + " ?"]
                distr = [" ".join(rnd.choices(WORDS, k=6)) for _ in range(19)]
                utts.append({"history": list(hist), "candidates": distr + [golds[k]]})
                hist = hist + [golds[k]]
            dl.append({"personality": persona, "utterances": utts})
        data[split] = dl
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------- data
def test_detok_and_content_words():
    assert H.detok("i am fine , thanks . i do n't know") == "I am fine, thanks. i don't know"
    assert H.content_words("I like to go hunting with my dogs") == {"hunting", "dogs"}


def test_memory_label_unique_max_only():
    facts = ["i like hunting with dogs .", "i play the guitar .", "my favorite food is pizza ."]
    assert H.memory_label(facts, "do you like dogs ? i go hunting a lot") == 0
    assert H.memory_label(facts, "the weather is nice today") is None               # no overlap
    assert H.memory_label(facts, "i love guitar") is None                            # overlap 1 < 2
    tie = ["guitar music .", "guitar music band ."]
    assert H.memory_label(tie, "guitar music") is None                               # tie -> no label


def test_history_roles_end_with_user():
    msgs = H.history_messages(["a", "b", "c"])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [m["role"] for m in H.history_messages(["a", "b"])] == ["assistant", "user"]


def test_load_personachat_negatives(tmp_path):
    p = _personachat(tmp_path / "pc.json", n_dialogs=2)
    ex = H.load_personachat("train", p)
    assert len(ex) == 8
    e = ex[1]
    assert len(e["distractors"]) == 19 and e["reply"] not in e["wrong_turn"]
    assert len(e["wrong_turn"]) == 3 and all(w in [x["reply"] for x in ex[:4]] for w in e["wrong_turn"])
    assert e["history"][-1]["role"] == "user"
    assert e["memory"] is None or e["memory"] < len(e["persona"])
    assert H.load_personachat("valid", tmp_path / "missing.json") == []


def test_build_batch_shapes():
    ex = [{"reply": "r", "wrong_turn": ["w1", "w2", "w3"], "distractors": [f"d{i}" for i in range(19)],
           "persona": ["f1", "f2", "f3"], "memory": 1}]
    pos, negs, facts, labels = H.build_batch(ex, random.Random(0), n_neg=5, n_wrong=2, n_facts=5,
                                             fact_pool=["x1", "x2", "x3"])
    assert pos == ["r"] and len(negs[0]) == 5 and sum(n.startswith("w") for n in negs[0]) == 2
    assert facts[0][:3] == ["f1", "f2", "f3"] and len(facts[0]) == 5 and labels == [1]


# ---------------------------------------------------------------- losses
def test_masked_negatives_do_not_change_loss():
    from krishna.brain.modules import RelevanceVerifier
    torch.manual_seed(0)
    v = RelevanceVerifier(32, 16)
    h, rp = torch.randn(4, 32), torch.randn(4, 32)
    rn1, rn2 = torch.randn(4, 3, 32), torch.randn(4, 3, 32)
    mask = torch.tensor([[True, False, False]] * 4)
    rn2[:, 0] = rn1[:, 0]
    a, _ = H.contrastive_with_negatives(v, h, rp, rn1, mask)
    b, _ = H.contrastive_with_negatives(v, h, rp, rn2, mask)
    assert torch.allclose(a, b)
    none, _ = H.contrastive_with_negatives(v, h, rp, rn1, torch.zeros(4, 3, dtype=torch.bool))
    c, e = v.embed(h, rp)
    ref = torch.nn.functional.cross_entropy(v.log_scale.exp() * c @ e.T, torch.arange(4))
    assert torch.allclose(none, ref, atol=1e-6)                     # no negatives = in-batch InfoNCE


def test_hard_negative_training_learns():
    from krishna.brain.modules import RelevanceVerifier
    torch.manual_seed(0)
    v = RelevanceVerifier(32, 16)
    W = torch.randn(32, 32)
    h = torch.randn(64, 32)
    rp, rn = h @ W, torch.randn(64, 4, 32)
    opt = torch.optim.Adam(v.parameters(), 1e-2)
    first = None
    for _ in range(60):
        loss, acc = H.contrastive_with_negatives(v, h, rp, rn)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.5 * first and float(acc) > 0.9


def test_memory_loss_ignores_unlabelled_and_masked():
    from krishna.brain.modules import RelevanceVerifier
    torch.manual_seed(0)
    v = RelevanceVerifier(32, 16)
    h, rf = torch.randn(3, 32), torch.randn(3, 4, 32)
    fm = torch.ones(3, 4, dtype=torch.bool)
    loss, acc, n = H.memory_loss(v, h, rf, torch.tensor([-100, -100, -100]), fm)
    assert loss is None and n == 0
    loss, acc, n = H.memory_loss(v, h, rf, torch.tensor([1, -100, 2]), fm)
    assert n == 2 and torch.isfinite(loss)
    fm[0, 3] = False
    rf2 = rf.clone()
    rf2[0, 3] = 100.0
    l1, _, _ = H.memory_loss(v, h, rf, torch.tensor([1, -100, 2]), fm)
    l2, _, _ = H.memory_loss(v, h, rf2, torch.tensor([1, -100, 2]), fm)
    assert torch.allclose(l1, l2)


# ---------------------------------------------------------------- candidate scoring
def _probs(act="question", length="short", emotion="neutral"):
    def one(names, k):
        v = torch.full((len(names),), 0.0)
        v[names.index(k)] = 1.0
        return v
    return {"act": one(L.ACTS, act), "length": one(L.LENGTHS, length), "emotion": one(L.EMOTIONS, emotion)}


def test_score_penalties():
    P = _probs()
    base = H.score_candidate("What subject are you studying?", 0.6, P)
    assert base["terms"]["plan_act"] > 0 and base["terms"]["plan_length"] > 0
    assert "artifact" in H.score_candidate("Yes_comma_ that is great", 0.6, P)["terms"]
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "What subject are you studying?"}]
    assert "history_repeat" in H.score_candidate("What subject are you studying?", 0.6, P, hist)["terms"]
    hist2 = [{"role": "user", "content": "i am tired of studying today"}]
    assert "echo" in H.score_candidate("I am tired of studying today", 0.6, P, hist2)["terms"]
    assert H.score_candidate("", 0.6, P)["score"] < 0
    mem = ["my name is Ravi"]
    assert "memory_conflict" in H.score_candidate("Your name is Arjun.", 0.6, P, memory_texts=mem)["terms"]
    assert "memory_conflict" not in H.score_candidate("Your name is Ravi.", 0.6, P, memory_texts=mem)["terms"]


def test_emotional_fit_prefers_support_when_user_is_sad():
    P = _probs(act="empathy", emotion="sadness")
    support = H.score_candidate("That sounds hard. Maybe take a short break?", 0.5, P)
    cheer = H.score_candidate("Hello there!", 0.5, P)
    assert support["terms"]["emotion"] > 0 > cheer["terms"]["emotion"]
    neutral = H.score_candidate("Hello there!", 0.5, _probs(emotion="neutral"))
    assert neutral["terms"]["emotion"] == 0


# ---------------------------------------------------------------- cognitive state
def test_depends_on_context():
    assert not H.depends_on_context("yes", has_history=False)
    for m in ("yes", "why?", "okay", "who is he", "that one please", "Data structures."):
        assert H.depends_on_context(m, True), m
    assert not H.depends_on_context("Can you explain how binary search trees are balanced?", True)


def test_cognitive_state_topic_emotion_intent():
    s = H.CognitiveState()
    e1 = {"intent": [("friendly", 0.9)], "emotion_probs": {"neutral": 1.0, "sadness": 0.0},
          "planned_act": "greeting", "verifier_prob": 0.8}
    v = torch.zeros(8); v[0] = 1.0
    s.observe_message("hi", False)
    s.update(v, e1)
    assert s.turn == 1 and not s.topic_shift and s.goal == "greeting" and s.uncertainty == pytest.approx(0.2)
    w = torch.zeros(8); w[1] = 1.0                                   # orthogonal: new topic
    s.observe_message("Tell me about the history of the Roman empire", True)
    s.update(w, {**e1, "emotion_probs": {"neutral": 0.0, "sadness": 1.0}})
    assert s.topic_shift and s.topic_turns == 1 and s.emotion["sadness"] == pytest.approx(0.5)
    s.observe_message("why?", True)                                  # context-dependent: never a topic shift
    s.update(-w, e1)
    assert s.context_dependent and not s.topic_shift
    for _ in range(6):
        s.update(w, e1)
    assert len(s.intent_trace) == 5
    snap = s.snapshot()
    assert set(snap) >= {"turn", "topic_shift", "emotion_estimate", "goal", "uncertainty", "context_dependent"}


# ---------------------------------------------------------------- model integration
def test_old_brain_checkpoint_without_mem_scorer_loads(tmp_path, tok):
    torch.manual_seed(0)
    m = FriendLM(_cfg(tok.vocab_size))
    p = tmp_path / "old.pt"
    m.save(p)
    ck = torch.load(p, weights_only=False)
    ck["model"] = {k: v for k, v in ck["model"].items()
                   if not k.startswith("brain.mem_scorer.") and k != "brain.verifier.trained"}
    torch.save(ck, p)
    m2, _ = FriendLM.load(p)
    assert float(m2.brain.mem_scorer.trained) == 0.0 and float(m2.brain.verifier.trained) == 0.0


def test_select_memories_needs_trained_scorer(tok):
    torch.manual_seed(0)
    m = FriendLM(_cfg(tok.vocab_size)).eval()
    ids, _ = tok.encode_chat([{"role": "user", "content": "do you like music"}], task="friendly",
                             add_generation_prompt=True)
    texts = ["i play the guitar", "i like pizza", "i have two dogs"]
    assert H.select_memories(m, tok, ids, texts) is None             # untrained -> caller keeps lexical
    m.brain.mem_scorer.trained.fill_(1)
    m.brain.mem_scorer.calib.data = torch.tensor([0.0, 5.0])         # every fact p ~ 0.99
    sel = H.select_memories(m, tok, ids, texts, k=2)
    assert len(sel) == 2 and all(p > 0.9 for _, p in sel)
    m.brain.mem_scorer.calib.data = torch.tensor([0.0, -5.0])        # every fact irrelevant -> dropped
    assert H.select_memories(m, tok, ids, texts) == []


def test_runtime_scorer_state_and_history(tok):
    from krishna.brain.runtime import BrainRuntime, MetaPolicy
    from krishna.inference.generate import GenConfig
    torch.manual_seed(0)
    m = FriendLM(_cfg(tok.vocab_size, max_seq_len=256)).eval()
    hist = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi how are you"}]
    ids, _ = tok.encode_chat(hist + [{"role": "user", "content": "yes"}], task="friendly",
                             add_generation_prompt=True)
    st = H.CognitiveState()
    st.observe_message("yes", True)
    rt = BrainRuntime(m, tok, MetaPolicy(candidates=(1, 1, 2)))
    turn = rt.respond(ids, "friendly", GenConfig(max_new_tokens=6, temperature=0.0), 0, history=hist, state=st,
                      memory_texts=["my name is Ravi"])
    assert turn.cognition["candidates"] == 2                        # context-dependent: +1, bounded by max
    assert all("terms" in c and "relevance" in c["terms"] for c in turn.candidates)
    assert turn.text == max(turn.candidates, key=lambda c: c["score"])["text"]
    assert abs(sum(turn.cognition["emotion_probs"].values()) - 1.0) < 1e-3
    assert turn.h_c is not None and turn.h_c.shape == (64,)
    st.update(turn.h_c, turn.cognition)
    assert st.turn == 1 and st.goal == turn.cognition["planned_act"]
    plain = rt.respond(ids, "friendly", GenConfig(max_new_tokens=4, temperature=0.0), 0)   # old call still works
    assert plain.text is not None


def test_train_and_evaluate_hcce_end_to_end(tmp_path, tok, monkeypatch):
    import krishna.tracking as tr
    from krishna.config import TrainConfig
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    p = _personachat(tmp_path / "pc.json", n_dialogs=10)
    train, val = H.load_personachat("train", p), H.load_personachat("valid", p)
    torch.manual_seed(0)
    m = FriendLM(_cfg(tok.vocab_size))
    frozen = {n: q.detach().clone() for n, q in m.named_parameters()
              if not n.startswith(("brain.verifier.", "brain.mem_scorer."))}
    tc = TrainConfig(batch_size=8, grad_accum=1, lr=3e-3, warmup_steps=2, max_steps=8, seq_len=128, eval_every=4)
    res = H.train_hcce(m, tok, tc, torch.device("cpu"), tmp_path / "ck", log=lambda *a: None, n_neg=4,
                       train_examples=train, val_examples=val, eval_n=12)
    assert res["steps"] == 8 and (tmp_path / "ck" / "best.pt").exists()
    assert all(torch.equal(q, frozen[n]) for n, q in m.named_parameters() if n in frozen)   # nothing else moved
    m2, extra = FriendLM.load(tmp_path / "ck" / "best.pt")
    assert float(m2.brain.mem_scorer.trained) == 1.0 and "calibration" in extra
    r = H.evaluate_hcce(m2, tok, torch.device("cpu"), val, n=12)
    for k in ("hits1", "mrr", "wrong_turn_acc", "mem_recall1", "mem_lexical1", "mem_chance"):
        assert k in r and 0.0 <= r[k] <= 1.0, k
