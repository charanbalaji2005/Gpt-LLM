"""Unified RL stack: curriculum, process supervision, gradient-conflict mitigation, multilingual alignment, RAG
confidence calibration, and an end-to-end tiny CPU run of train_kcin_rl with every option on."""
import json
import random

import pytest
import torch

from krishna.training import grad_conflict as GC
from krishna.training import process_reward as PR
from krishna.training.curriculum import CurriculumScheduler
from krishna.training.selfplay import make_task, verify


# ---------------------------------------------------------------- curriculum
def test_curriculum_promotes_demotes_and_roundtrips():
    c = CurriculumScheduler(["a", "b"], window=8, min_samples=8, seed=0)
    for _ in range(8):
        c.update("a", 1, 1.0)
    assert c.level["a"] == 2 and c.events[-1]["event"] == "promote"
    for _ in range(8):
        c.update("a", 1, 1.0)                     # stale level: ignored
    assert c.level["a"] == 2
    for _ in range(8):
        c.update("a", 2, 0.0)
    assert c.level["a"] == 1
    for _ in range(8):
        c.update("b", 1, 0.0)                     # already at level 1: no demotion below 1
    assert c.level["b"] == 1
    w = c.weights()
    assert abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) >= c.explore / 2 - 1e-9
    c2 = CurriculumScheduler(["a", "b"], seed=0)
    c2.load_state(json.loads(json.dumps(c.state())))
    assert c2.level == c.level and c2.step == c.step
    assert all(lv == c.level[d] for d, lv in c.sample(20))


def test_learning_progress_prefers_changing_domain():
    c = CurriculumScheduler(["flat", "moving"], window=16, min_samples=100, explore=0.0)
    for i in range(16):
        c.update("flat", 1, 0.5)
        c.update("moving", 1, 0.0 if i < 8 else 1.0)
    w = c.weights()
    assert w["moving"] > 0.9


# ---------------------------------------------------------------- process supervision
def test_process_reward_scores_grounded_steps():
    t = make_task("arithmetic", 2, random.Random(3))
    ref = PR.reference_steps(t)
    ps = PR.score(t, ref)
    assert verify(t, ref)[0] == 1.0 and ps.score == 1.0 and ps.first_error is None and ps.steps >= 1
    # padding with true-but-ungrounded equations earns nothing
    padded = "1 + 1 = 2\n2 + 2 = 4\n" + ref
    assert PR.score(t, padded).steps == ps.steps
    # a wrong grounded step is caught and caps a correct final answer
    lines = ref.splitlines()
    lhs, rhs = lines[0].split("=")
    bad = "\n".join([f"{lhs}= {int(rhs) + 1}"] + lines[1:])
    pb = PR.score(t, bad)
    assert pb.first_error == 1 and pb.score < 1
    assert PR.combine(1.0, pb, 0.3) < PR.combine(1.0, ps, 0.3)


def test_reference_steps_always_verify():
    rng = random.Random(0)
    for _ in range(200):
        t = make_task(rng.choice(PR.STEP_DOMAINS), rng.randint(1, 5), rng)
        ref = PR.reference_steps(t)
        assert ref and verify(t, ref)[0] == 1.0, (t.prompt, ref)
        assert PR.score(t, ref).score == 1.0, (t.prompt, ref)


def test_linear_equation_steps_checked_against_true_solution():
    t = make_task("linear_equation", 1, random.Random(5))
    ok = PR.reference_steps(t)
    first, rest = ok.split(chr(10), 1)
    lhs, rhs = first.rsplit("=", 1)
    wrong = f"{lhs}= {int(rhs) + 3}" + chr(10) + rest           # wrong value for a*x
    assert PR.score(t, ok).score == 1.0
    bad = PR.score(t, wrong)                        # '6x = c - (b) = WRONG': link 1 true, link 2 wrong
    assert bad.first_error == 2 and bad.score < 1.0
    assert PR.extract_steps("6x = 10 - 4 = 6")[1] == ("10 - 4", "6")           # chains: every '=' is checked
    assert PR.safe_eval("__import__('os')") is None and PR.safe_eval("2*(3+4)") == 14


def test_no_steps_falls_back_to_outcome():
    t = make_task("syllogism", 1, random.Random(0))
    ps = PR.score(t, "The answer is yes.")
    assert ps.score is None and PR.combine(1.0, ps) == 1.0


# ---------------------------------------------------------------- gradient conflict
def test_pcgrad_and_cagrad_resolve_conflicts():
    g = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([-1.0, 1.0])}
    p = GC.pcgrad(g, random.Random(0))
    assert float(p @ g["a"]) >= -1e-6 and float(p @ g["b"]) >= -1e-6     # no objective gets worse
    s = GC.combine(g, "sum")
    assert float(s @ g["a"]) == 0.0
    c = GC.cagrad(g)
    assert float(c @ g["a"]) > 0 and float(c @ g["b"]) > 0
    aligned = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([2.0, 0.0])}
    assert torch.allclose(GC.pcgrad(aligned), GC.combine(aligned, "sum"))  # no conflict -> unchanged
    m = GC.ConflictMonitor()
    m.record(g)
    assert m.summary()["a|b"]["conflict_rate"] == 1.0


# ---------------------------------------------------------------- multilingual
def test_romanize_devanagari():
    from krishna.training.multilingual import romanize
    assert romanize("कमल") == "kamal"
    assert romanize("नमस्ते") == "namaste"
    assert romanize("भारत 2024") == "bharat 2024"
    assert romanize("hello") == "hello"


# ---------------------------------------------------------------- RAG confidence
def test_rag_confidence_rejects_passing_mentions():
    from krishna.rag.index import Chunk, KnowledgeIndex, confidence
    filler = ["The 1998 season of the football league saw the club finish third after a long campaign "
              "in which the rag time band played at half time and the crowd cheered for the home side.",
              "Ragtime music became popular in the late nineteenth century in American cities and dance halls.",
              "The river flows through the valley and the town hosts a market every week for local farmers."]
    rag_def = ("RAG retrieval augmented generation is a technique where a language model retrieves passages "
               "and conditions its answer on them. RAG reduces hallucination.")
    idx = KnowledgeIndex([Chunk(i, d, "s", "t", 0) for i, d in enumerate(filler)])
    assert confidence(idx.search("What is RAG?", 3)) < 0.3           # was 0.70 before the fix
    idx2 = KnowledgeIndex([Chunk(i, d, "s", "t", 0) for i, d in enumerate(filler + [rag_def])])
    hits = idx2.search("What is RAG?", 3)
    assert "retrieval augmented" in hits[0].chunk.text and confidence(hits) >= 0.4
    idx3 = KnowledgeIndex([Chunk(i, d, "s", "t", 0) for i, d in enumerate(filler)])
    assert confidence(idx3.search("photosynthesis chlorophyll", 3)) == 0.0


# ---------------------------------------------------------------- end-to-end tiny run
WORDS = ("the answer is 1 2 3 4 5 6 7 8 9 0 x = + - * compute solve hello how are you good thanks yes no "
         "show each calculation as an equation on its own line").split()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    import krishna.tracking as tr
    import krishna.training.multilingual as ML
    from krishna.config import ModelConfig
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(WORDS, k=12)) for _ in range(300)] + ["नमस्ते भारत kamal"] * 20,
                                 600, tmp_path / "t.json", min_frequency=1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = [{"task": "friendly", "messages": [{"role": "user", "content": "hello how are you"},
                                                   {"role": "assistant", "content": "good thanks"}]}] * 30
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    pairs = tmp_path / "parallel.jsonl"
    pairs.write_text("".join(json.dumps({"src": f"नमस्ते {i}", "tgt": f"namaste {i}"}) + "\n" for i in range(40)),
                     encoding="utf-8")
    monkeypatch.setattr(ML, "PARALLEL", pairs)
    monkeypatch.setattr(ML.load_pairs, "__defaults__", (pairs, None))
    torch.manual_seed(0)
    m = FriendLM(ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                             max_seq_len=256, use_lstm_memory=False))
    ck = tmp_path / "ck" / "tiny_sft" / "best.pt"
    m.save(ck)
    return tok, ck, tmp_path


def test_alignment_loss_backprops(env):
    from krishna.model.friendlm import FriendLM
    from krishna.training import multilingual as ML
    tok, ck, _ = env
    m, _ = FriendLM.load(ck, torch.device("cpu"))
    pairs = ML.load_pairs()
    loss = ML.alignment_loss(m, tok, pairs[:8])
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in m.parameters())
    assert 0.0 <= ML.retrieval_acc(m, tok, pairs[:16], batch=8) <= 1.0


def test_unified_rl_end_to_end_tiny(env):
    from krishna.kcin.rl import train_kcin_rl
    tok, ck, tmp = env
    before = ck.read_bytes()
    res = train_kcin_rl(size="tiny", steps=2, group=2, prompts_per_step=2, max_new_tokens=8, seq=96, eval_n=6,
                        domains=["arithmetic", "linear_equation"], init=ck, ckpt_dir=tmp / "ck", tok=tok,
                        device="cpu", data_dir=tmp / "data", log=lambda *a: None, curriculum=True,
                        process_weight=0.3, anchor_weight=0.5, align_weight=0.1, align_batch=4,
                        grad_combine="pcgrad", warmup_steps=2, out_name="rl")
    assert res["status"] in ("accepted", "rejected")
    assert ck.read_bytes() == before                                   # init never written
    assert res["curriculum"]["level"].keys() == {"arithmetic", "linear_equation"}
    assert "per_level" in res["heldout_before"]
    gc = res["gradient_conflict"]
    assert {"rl|anchor", "rl|align", "anchor|align"} <= set(gc)
    assert (tmp / "ck" / "tiny_rl" / ("best.pt" if res["status"] == "accepted" else "rejected.pt")).exists()


def test_default_rl_config_unchanged():
    from krishna.kcin.rl import RLConfig
    c = RLConfig()
    assert c.process_weight == 0 and c.anchor_weight == 0 and c.align_weight == 0 and c.grad_combine == "sum"
    with pytest.raises(ValueError):
        RLConfig(grad_combine="bogus")


def test_find_checkpoint_uses_promoted_autosft_only_when_newer(tmp_path, monkeypatch):
    import os
    import time
    import krishna.engine as E
    monkeypatch.setattr(E, "CKPT_DIR", tmp_path)

    def mk(name, t):
        p = tmp_path / name / "best.pt"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        os.utime(p, (t, t))
        return p
    now = time.time()
    sft = mk("knb-tiny_sft", now - 200)
    auto = mk("knb-tiny_autosft", now - 100)            # promoted by AutoLearn after the SFT
    assert E.find_checkpoint() == auto
    os.utime(sft, (now, now))                            # SFT retrained after: autosft is stale
    assert E.find_checkpoint() == sft
