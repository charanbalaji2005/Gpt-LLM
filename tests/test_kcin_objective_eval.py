"""KCIN objective_eval: multi-task objective, gradient conflicts / PCGrad, neural-only guard + engine,
bootstrap CIs, independent evaluation plumbing, B8-B11 ablation rows. Tiny CPU models only."""
import json
import random

import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import independent as I
from krishna.kcin import objective as O
from krishna.model.friendlm import FriendLM

WORDS = "hello how are you sad happy exam dog cat job new died lost won great sorry loss congrats".split()


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    from krishna.training.data import SYSTEM_PROMPT
    rnd = random.Random(0)
    d = tmp_path_factory.mktemp("tok")
    # The system prompt is part of every chat encoding. Without its words in the corpus this 500-token tokenizer
    # split it into 124 pieces, so at seq=128 no reply fitted and every CCRL group was empty (real tokenizer: 47).
    corpus = [" ".join(rnd.choices(WORDS, k=10)) for _ in range(300)] + [SYSTEM_PROMPT] * 50
    return KrishnaTokenizer.train(corpus, 500, d / "tok.json", min_frequency=1)


def _model(tok, **kw):
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=192, lstm_hidden=32, **{"use_lstm_memory": False, **kw})
    torch.manual_seed(0)
    return FriendLM(cfg)


def _lm_batch(tok, B=3, T=24):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(5, tok.vocab_size, (B, T + 1), generator=g)
    return {"input_ids": x[:, :-1], "targets": x[:, 1:], "loss_mask": torch.ones(B, T)}


def _data(tmp_path, n=24):
    rnd = random.Random(1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True, exist_ok=True)
        recs = []
        for i in range(n):
            u, a = ((f"my {rnd.choice(['dog', 'cat'])} died", "I am so sorry for your loss.") if i % 2 else
                    (f"I won a new {rnd.choice(['job', 'exam'])}", "Congrats, that is great news!"))
            recs.append({"task": "friendly", "messages": [{"role": "user", "content": u},
                                                          {"role": "assistant", "content": a}]})
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return tmp_path / "data"


def _block0_grad(m):
    return sum(float(p.grad.abs().sum()) for p in m.backbone.blocks[0].parameters() if p.grad is not None)


# ------------------------------------------------------------------ objective
def test_defaults_only_language_and_unknown_terms_rejected():
    obj = O.MultiTaskObjective()
    assert obj.active() == ["language"]
    assert all(obj.lambdas[k] == 0 for k in O.AUX_TASKS)
    with pytest.raises(ValueError):
        O.MultiTaskObjective(lambdas={"telepathy": 1.0})
    with pytest.raises(ValueError):                           # lambda > 0 without a loss function
        O.MultiTaskObjective(lambdas={"emotion": 0.5})


def test_every_term_reaches_backbone_and_masks_skip_unlabelled(tok):
    m = _model(tok)
    b = _lm_batch(tok)

    def sem(model, batch, ctx):                               # per-sample loss on the shared hidden state
        return O.lm_forward(model, batch, ctx)["hidden"].pow(2).mean((1, 2))

    def emo(model, batch, ctx):                               # only sample 1 is labelled
        h = O.lm_forward(model, batch, ctx)["hidden"].mean((1, 2))
        return h.abs(), torch.tensor([False, True, False])

    def mem(model, batch, ctx):                               # no labels in this batch
        return None

    obj = O.MultiTaskObjective({"semantic": sem, "emotion": emo, "memory": mem},
                               {"semantic": 0.5, "emotion": 0.3, "memory": 1.0})
    total, info = obj.compute(m, b)
    assert set(info["terms"]) == {"language", "semantic", "emotion"}
    assert info["supervised"]["emotion"] == 1 and info["supervised"]["memory"] == 0 and info["losses"]["memory"] is None
    for name, t in info["terms"].items():                     # each term alone sends gradient into the backbone
        m.zero_grad(set_to_none=True)
        t.backward(retain_graph=True)
        assert _block0_grad(m) > 0, name
    m.zero_grad(set_to_none=True)
    diag = obj.backward(m, total, info, monitor=True)
    assert _block0_grad(m) > 0
    assert set(diag["grad_norm"]) == {"language", "semantic", "emotion"} and all(v > 0 for v in diag["grad_norm"].values())
    assert len(diag["cosine"]) == 3


def test_label_mask_from_batch_and_all_masked_term_skipped(tok):
    m = _model(tok)
    b = {**_lm_batch(tok), "label_masks": {"concept": torch.zeros(3, dtype=torch.bool)}}
    obj = O.MultiTaskObjective({"concept": lambda mm, bb, c: O.lm_forward(mm, bb, c)["hidden"].mean((1, 2))},
                               {"concept": 1.0})
    _, info = obj.compute(m, b)
    assert "concept" not in info["terms"] and info["supervised"]["concept"] == 0


def test_conflict_detection_and_pcgrad(tok):
    m = _model(tok)
    b = _lm_batch(tok)
    up = lambda mm, bb, c: O.lm_forward(mm, bb, c)["hidden"].mean()        # noqa: E731
    down = lambda mm, bb, c: -O.lm_forward(mm, bb, c)["hidden"].mean()     # noqa: E731
    obj = O.MultiTaskObjective({"semantic": up, "concept": down}, {"language": 0.0, "semantic": 1.0, "concept": 1.0},
                               pcgrad=True)
    total, info = obj.compute(m, b)
    diag = obj.backward(m, total, info)
    assert diag["cosine"]["semantic|concept"] < -0.99
    assert diag["conflicts"] and diag["conflicts"][0]["a"] == "semantic" and diag.get("pcgrad")
    # exactly opposite gradients: PCGrad projects each onto the other's normal plane -> zero shared update
    assert all(float(p.grad.abs().max()) < 1e-5 for p in O.shared_parameters(m) if p.grad is not None)
    # agreeing terms are not projected: PCGrad == plain sum
    g = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([1.0, 1.0])}
    assert torch.allclose(obj.pcgrad_combine(g), torch.tensor([2.0, 1.0]))


def test_head_loss_uses_existing_brain_heads(tok):
    from krishna.brain import labels as L
    m = _model(tok, brain=True, n_experts=2)
    b = {**_lm_batch(tok), "boundary": torch.tensor([5, 10, 20]),
         "emotion": torch.tensor([0, -1, len(L.EMOTIONS) - 1])}
    obj = O.MultiTaskObjective({"emotion": O.head_loss("emotion"), "routing": O.routing_loss},
                               {"emotion": 1.0, "routing": 0.1})
    total, info = obj.compute(m, b)
    assert info["supervised"]["emotion"] == 2 and "routing" in info["terms"]
    m.zero_grad(set_to_none=True)
    info["terms"]["emotion"].backward(retain_graph=True)
    assert _block0_grad(m) > 0


def test_ccrl_terms_split_and_reach_backbone(tok, tmp_path):
    from krishna.training import ccrl as C
    m = _model(tok)
    items = C.load_pairs("train", ("friendly",), limit=6, data_dir=_data(tmp_path))
    obj = O.MultiTaskObjective(O.make_ccrl_losses(tok, k=3, seq=128), {"contrastive": 1.0})
    total, info = obj.compute(m, {"items": items})
    assert {"language", "contrastive"} <= set(info["terms"])
    m.zero_grad(set_to_none=True)
    info["terms"]["contrastive"].backward()
    assert _block0_grad(m) > 0


def test_train_multitask_gate_never_overwrites_init(tok, tmp_path):
    m = _model(tok)
    init = tmp_path / "t_sft" / "best.pt"
    m.save(init)
    before = init.read_bytes()
    res = O.train_multitask("t", steps=4, batch=4, k=2, seq=128, lr=1e-3, eval_every=2, eval_n=6, monitor_every=2,
                            tasks=("friendly",), device="cpu", init=init, out_dir=tmp_path / "t_kcin_mt",
                            data_dir=_data(tmp_path), tok=tok, pcgrad=True, log=lambda *a: None)
    assert init.read_bytes() == before
    assert res["accepted"] == (tmp_path / "t_kcin_mt" / "best.pt").exists()
    assert res["grad_log"] and "language|contrastive" in res["grad_log"][0]["cosine"]
    assert (tmp_path / "t_kcin_mt" / "kcin_mt_report.json").exists()
    with pytest.raises(ValueError):
        O.train_multitask("t", steps=1, init=init, out_dir=init.parent, tok=tok, device="cpu", log=lambda *a: None)


# ------------------------------------------------------------------ neural-only
def test_guard_blocks_every_entry_point_and_restores():
    from krishna.tools import web_search as W
    from krishna.tools import math_engine as M
    orig = W.web_search
    with I.neural_only_guard():
        for fn in (lambda: W.web_search("x"), lambda: M.solve_query("2+2")):
            with pytest.raises(I.NeuralOnlyViolation):
                fn()
        from krishna.rag.index import KnowledgeIndex
        with pytest.raises(I.NeuralOnlyViolation):
            KnowledgeIndex.load()
    assert W.web_search is orig
    assert M.solve_query("2+2") is not None                    # restored: the real tool works again


def test_neural_only_engine_never_calls_tools(tok, monkeypatch):
    """Monkeypatch every non-neural path to raise; the neural-only engine must still answer from the model."""
    from krishna.engine import KrishnaEngine
    from krishna.inference.generate import GenConfig
    from krishna.memory.episodic import EpisodicMemory
    from krishna.rag.index import KnowledgeIndex
    from krishna.tools import code_sandbox, math_engine, web_search

    def boom(*a, **k):
        raise AssertionError("non-neural path called")
    for mod, name in [(web_search, "web_search"), (web_search, "read_url"), (web_search, "site_search"),
                      (math_engine, "solve_query"), (KnowledgeIndex, "search"), (code_sandbox.Sandbox, "run_tests"),
                      (EpisodicMemory, "retrieve"), (KrishnaEngine, "_recall"), (KrishnaEngine, "_rag"),
                      (KrishnaEngine, "_verify_code"), (KrishnaEngine, "_verify_and_ground")]:
        monkeypatch.setattr(mod, name, boom)
    eng = I.make_neural_only_engine(model=_model(tok, use_lstm_memory=True), tok=tok,
                                    gen=GenConfig(max_new_tokens=6, temperature=0.0))
    assert eng.engine.grounding is False and eng.engine.online is False
    for q in ("what is 2+2", "search the web for news about dogs", "what did I say earlier?",
              "write python code to sort a list", "my dog died"):
        r = eng.respond(q)
        assert r.source == "model" and r.raw_model_text == r.text and r.decision["mode"] == "neural-only"
        assert not r.tools and not r.citations and not r.memories_used
    assert eng.engine.lstm_state is not None
    with pytest.raises(ValueError):
        I.NeuralOnlyEngine(I.engine_from_model(_model(tok), tok, grounding=True))


def test_bootstrap_ci():
    ci = I.bootstrap_ci([1, 1, 0, 1] * 25, n_boot=500)
    assert ci["n"] == 100 and ci["mean"] == 0.75 and ci["lo"] < 0.75 < ci["hi"]
    assert 0.6 < ci["lo"] and ci["hi"] < 0.9
    assert I.proportion_ci(75, 100, 500) == ci
    assert I.bootstrap_ci([])["mean"] is None
    assert I.bootstrap_ci([1.0] * 10)["lo"] == 1.0


def test_evaluate_independent_tags_modes(tok, tmp_path, monkeypatch):
    import krishna.brain.evaluate as BE
    import krishna.evaluation.conversation_eval as CE
    data = _data(tmp_path, n=12)
    proc = tmp_path / "proc"
    (proc / "test").mkdir(parents=True)
    (proc / "test" / "chat_math.jsonl").write_text("".join(json.dumps(
        {"messages": [{"role": "user", "content": f"What is {i} plus 2?"},
                      {"role": "assistant", "content": f"The answer is {i + 2}."}]}) + "\n" for i in range(4)),
        encoding="utf-8")
    monkeypatch.setattr(BE, "PROCESSED_DIR", proc)
    monkeypatch.setattr(CE, "PROCESSED_DIR", proc)
    res = I.evaluate_independent("t", model=_model(tok), tok=tok, n=4, samples=1, ranking_n=4, ctx_n=4,
                                 max_new_tokens=8, modes=("neural-only", "memory-assisted", "tool-assisted"),
                                 n_boot=200, data_dir=data, out_dir=tmp_path / "out", log=lambda *a: None)
    no = res["modes"]["neural-only"]
    assert no["math"]["accuracy"]["n"] == 4 and "lo" in no["math"]["accuracy"]
    assert "reasoning" in no and "context_sensitivity" in no and "category_pass" in no["conversation"]
    assert res["modes"]["memory-assisted"].get("skipped")             # tiny model has no memory module
    tm = res["modes"]["tool-assisted"]["math"]["accuracy"]
    assert tm["n"] == 4 and tm["mean"] == 1.0                          # SymPy solves "i plus 2"
    assert res["_path"].endswith(".json")


# ------------------------------------------------------------------ ablation rows
def test_ablation_b8_b11_additive(tok, tmp_path):
    from krishna.evaluation import ablation_knb as A
    for k in ("B0", "B1", "B3", "B4", "B5", "B6", "B7"):
        assert k in A.CONFIGS and "checkpoint_stage" not in A.CONFIGS[k]
    assert A.CONFIGS["B7"] == dict(desc="ANCF, complete KNB", brain=True, memory=True, reasoner=True,
                                   route="learned", plan=True, workspace=True)
    assert {"B8", "B9", "B10", "B11"} <= set(A.CONFIGS) and set(A.KCIN_SPEC_MAP) == {f"B{i}" for i in range(12)}
    assert A.CONFIGS["B8"]["workspace"] is False and A.CONFIGS["B10"]["topk"] == 2
    ck = tmp_path / "t_brain" / "best.pt"
    assert A.stage_checkpoint(ck, ("rlvr", "dpo")) is None
    m = _model(tok, brain=True, n_experts=2)
    m.save(tmp_path / "t_dpo" / "best.pt")
    assert A.stage_checkpoint(ck, ("rlvr", "dpo")) == tmp_path / "t_dpo" / "best.pt"
    with A.configured(m, A.CONFIGS["B10"]) as mm:
        assert mm.brain.ancf.topk == 2 and mm.brain.ancf.override is None
    assert m.brain.ancf.topk == 0                                       # restored
    with A.configured(m, A.CONFIGS["B8"]) as mm:
        assert mm.brain.use_plan and not mm.brain.use_workspace
