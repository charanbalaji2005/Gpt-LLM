"""Fast tests (CPU, < 1 minute). Run:  pytest -q

They check the properties a reviewer would ask about: causal masking really
is causal, KV-cache generation equals a full forward pass, the loss only
trains on assistant tokens, tools verify answers, and safety filters hold.
"""
import random

import pytest
import torch

from krishna.config import ModelConfig, TASKS


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    words = "hey bro how are you today the cuda kernel was hard solve x equation python code friend".split()
    texts = [" ".join(rnd.choices(words, k=12)) for _ in range(400)]
    texts += ["नमस्ते दोस्त कैसे हो", "హాయ్ ఎలా ఉన్నావు", "def f(x):\n    return x * 2", "🎉🔥 nice"] * 20
    return KrishnaTokenizer.train(texts, 600, tmp_path_factory.mktemp("tok") / "tok.json", min_frequency=1)


@pytest.fixture()
def cfg(tok):
    return ModelConfig("test", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                       max_seq_len=64, lstm_hidden=32)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    import krishna.tracking as tr
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "state.sqlite")


# ---------------------------------------------------------------- tokenizer
@pytest.mark.parametrize("text", ["Hey bro, how are you?", "नमस्ते दोस्त", "హాయ్ ఎలా ఉన్నావు", "def f(x):\n    return 1", "🎉 ok"])
def test_tokenizer_roundtrip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_chat_loss_mask_only_on_assistant(tok):
    msgs = [{"role": "user", "content": "hey bro"}, {"role": "assistant", "content": "how are you"}]
    ids, mask = tok.encode_chat(msgs, task="friendly", system="sys")
    assert len(ids) == len(mask)
    trained = [i for i, m in zip(ids, mask) if m]
    assert tok.decode(trained, skip_special=True).strip() == "how are you"
    assert trained[-1] == tok.end_turn_id                      # model learns to stop
    assert tok.special["<FRIENDLY>"] in ids and tok.special["<FRIENDLY>"] not in trained


# ---------------------------------------------------------------- model
def test_shapes_params_and_weight_tying(cfg):
    from krishna.model.friendlm import FriendLM
    m = FriendLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    assert m(x)["logits"].shape == (2, 16, cfg.vocab_size)
    assert m.backbone.lm_head.weight is m.backbone.tok_emb.weight
    assert m.num_params() < sum(p.numel() for p in m.parameters()) + cfg.vocab_size * cfg.d_model


def test_attention_is_causal(cfg):
    from krishna.model.friendlm import FriendLM
    torch.manual_seed(0)
    m = FriendLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 12))
    y = x.clone(); y[0, 8:] = (y[0, 8:] + 1) % cfg.vocab_size      # change only the future
    a, b = m(x)["logits"], m(y)["logits"]
    assert torch.allclose(a[0, :8], b[0, :8], atol=1e-5)
    assert not torch.allclose(a[0, 8:], b[0, 8:])


def test_kv_cache_matches_full_forward(cfg):
    from krishna.model.friendlm import FriendLM
    torch.manual_seed(0)
    m = FriendLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 10))
    full = m(x)["logits"][0]
    out = m(x[:, :6], kv_cache=[(None, None)] * cfg.n_layers)
    steps = [out["logits"][0, -1]]
    cache = out["kv_cache"]
    for p in range(6, 10):
        o = m(x[:, p:p + 1], kv_cache=cache, start_pos=p)
        cache = o["kv_cache"]
        steps.append(o["logits"][0, -1])
    assert torch.allclose(torch.stack(steps[:-1]), full[5:9], atol=1e-4)


def test_masked_loss_ignores_masked_tokens(cfg):
    from krishna.model.friendlm import FriendLM
    m = FriendLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 8)); t = torch.randint(0, cfg.vocab_size, (1, 8))
    mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    l1 = m(x, targets=t, loss_mask=mask)["loss"]
    t2 = t.clone(); t2[0, :4] = (t2[0, :4] + 3) % cfg.vocab_size  # change only masked targets
    assert torch.allclose(l1, m(x, targets=t2, loss_mask=mask)["loss"])


def test_gradients_reach_lstm_memory_and_adapters(cfg):
    from krishna.model.friendlm import FriendLM
    m = FriendLM(cfg)
    st = m.memory.init_state(1, "cpu")
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    o1 = m(x, mem_state=st, return_hidden=True, task_ids=torch.tensor([0]))
    st = m.memory.update(o1["hidden"], torch.ones(1, 8, dtype=torch.bool), st)
    loss = m(x, targets=x, mem_state=st, task_ids=torch.tensor([0]))["loss"]
    loss.backward()
    # gated cross-attention memory: at init tanh(alpha)=0, so only the gate itself receives gradient;
    # the write path (pooling, LSTM cell, slots) learns once the gate opens (tests/test_memory.py)
    assert m.memory.alpha.grad.abs().sum() > 0
    m.zero_grad()
    with torch.no_grad():
        m.memory.alpha.fill_(0.5)
    o1 = m(x, return_hidden=True, task_ids=torch.tensor([0]))
    st = m.memory.update(o1["hidden"], torch.ones(1, 8, dtype=torch.bool), m.memory.init_state(1, "cpu"))
    loss = m(x, targets=x, mem_state=st, task_ids=torch.tensor([0]))["loss"]
    loss.backward()
    assert m.memory.cell.weight_ih.grad.abs().sum() > 0
    assert m.backbone.blocks[0].adapter.up.grad.abs().sum() > 0      # up is zero-init: it learns first


def test_save_load_roundtrip(cfg, tmp_path):
    from krishna.model.friendlm import FriendLM
    m = FriendLM(cfg).eval()
    m.save(tmp_path / "m.pt")
    m2, _ = FriendLM.load(tmp_path / "m.pt")
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    assert torch.allclose(m(x)["logits"], m2(x)["logits"])


def test_generation_is_deterministic_with_seed(cfg):
    from krishna.inference.generate import GenConfig, generate
    from krishna.model.friendlm import FriendLM
    torch.manual_seed(0)
    m = FriendLM(cfg)
    g = GenConfig(max_new_tokens=10, seed=7)
    assert generate(m, [1, 2, 3], set(), g)[0] == generate(m, [1, 2, 3], set(), g)[0]
    assert len(generate(m, [1, 2, 3], set(), GenConfig(max_new_tokens=5, temperature=0))[0]) == 5


# ---------------------------------------------------------------- data
def test_adapters_detect_common_schemas():
    from krishna.data.adapters import row_to_record, _parse_dialog_cell
    assert row_to_record({"question": "q", "answer": "a"})["type"] == "chat"
    assert row_to_record({"instruction": "i", "input": "", "output": "o"})["messages"][1]["content"] == "o"
    assert row_to_record({"text": "a long story"})["type"] == "text"
    assert _parse_dialog_cell("['Hi there' 'Hello!' 'How are you?']") == ["Hi there", "Hello!", "How are you?"]
    assert _parse_dialog_cell("Hi __eou__ Hello __eou__") == ["Hi ", " Hello "]
    r = row_to_record({"context": "ctx", "question": "q?", "answers": "{'text': ['42'], 'answer_start': [0]}"})
    assert r["messages"][1]["content"] == "42" and r["context"] == "ctx"


def test_cleaning_pii_dedup_contamination():
    from krishna.data.cleaning import ContaminationChecker, MinHashDeduper, detect_script, scrub_pii
    assert "[EMAIL]" in scrub_pii("mail me at a.b@x.com") and "[PHONE]" in scrub_pii("call +91 98765 43210")
    d = MinHashDeduper()
    base = "The quick brown fox jumps over the lazy dog near the river bank every single morning. " * 4
    assert not d.is_duplicate(base) and d.is_duplicate(base.replace("morning", "mornings"))
    assert detect_script("నమస్కారం") == "te" and detect_script("नमस्ते") == "hi" and detect_script("hello") == "en"
    c = ContaminationChecker(["one two three four five six seven eight nine ten eleven twelve thirteen"])
    assert c.contaminated("zero one two three four five six seven eight nine ten eleven twelve thirteen")


# ---------------------------------------------------------------- RAG
def test_bm25_and_hybrid_search():
    import numpy as np
    from krishna.rag.index import Chunk, KnowledgeIndex, chunk_text
    docs = ["Dijkstra finds shortest paths using a priority queue", "A stack is last in first out",
            "Binary search halves a sorted array"]
    emb = np.eye(3, dtype="float32")
    idx = KnowledgeIndex([Chunk(i, d, "s", "t", 0) for i, d in enumerate(docs)], emb)
    assert "Dijkstra" in idx.search("shortest path priority queue", 1)[0].chunk.text
    hit = idx.search("stack", 1, q_emb=np.array([0, 1, 0], dtype="float32"))[0]
    assert hit.bm25_rank == 0 and hit.dense_rank == 0              # both rankers agree -> RRF top
    assert len(chunk_text("# A\nalpha beta gamma delta epsilon\n\n# B\nzeta eta theta iota kappa")) == 2


# ---------------------------------------------------------------- tools
def test_math_engine_verified_and_safe():
    from krishna.tools.math_engine import MathError, solve_query
    r = solve_query("solve x^2 - 5x + 6 = 0")
    assert r.verified and "2" in r.answer and "3" in r.answer
    assert solve_query("integrate x*exp(x)").verified
    assert solve_query("hey bro") is None
    with pytest.raises(MathError):
        solve_query("solve __import__('os').system('ls')")


def test_sandbox_runs_and_limits():
    from krishna.tools.code_sandbox import Sandbox
    try:
        sb = Sandbox(cpu_s=2)
    except RuntimeError:
        pytest.skip("no sandbox backend on this machine")
    rep = sb.run_tests("print(sum(map(int, input().split())))", "python", [{"input": "2 3\n", "output": "5"}])
    assert rep.all_passed
    rep = sb.run_tests("while True: pass", "python", [{"input": "", "output": ""}])
    assert not rep.all_passed


# ---------------------------------------------------------------- memory & routing
def test_episodic_memory_contradiction_and_questions():
    from krishna.memory.episodic import EpisodicMemory
    m = EpisodicMemory("u")
    assert m.extract_and_store("My name is Krishna and I study CSE") == ["User's name is Krishna", "I study CSE"]
    assert m.extract_and_store("Do you remember my name?") == []          # questions are not facts
    m.extract_and_store("Call me Krish.")
    names = [x.text for x in m.all() if x.key == "name"]
    assert names == ["User's name is Krish"]                               # newest value wins
    assert m.retrieve("what is my name")[0].text == "User's name is Krish"


@pytest.mark.parametrize("query,expected", [
    ("Hey bro, how are you?", {"memory"}), ("solve x^2 - 5x + 6 = 0", {"math"}),
    ("What is the latest AI news today?", {"web"}), ("Implement an AVL tree in C++", {"code"})])
def test_ahmrr_decisions(query, expected):
    from krishna.router.ahmrr import AHMRRController
    from krishna.router.router import RuleRouter
    r = RuleRouter()
    d = AHMRRController().decide(r.predict(query), r.flags(query), {c: True for c in ("memory", "rag", "web", "math", "code")},
                                 retrieval_conf=0.0, memory_rel=0.3)
    assert expected <= set(d.components)


def test_ahmrr_learns_from_failures():
    from krishna.router.ahmrr import AHMRRController
    from krishna.router.router import RuleRouter
    q, r, c = "latest news today", RuleRouter(), AHMRRController()
    av = {x: True for x in ("memory", "rag", "web", "math", "code")}
    assert "web" in c.decide(r.predict(q), r.flags(q), av).components
    for _ in range(3):
        c.observe_verification("web", False)
    assert "web" not in c.decide(r.predict(q), r.flags(q), av).components


def test_cli_help():
    from typer.testing import CliRunner
    from krishna.cli import app
    res = CliRunner().invoke(app, ["--help"])
    assert res.exit_code == 0 and "dataset" in res.output
    assert len(TASKS) == 6
