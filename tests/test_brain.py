"""Krishna Neural Brain modules: identity at init, causality, ANCF routing maths, caching, verifier, loading."""
import torch

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM

ASSISTANT, TASK_TOKS = 6, {8, 9}


def _cfg(**kw):
    base = dict(vocab_size=300, n_layers=4, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=48,
                brain=True, reason_iters=2)
    base.update(kw)
    return ModelConfig("t", **base)


def _open(m):
    with torch.no_grad():
        m.memory.alpha.fill_(0.5)
        if m.reasoner is not None:
            m.reasoner.beta.fill_(0.5)
        m.brain.workspace.alpha.fill_(0.5)
        for e in m.brain.ancf.experts:
            torch.nn.init.normal_(e.proj.weight, 0.0, 0.05)
        for t in m.brain.planner.tables.values():
            torch.nn.init.normal_(t, 0.0, 0.05)


def _batch(T=20, b_at=11):
    torch.manual_seed(1)
    x = torch.randint(10, 300, (2, T))
    x[:, b_at - 1], x[:, b_at] = ASSISTANT, 8           # ... <ASSISTANT><TASK> reply ...
    return x


def test_identity_at_init_with_cond():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    x = _batch()
    st = (torch.randn(2, 48), torch.randn(2, 48))
    with torch.no_grad():
        b = m.reply_boundary(x, ASSISTANT, TASK_TOKS)
        h_c, logits, _ = m.understand(x, b, mem_state=st)
        cond = m.make_cond(h_c, logits, b, mem_state=st)
        full = m(x, mem_state=st, cond=cond)["logits"]
        brain, reasoner, m.brain, m.reasoner = m.brain, m.reasoner, None, None
        plain = m(x)["logits"]
        m.brain, m.reasoner = brain, reasoner
    assert torch.allclose(full, plain, atol=1e-5)


def test_reply_boundary():
    m = FriendLM(_cfg(reason_iters=0))
    x = _batch(b_at=11)
    x[0, 3] = ASSISTANT                                   # an earlier assistant turn: the LAST one counts
    assert m.reply_boundary(x, ASSISTANT, TASK_TOKS).tolist() == [11, 11]


def test_cond_only_affects_reply_positions_and_stays_causal():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    _open(m)
    x = _batch()
    with torch.no_grad():
        b = m.reply_boundary(x, ASSISTANT, TASK_TOKS)
        h_c, logits, _ = m.understand(x, b)
        cond = m.make_cond(h_c, logits, b)
        a = m(x, cond=cond)["logits"]
        no = m(x)["logits"]
        x2 = x.clone()
        x2[:, 15:] = (x2[:, 15:] + 3) % 300
        a2 = m(x2, cond=cond)["logits"]
    assert torch.allclose(a[:, :11], no[:, :11], atol=1e-5)         # prompt untouched by plan/workspace
    assert not torch.allclose(a[:, 11:], no[:, 11:])                # reply conditioned
    assert torch.allclose(a[:, :15], a2[:, :15], atol=1e-5)          # causal


def test_ancf_routing_maths():
    torch.manual_seed(0)
    m = FriendLM(_cfg(n_experts=4, ancf_topk=2))
    anc = m.brain.ancf
    h = torch.randn(2, 7, 64)
    avail = torch.tensor([False, True, True, True, True, True])
    alpha, p = anc.route(h, avail)
    assert torch.allclose(alpha.sum(-1), torch.ones(2, 7), atol=1e-6)
    assert ((alpha > 0).sum(-1) == 2).all()                         # sparse top-k
    assert (alpha[..., 0] == 0).all() and (p[..., 0] == 0).all()    # unavailable module never routed
    anc.lam = 0.0
    _, p0 = anc.route(h, avail)
    anc.lam = 5.0
    _, p5 = anc.route(h, avail)
    assert p5[..., 1].mean() < p0[..., 1].mean()                    # cost penalty: the reasoner is the costliest


def test_kv_cache_with_full_brain():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    _open(m)
    x = _batch()
    st = (torch.randn(2, 48), torch.randn(2, 48))
    with torch.no_grad():
        b = m.reply_boundary(x, ASSISTANT, TASK_TOKS)
        h_c, logits, _ = m.understand(x, b, mem_state=st)
        cond = m.make_cond(h_c, logits, b, mem_state=st)
        full = m(x, mem_state=st, cond=cond)["logits"]
        o = m(x[:, :12], mem_state=st, cond=cond, kv_cache=m.empty_cache(), start_pos=0)
        outs = [o["logits"]]
        for p in range(12, 20):
            o = m(x[:, p:p + 1], mem_state=st, cond=cond, kv_cache=o["kv_cache"], start_pos=p)
            outs.append(o["logits"])
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)


def test_gradients_and_aux_losses():
    torch.manual_seed(0)
    m = FriendLM(_cfg())
    _open(m)
    x = _batch()
    b = m.reply_boundary(x, ASSISTANT, TASK_TOKS)
    h_c, logits, _ = m.understand(x, b)
    gold = {"act": torch.tensor([2, -100]), "length": torch.tensor([0, 1])}
    cond = m.make_cond(h_c, logits, b, gold=gold)
    out = m(x, targets=x, loss_mask=torch.ones_like(x), cond=cond)
    assert out["aux_loss"] is not None and "ancf" in out
    loss = out["loss"] + out["aux_loss"] + sum(v.float().mean() for v in logits.values())
    loss.backward()
    named = dict(m.brain.named_parameters())
    for n in ("ancf.router.weight", "ancf.experts.0.proj.weight", "workspace.alpha", "workspace.init",
              "planner.tables.act", "heads.heads.intent.weight"):
        assert named[n].grad is not None and named[n].grad.abs().sum() > 0, n


def test_planner_teacher_forcing():
    torch.manual_seed(0)
    m = FriendLM(_cfg(reason_iters=0))
    _open(m)
    logits = {k: torch.randn(2, n) for k, n in m.brain.heads.SPECS.items()}
    gold = {"act": torch.tensor([3, 3]), "length": torch.tensor([1, 1]), "follow_up": torch.tensor([0, 0]),
            "emotion": torch.tensor([5, 5])}
    p = m.brain.planner(logits, gold)
    tb = m.brain.planner.tables
    expect = tb["act"][3] + tb["length"][1] + tb["follow_up"][0] + tb["emotion"][5]
    assert torch.allclose(p[0], expect, atol=1e-6) and torch.allclose(p[1], expect, atol=1e-6)


def test_verifier_learns_matching():
    torch.manual_seed(0)
    from krishna.brain.modules import RelevanceVerifier
    v = RelevanceVerifier(32, 16)
    keys = torch.randn(8, 32)
    opt = torch.optim.Adam(v.parameters(), lr=1e-2)
    first = None
    for _ in range(150):
        idx = torch.randperm(8)
        loss, acc = v.infonce(keys[idx] + 0.05 * torch.randn(8, 32), keys[idx] * 2 + 0.05 * torch.randn(8, 32))
        first = first or float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < 0.3 * first and float(acc) == 1.0


def test_add_brain_to_trained_model(tmp_path):
    torch.manual_seed(0)
    base = FriendLM(_cfg(brain=False, reason_iters=0)).eval()
    torch.save({"config": base.cfg.to_dict(), "model": base.state_dict(), "extra": {}}, tmp_path / "lm.pt")
    m, _ = FriendLM.load(tmp_path / "lm.pt", overrides={"brain": True, "reason_iters": 2})
    x = torch.randint(0, 300, (1, 10))
    with torch.no_grad():
        assert torch.allclose(m.eval()(x)["logits"], base(x)["logits"], atol=1e-5)


def test_train_brain_end_to_end(tmp_path, monkeypatch):
    """Tiny model + synthetic chats + synthetic GoEmotions: every loss runs, backbone stays frozen,
    checkpoint is written, validation reports conditioned vs plain LM loss."""
    import json
    import random
    import krishna.brain.labels as Lb
    import krishna.training.data as D
    import krishna.tracking as tr
    from krishna.brain.train import train_brain
    from krishna.config import TrainConfig
    from krishna.tokenizer.bpe import KrishnaTokenizer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    words = "hello how are you sad happy exam paris capital what why yes no python list sorry great".split()
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(words, k=10)) for _ in range(300)], 500,
                                 tmp_path / "tok.json", min_frequency=1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        for task, reply in (("friendly", "Hello! How are you?"), ("reasoning", "So the answer is yes."),
                            ("information", "The capital is Paris.")):
            recs = [{"task": task, "messages": [{"role": "user", "content": " ".join(rnd.choices(words, k=6))},
                                                {"role": "assistant", "content": reply}]} for _ in range(30)]
            (d / f"chat_{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(D, "PROCESSED_DIR", tmp_path / "data")
    emo = [("i am so happy", 1), ("this is sad", 3), ("why is this", 0)] * 20
    monkeypatch.setattr(Lb, "goemotions", lambda split="train", root=None: emo)
    cfg = _cfg(vocab_size=tok.vocab_size, max_seq_len=192)
    torch.manual_seed(0)
    m = FriendLM(cfg)
    bb = {n: p.detach().clone() for n, p in m.backbone.named_parameters()}
    tc = TrainConfig(batch_size=4, grad_accum=1, lr=3e-3, warmup_steps=2, max_steps=6, seq_len=180,
                     eval_every=3)
    res = train_brain(m, tok, tc, torch.device("cpu"), tmp_path / "ck", log=lambda *a: None)
    assert res["steps"] == 6 and (tmp_path / "ck" / "best.pt").exists()
    assert all(torch.equal(p, bb[n]) for n, p in m.backbone.named_parameters())      # backbone frozen
    assert m.brain.workspace.gate() > 0 or m.brain.ancf.router.weight.abs().sum() > 0


def test_runtime_returns_measured_cognition(tmp_path):
    import random
    from krishna.brain.runtime import BrainRuntime, MetaPolicy
    from krishna.inference.generate import GenConfig
    from krishna.tokenizer.bpe import KrishnaTokenizer
    from krishna.training.data import SYSTEM_PROMPT
    rnd = random.Random(0)
    words = "hello how are you sad happy exam paris capital what why yes no".split()
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(words, k=10)) for _ in range(200)], 450,
                                 tmp_path / "t.json", min_frequency=1)
    torch.manual_seed(0)
    m = FriendLM(_cfg(vocab_size=tok.vocab_size, max_seq_len=256)).eval()
    _open(m)
    ids, _ = tok.encode_chat([{"role": "user", "content": "hello how are you"}], task="friendly",
                             system=SYSTEM_PROMPT, add_generation_prompt=True)
    rt = BrainRuntime(m, tok, MetaPolicy(candidates=(2, 2, 2)))
    turn = rt.respond(ids, "friendly", GenConfig(max_new_tokens=8, temperature=0.0), 0)
    c = turn.cognition
    assert len(turn.candidates) == 2 and turn.text == max(turn.candidates, key=lambda x: x["score"])["text"]
    for k in ("intent", "emotion", "planned_act", "complexity", "ancf", "verifier_prob", "decision", "total_ms"):
        assert k in c, k
    assert abs(sum(c["ancf"].values()) - 1.0) < 1e-2          # routing weights are a distribution
    assert 0.0 <= c["verifier_prob"] <= 1.0


def test_ablation_switches_restore_and_change_behaviour():
    from krishna.evaluation.ablation_knb import CONFIGS, configured
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    _open(m)
    x = _batch()
    with torch.no_grad():
        b = m.reply_boundary(x, ASSISTANT, TASK_TOKS)
        h_c, lg, _ = m.understand(x, b)
        full = m(x, cond=m.make_cond(h_c, lg, b))["logits"]
        with configured(m, CONFIGS["B0"]) as m0:
            assert m0.brain is None and m0.reasoner is None
            b0 = m0(x)["logits"]
        with configured(m, CONFIGS["B3"]) as m3:
            assert m3.brain.ancf.override == "uniform" and not m3.brain.use_plan
            c3 = m3.make_cond(*m3.understand(x, b)[:2], b)
            assert c3["plan"] is None and c3["workspace"] is None
        with configured(m, CONFIGS["B4"]) as m4:
            a, _ = m4.brain.ancf.route(torch.randn(1, 3, 64), torch.ones(6, dtype=torch.bool))
            assert torch.all(a[..., 1] == 1)                         # everything to the reasoner
        assert m.brain is not None and m.reasoner is not None and m.brain.ancf.override is None   # restored
        again = m(x, cond=m.make_cond(h_c, lg, b))["logits"]
    assert torch.allclose(full, again) and not torch.allclose(full, b0)
