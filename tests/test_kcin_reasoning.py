"""KCIN conditioned latent reasoner (krishna/kcin/reasoning.py) on tiny CPU models.

Checks the claims in the module docstring: zero-init concept/goal projections leave the RLRE output unchanged,
gradients reach the shared backbone, halting probabilities are proper, budgets 1..16 (beyond the RLRE's
max_iters) work, early stop / loop-safety guards, GRU/LSTM alternatives start as identity, persistence.
"""
import pytest
import torch

from krishna.config import ModelConfig
from krishna.kcin import logic_tasks as LT
from krishna.kcin.reasoning import (MAX_BUDGET, ConditionedLatentReasoner, KCINReasoningLM, causal_mean, goal_id,
                                    score_seqs)
from krishna.model.friendlm import FriendLM

D = 64


def _cfg(**kw):
    base = dict(vocab_size=300, n_layers=4, d_model=D, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=48,
                reason_iters=4)
    base.update(kw)
    return ModelConfig("t", **base)


def _open(reasoner_or_base, beta=0.6):
    with torch.no_grad():
        reasoner_or_base.beta.fill_(beta)


def _rope(lm, T):
    return lm.backbone.rope_cos[:T], lm.backbone.rope_sin[:T]


def _setup(mode="act", seed=0, **kw):
    torch.manual_seed(seed)
    lm = FriendLM(_cfg(reason_mode=mode, **kw)).eval()
    _open(lm.reasoner)
    return lm


# ------------------------------------------------------------------------------------------- zero-init claim
def test_conditioning_projections_are_zero_init():
    lm = _setup()
    r = ConditionedLatentReasoner(lm.reasoner, D)
    assert torch.count_nonzero(r.cond_c.weight) == 0 and torch.count_nonzero(r.cond_g.weight) == 0
    # REUSES the RLRE's parameters (block, iteration embeddings, inject, halting head, gate): same objects
    assert r.base is lm.reasoner
    assert r.iter_emb(0) is not None and torch.equal(r.iter_emb(3), lm.reasoner.iter_emb[3])


@pytest.mark.parametrize("mode", ["act", "fixed"])
@pytest.mark.parametrize("concept_dim", [2, 3])
def test_output_equals_plain_rlre_at_init(mode, concept_dim):
    """With the RLRE gate OPEN (a 'trained' RLRE, beta != 0) the conditioned reasoner reproduces the RLRE exactly,
    whatever concept / goal vectors are passed (their projections are zero)."""
    lm = _setup(mode)
    B, T = 2, 10
    x = torch.randn(B, T, D)
    cos, sin = _rope(lm, T)
    tids = torch.tensor([0, 1])
    concept = torch.randn(B, D) if concept_dim == 2 else torch.randn(B, T, D)
    goal = torch.randn(B, D) * 5
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    with torch.no_grad():
        y_base, _, st_base = lm.reasoner(x, cos, sin, tids)
        y, st = r(x, cos, sin, tids, None, concept, goal)
    assert not torch.allclose(y_base, x, atol=1e-3)               # the RLRE really does something (gate open)
    assert torch.allclose(y, y_base, atol=1e-6, rtol=0)
    assert torch.allclose(st["halts"], st_base["halts"], atol=1e-6)
    assert torch.allclose(st["ponder"], st_base["ponder"], atol=1e-6)
    assert st["iters_run"] == lm.reasoner.max_iters


def test_kcin_lm_equals_friendlm_at_init():
    """Whole-model claim: wrapping a FriendLM+RLRE in KCINReasoningLM does not change its logits at init
    (goal embedding and causal-mean concept both pass through zero projections)."""
    lm = _setup("act")
    x = torch.randint(0, 300, (2, 16))
    tids = torch.tensor([0, 2])
    with torch.no_grad():
        ref = lm(x, task_ids=tids)["logits"]
        m = KCINReasoningLM(lm).eval()
        out = m(x, task_ids=tids, goal_ids=torch.tensor([1, 5]))
    assert torch.allclose(out["logits"], ref, atol=1e-5, rtol=0)
    assert out["reason"]["iters_run"] == lm.reasoner.max_iters


def test_wrapping_lm_without_reasoner_is_identity():
    torch.manual_seed(0)
    lm = FriendLM(_cfg(reason_iters=0)).eval()
    x = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        ref = lm(x)["logits"]
        m = KCINReasoningLM(lm, reason_iters=3).eval()
        assert lm.reasoner is not None and lm.reasoner.max_iters == 3
        out = m(x, goal_ids=torch.tensor([2]))["logits"]
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_cell_alternatives_start_as_identity(cell):
    lm = _setup("act")
    r = ConditionedLatentReasoner(lm.reasoner, D, cell=cell).eval()
    x = torch.randn(2, 7, D)
    cos, sin = _rope(lm, 7)
    with torch.no_grad():
        y, st = r(x, cos, sin, None, None, torch.randn(2, D), torch.randn(2, D), budget=6)
    assert r.gate() == 0.0
    assert torch.allclose(y, x, atol=1e-5)
    assert st["iters_run"] == 6


def test_invalid_cell_rejected():
    lm = _setup()
    with pytest.raises(ValueError):
        ConditionedLatentReasoner(lm.reasoner, D, cell="transformer")


# ------------------------------------------------------------------------------------------- gradients
def _train_step(m, budget=None, seed=0):
    torch.manual_seed(seed)
    x = torch.randint(0, 300, (2, 14))
    out = m(x[:, :-1], targets=x[:, 1:], task_ids=torch.tensor([0, 1]), goal_ids=torch.tensor([1, 3]),
            budget=budget)
    loss = out["loss"] + (out["aux_loss"] if out["aux_loss"] is not None else 0.0)
    m.zero_grad(set_to_none=True)
    loss.backward()
    return out


def _gn(p):
    return 0.0 if p.grad is None else float(p.grad.abs().sum())


def test_gradients_reach_backbone_and_new_params():
    lm = _setup("act")
    m = KCINReasoningLM(lm).train()
    with torch.no_grad():                                         # move off the zero init so W_c/W_g are "used"
        m.reasoner.cond_c.weight.normal_(0, 0.02)
        m.reasoner.cond_g.weight.normal_(0, 0.02)
    _train_step(m, budget=8)
    bb = m.lm.backbone
    block0 = [p for p in bb.blocks[0].parameters() if p.requires_grad]
    assert block0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in block0)
    assert sum(_gn(p) for p in block0) > 0
    assert _gn(bb.tok_emb.weight) > 0
    assert sum(_gn(p) for p in m.reasoner.base.block.parameters()) > 0     # shared RLRE block F
    assert _gn(m.reasoner.base.beta) > 0 and _gn(m.reasoner.base.halt.weight) > 0
    assert _gn(m.reasoner.cond_c.weight) > 0 and _gn(m.reasoner.cond_g.weight) > 0
    assert _gn(m.goal_emb.weight) > 0


def test_extra_iteration_embeddings_are_trained_when_used():
    """Fixed mode always uses the full budget, so budget 8 > max_iters 4 must train the extra embeddings.
    (In ACT mode at init p_halt ~ 0.5, every token halts after 2 steps and later steps get zero ACT weight.)"""
    lm = _setup("fixed")
    m = KCINReasoningLM(lm).train()
    _train_step(m, budget=8)
    g = m.reasoner.extra_iter_emb.grad
    assert g is not None and float(g[:4].abs().sum()) > 0 and float(g[4:].abs().sum()) == 0   # rows 4..11 unused


def test_zero_init_projections_receive_gradient_once_gate_open():
    """Zero-init W_c / W_g must not be a dead end: with an open gate their gradient is non-zero at init."""
    lm = _setup("act")
    m = KCINReasoningLM(lm).train()
    _train_step(m)
    assert _gn(m.reasoner.cond_c.weight) > 0 and _gn(m.reasoner.cond_g.weight) > 0


def test_closed_gate_still_trains_beta_and_backbone():
    torch.manual_seed(0)
    lm = FriendLM(_cfg()).train()                                 # beta = 0: identity
    m = KCINReasoningLM(lm).train()
    _train_step(m)
    assert _gn(m.reasoner.base.beta) > 0
    assert sum(_gn(p) for p in m.lm.backbone.blocks[0].parameters()) > 0


# ------------------------------------------------------------------------------------------- halting / budgets
@pytest.mark.parametrize("budget", list(range(1, MAX_BUDGET + 1)))
def test_budget_and_halting(budget):
    lm = _setup("act")
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    x = torch.randn(2, 9, D)
    cos, sin = _rope(lm, 9)
    with torch.no_grad():
        y, st = r(x, cos, sin, None, None, torch.randn(2, D), torch.randn(2, D), budget=budget)
    assert st["iters_run"] == budget and st["stop_reason"] == "budget"
    H = st["halts"]
    assert H.shape == (budget, 2, 9)
    assert ((H > 0) & (H < 1)).all()
    assert ((st["iters"] >= 1) & (st["iters"] <= budget)).all()
    assert ((st["ponder"] >= st["iters"]) & (st["ponder"] <= st["iters"] + 1)).all()
    assert len(st["deltas"]) == budget and st["row_delta"].shape == (budget, 2)
    assert torch.isfinite(y).all()


def test_budget_beyond_rlre_max_uses_extra_embeddings():
    lm = _setup("fixed")
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    assert r.max_budget == MAX_BUDGET == 16
    assert r.extra_iter_emb is not None and r.extra_iter_emb.shape == (MAX_BUDGET - 4, D)
    assert torch.equal(r.iter_emb(4), r.extra_iter_emb[0]) and torch.equal(r.iter_emb(15), r.extra_iter_emb[11])
    x = torch.randn(1, 6, D)
    cos, sin = _rope(lm, 6)
    with torch.no_grad():
        y4, st4 = r(x, cos, sin, budget=4)
        y12, st12 = r(x, cos, sin, budget=12)
        y99, st99 = r(x, cos, sin, budget=99)                    # clamped to MAX_BUDGET
    assert st4["iters_run"] == 4 and st12["iters_run"] == 12 and st99["iters_run"] == MAX_BUDGET
    assert not torch.allclose(y4, y12)
    assert (st12["iters"] == 12).all()                            # fixed mode: every token uses the full budget


def test_fixed_mode_output_is_last_state():
    lm = _setup("fixed")
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    x = torch.randn(1, 5, D)
    cos, sin = _rope(lm, 5)
    with torch.no_grad():
        y3, _ = r(x, cos, sin, budget=3)
        y2, _ = r(x, cos, sin, budget=2)
        # one more manual step from y2 must give y3 (h_{t+1} = h_t + g (F(z_t) - z_t))
        z = y2 + r.iter_emb(2) + lm.reasoner.inject(x)
        z2, _ = lm.reasoner.block(z, cos, sin, None, None)
        manual = y2 + torch.tanh(lm.reasoner.beta) * (z2 - z)
    assert torch.allclose(y3, manual, atol=1e-6)


def test_small_max_budget_caps_iterations():
    lm = _setup("act")
    r = ConditionedLatentReasoner(lm.reasoner, D, max_budget=2)
    assert r.extra_iter_emb is None
    x = torch.randn(1, 4, D)
    cos, sin = _rope(lm, 4)
    with torch.no_grad():
        _, st = r.eval()(x, cos, sin, budget=10)
    assert st["iters_run"] == 2


def test_kcin_lm_budget_16_forward():
    lm = _setup("act")
    m = KCINReasoningLM(lm).eval()
    x = torch.randint(0, 300, (1, 10))
    with torch.no_grad():
        o = m(x, goal_ids=torch.tensor([0]), budget=16)
    assert o["reason"]["iters_run"] == 16 and o["logits"].shape == (1, 10, 300)
    assert torch.isfinite(o["logits"]).all() and float(o["ponder"]) <= 17


def test_early_stop_only_in_eval():
    lm = _setup("act", reason_min_iters=2)
    r = ConditionedLatentReasoner(lm.reasoner, D)
    x = torch.randn(1, 5, D)
    cos, sin = _rope(lm, 5)
    with torch.no_grad():
        _, st = r.eval()(x, cos, sin, budget=10, early_stop_tol=1e9)
        assert st["stop_reason"] == "converged" and st["converged"] and st["iters_run"] == 2   # min_iters respected
        _, st = r.train()(x, cos, sin, budget=10, early_stop_tol=1e9)
        assert st["stop_reason"] == "budget" and st["iters_run"] == 10


def test_nonfinite_guard_keeps_last_finite_state():
    lm = _setup("fixed")
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    x = torch.randn(1, 5, D)
    cos, sin = _rope(lm, 5)
    calls = {"n": 0}

    def mem_read(h):
        calls["n"] += 1
        return h * float("nan") if calls["n"] >= 3 else h

    with torch.no_grad():
        y, st = r(x, cos, sin, mem_read=mem_read, budget=8)
        y2, _ = r(x, cos, sin, budget=2)
        y0, st0 = r(x, cos, sin, mem_read=lambda h: h * float("nan"), budget=8)
    assert st["stop_reason"] == "nonfinite" and st["iters_run"] == 2
    assert torch.allclose(y, y2, atol=1e-6)
    assert st0["stop_reason"] == "nonfinite" and torch.equal(y0, x)          # first step non-finite: identity


def test_divergence_guard_stops_loop():
    lm = _setup("fixed")
    r = ConditionedLatentReasoner(lm.reasoner, D).eval()
    x = torch.randn(1, 5, D)
    cos, sin = _rope(lm, 5)
    with torch.no_grad():
        y, st = r(x, cos, sin, mem_read=lambda h: h * 10.0, budget=16, max_growth=50.0)
    assert st["stop_reason"] == "diverged" and st["iters_run"] < 16
    assert torch.isfinite(y).all()


# ------------------------------------------------------------------------------------------- misc
def test_causal_mean_and_causality():
    h = torch.randn(2, 6, 3)
    cm = causal_mean(h)
    for t in range(6):
        assert torch.allclose(cm[:, t], h[:, :t + 1].mean(1), atol=1e-6)
    lm = _setup("act")
    m = KCINReasoningLM(lm).eval()
    with torch.no_grad():                                         # make conditioning non-trivial
        m.reasoner.cond_c.weight.normal_(0, 0.05)
        m.reasoner.cond_g.weight.normal_(0, 0.05)
    x = torch.randint(0, 300, (1, 20))
    x2 = x.clone()
    x2[0, 12:] = (x2[0, 12:] + 7) % 300
    with torch.no_grad():
        a = m(x, goal_ids=torch.tensor([2]), budget=6)["logits"]
        b = m(x2, goal_ids=torch.tensor([2]), budget=6)["logits"]
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-5)
    assert not torch.allclose(a[0, 12:], b[0, 12:], atol=1e-3)


def test_goal_id_mapping():
    assert goal_id(None) == 0 and goal_id("nonexistent") == 0
    assert [goal_id(f) for f in LT.FAMILIES] == list(range(1, len(LT.FAMILIES) + 1))


def test_score_seqs_length_normalised():
    lm = _setup("act")
    m = KCINReasoningLM(lm).eval()
    seqs = [([5, 6, 7, 8, 9], [0, 0, 1, 1, 1]), ([5, 6, 7], [0, 0, 1])]
    with torch.no_grad():
        s, nll, n, o = score_seqs(m, seqs, [1, 1], 0, torch.device("cpu"))
    assert n.tolist() == [3.0, 1.0]
    assert torch.allclose(s, -nll / n)
    assert o["reason"] is not None


def test_save_load_roundtrip(tmp_path):
    lm = _setup("act")
    m = KCINReasoningLM(lm, cell="gru", max_budget=10).eval()
    with torch.no_grad():
        m.reasoner.cond_c.weight.normal_(0, 0.05)
        m.reasoner.cell_beta.fill_(0.3)
        m.goal_emb.weight.normal_(0, 0.1)
    x = torch.randint(0, 300, (1, 9))
    with torch.no_grad():
        ref = m(x, goal_ids=torch.tensor([3]), budget=7)["logits"]
    p = tmp_path / "kcin.pt"
    m.save(p)
    m2, extra = KCINReasoningLM.load(p)
    assert "kcin_reasoning" in extra and m2.cell == "gru" and m2.reasoner.max_budget == 10
    with torch.no_grad():
        out = m2.eval()(x, goal_ids=torch.tensor([3]), budget=7)["logits"]
    assert torch.allclose(out, ref, atol=1e-5)
