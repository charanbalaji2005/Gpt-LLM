"""Recurrent Latent Reasoning Engine: identity at init, ACT maths, causality, KV cache, gradients, loading."""
import pytest
import torch

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM


def _cfg(**kw):
    base = dict(vocab_size=300, n_layers=4, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=48,
                reason_iters=4)
    base.update(kw)
    return ModelConfig("t", **base)


def _open(m, beta=0.6):
    with torch.no_grad():
        m.reasoner.beta.fill_(beta)


def test_off_by_default():
    m = FriendLM(_cfg(reason_iters=0))
    assert m.reasoner is None and len(m.empty_cache()) == 4


def test_identity_at_init():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    x = torch.randint(0, 300, (2, 16))
    with torch.no_grad():
        with_r = m(x)["logits"]
        r, m.reasoner = m.reasoner, None
        without = m(x)["logits"]
        m.reasoner = r
    assert torch.allclose(with_r, without, atol=1e-5)


def test_act_weights_are_a_distribution():
    torch.manual_seed(0)
    m = FriendLM(_cfg(reason_iters=6, reason_min_iters=2))
    p = torch.rand(6, 3, 5)
    w, ponder, n = m.reasoner.act_weights(p)
    assert torch.allclose(w.sum(0), torch.ones(3, 5), atol=1e-6)
    assert (n >= 2).all() and (n <= 6).all()                       # min_iters respected, bounded
    assert (w[0] == 0).all()                                       # no output weight before min_iters
    assert ((ponder >= n) & (ponder <= n + 1)).all()


def test_causal_with_reasoning_open():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    _open(m)
    x = torch.randint(0, 300, (1, 20))
    x2 = x.clone()
    x2[0, 12:] = (x2[0, 12:] + 9) % 300
    with torch.no_grad():
        a, b = m(x)["logits"], m(x2)["logits"]
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-5)


@pytest.mark.parametrize("mode", ["act", "fixed"])
def test_kv_cache_matches_full_forward(mode):
    torch.manual_seed(0)
    m = FriendLM(_cfg(reason_mode=mode)).eval()
    _open(m)
    x = torch.randint(0, 300, (1, 20))
    with torch.no_grad():
        full = m(x)["logits"][0]
        o = m(x[:, :7], kv_cache=m.empty_cache(), start_pos=0)
        outs = [o["logits"][0]]
        for p in range(7, 20):
            o = m(x[:, p:p + 1], kv_cache=o["kv_cache"], start_pos=p)
            outs.append(o["logits"][0])
    assert torch.allclose(torch.cat(outs), full, atol=1e-4)


def test_gradients_and_ponder_cost():
    torch.manual_seed(0)
    m = FriendLM(_cfg())
    _open(m)
    x = torch.randint(0, 300, (2, 12))
    out = m(x, targets=x, loss_mask=torch.ones_like(x))
    assert out["aux_loss"] is not None and float(out["ponder"]) >= 1.0
    (out["loss"] + out["aux_loss"]).backward()
    for name in ("block.attn.wq.weight", "block.ffn.w1.weight", "halt.weight", "beta", "iter_emb", "inject.weight"):
        g = dict(m.reasoner.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name


def test_fixed_mode_has_no_ponder_loss():
    m = FriendLM(_cfg(reason_mode="fixed"))
    out = m(torch.randint(0, 300, (1, 8)), targets=torch.randint(0, 300, (1, 8)))
    assert out["aux_loss"] is None and float(out["ponder"]) == 4.0


def test_add_reasoner_to_trained_model(tmp_path):
    torch.manual_seed(0)
    base = FriendLM(_cfg(reason_iters=0)).eval()
    torch.save({"config": base.cfg.to_dict(), "model": base.state_dict(), "extra": {}}, tmp_path / "lm.pt")
    m, _ = FriendLM.load(tmp_path / "lm.pt", overrides={"reason_iters": 3})
    assert m.reasoner is not None
    x = torch.randint(0, 300, (1, 10))
    with torch.no_grad():
        assert torch.allclose(m.eval()(x)["logits"], base(x)["logits"], atol=1e-5)


def test_generation_reports_depth():
    from krishna.inference.generate import GenConfig, generate
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    _open(m)
    new, stats = generate(m, [1, 2, 3], {0}, GenConfig(max_new_tokens=5, temperature=0, min_new_tokens=5))
    assert len(new) == 5 and 1 <= stats["reason_depth"] <= 5


def test_reasoning_with_memory_and_grad_checkpointing():
    torch.manual_seed(0)
    m = FriendLM(_cfg())
    _open(m)
    with torch.no_grad():
        m.memory.alpha.fill_(0.4)
    st = (torch.randn(2, 48), torch.randn(2, 48))
    x = torch.randint(0, 300, (2, 12))
    ref = m(x, targets=x, mem_state=st)["loss"]
    m.backbone.grad_checkpointing = True
    m.train()
    ck = m(x, targets=x, mem_state=st)["loss"]
    assert torch.allclose(ref, ck, atol=1e-5)
