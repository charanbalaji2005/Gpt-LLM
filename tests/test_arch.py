"""Architecture variants: MHA/MQA/GQA, sliding window (+cache trimming), MLA (compressed KV), MoE, MTP."""
import pytest
import torch

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM


def _cfg(**kw):
    base = dict(vocab_size=200, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=32,
                use_lstm_memory=False)
    base.update(kw)
    return ModelConfig("t", **base)


VARIANTS = {
    "mha": dict(n_kv_heads=4), "mqa": dict(n_kv_heads=1), "gqa": dict(n_kv_heads=2),
    "window": dict(sliding_window=5), "local_global": dict(sliding_window=5, global_every=2, n_layers=4),
    "mla": dict(attn_type="mla", kv_latent_dim=16), "mla_window": dict(attn_type="mla", sliding_window=6),
    "moe": dict(ffn_type="moe", moe_experts=4, moe_topk=2, moe_every=1), "geglu": dict(glu="geglu"),
    "mtp": dict(mtp_depth=4), "rope_scaled": dict(rope_scaling=4.0),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_causal_and_kv_cache(name):
    torch.manual_seed(0)
    m = FriendLM(_cfg(**VARIANTS[name])).eval()
    x = torch.randint(0, 200, (2, 24))
    with torch.no_grad():
        full = m(x)["logits"]
        x2 = x.clone()
        x2[:, 15:] = (x2[:, 15:] + 7) % 200
        assert torch.allclose(full[:, :15], m(x2)["logits"][:, :15], atol=1e-5)          # causal
        o = m(x[:, :9], kv_cache=m.empty_cache(), start_pos=0)
        outs = [o["logits"]]
        for p in range(9, 24):
            o = m(x[:, p:p + 1], kv_cache=o["kv_cache"], start_pos=p)
            outs.append(o["logits"])
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)                           # cache == full forward


def test_mha_mqa_parameter_counts():
    n = {k: FriendLM(_cfg(**VARIANTS[k])).num_params() for k in ("mha", "gqa", "mqa")}
    assert n["mha"] > n["gqa"] > n["mqa"]


def test_sliding_window_limits_receptive_field():
    torch.manual_seed(0)
    m = FriendLM(_cfg(n_layers=1, sliding_window=4)).eval()
    x = torch.randint(0, 200, (1, 16))
    x2 = x.clone()
    x2[0, 0] = (x2[0, 0] + 1) % 200
    with torch.no_grad():
        a, b = m(x)["logits"], m(x2)["logits"]
    assert torch.allclose(a[0, 4:], b[0, 4:], atol=1e-6) and not torch.allclose(a[0, :4], b[0, :4])


def test_window_cache_is_trimmed_and_mla_cache_is_compressed():
    torch.manual_seed(0)
    m = FriendLM(_cfg(sliding_window=5)).eval()
    with torch.no_grad():
        o = m(torch.randint(0, 200, (1, 20)), kv_cache=m.empty_cache(), start_pos=0)
    assert o["kv_cache"][0][0].shape[2] == 5 and o["kv_cache"][0][2] == 15                 # last 5 keys, offset 15
    g = FriendLM(_cfg(n_kv_heads=4)).eval()
    la = FriendLM(_cfg(attn_type="mla", kv_latent_dim=16)).eval()
    with torch.no_grad():
        cg = g(torch.randint(0, 200, (1, 10)), kv_cache=g.empty_cache())["kv_cache"][0]
        cl = la(torch.randint(0, 200, (1, 10)), kv_cache=la.empty_cache())["kv_cache"][0]
    assert cl[0].numel() * 4 <= cg[0].numel() + cg[1].numel()                            # >= 4x smaller per layer


def test_moe_sparse_routing_losses_and_monitoring():
    torch.manual_seed(0)
    m = FriendLM(_cfg(ffn_type="moe", moe_experts=4, moe_topk=1, moe_every=1, moe_capacity_factor=0.5))
    x = torch.randint(0, 200, (4, 16))
    out = m(x, targets=x)
    assert out["aux_loss"] is not None and "moe" in out
    mo = out["moe"]
    assert all(abs(sum(u) - 1.0) < 1e-5 for u in mo["utilisation"])                      # every routed slot counted
    assert max(mo["dropped_frac"]) > 0                                                   # capacity enforced in training
    (out["loss"] + out["aux_loss"]).backward()
    assert m.backbone.blocks[0].ffn.router.weight.grad.abs().sum() > 0
    ffn = m.backbone.blocks[0].ffn
    with torch.no_grad():                                                                # force collapse -> detected
        ffn.router.weight.zero_()
        ffn.router.weight[0] += 10.0
    m.eval()
    with torch.no_grad():
        m(x)
    assert ffn.last_aux["collapsed"] and ffn.last_aux["dropped_frac"] == 0               # no capacity at inference


def test_moe_total_vs_active_parameters():
    from krishna.model.analysis import report
    r = report(_cfg(ffn_type="moe", moe_experts=8, moe_topk=2, moe_every=1))
    assert r["active_params"] < r["total_params"]
    d = report(_cfg())
    assert d["active_params"] == d["total_params"]


def test_mtp_no_future_leak_and_label_alignment():
    torch.manual_seed(0)
    m = FriendLM(_cfg(mtp_depth=3)).eval()
    x = torch.randint(0, 200, (1, 20))
    with torch.no_grad():
        a = m(x, return_hidden=True)["mtp_logits"]
        x2 = x.clone()
        x2[0, 12:] = (x2[0, 12:] + 3) % 200
        b = m(x2, return_hidden=True)["mtp_logits"]
    for la, lb in zip(a, b):
        assert torch.allclose(la[0, :12], lb[0, :12], atol=1e-5)                          # heads read only h_<=t
    tgt = torch.randint(0, 200, (1, 20))
    with torch.no_grad():
        out = m(x, targets=tgt)
        lg = out["mtp_logits"][1]                                                         # head j=2
        manual = torch.nn.functional.cross_entropy(lg[0, :-2], tgt[0, 2:])
    assert abs(out["mtp_losses"][1] - float(manual)) < 1e-4


def test_mtp_and_moe_default_off_keep_baseline_identical():
    torch.manual_seed(0)
    a = FriendLM(_cfg())
    assert len(a.mtp_heads) == 0 and all(type(b.ffn).__name__ == "SwiGLU" for b in a.backbone.blocks)
    assert a(torch.randint(0, 200, (1, 8)), targets=torch.randint(0, 200, (1, 8)))["aux_loss"] is None


@pytest.mark.parametrize("every", [1, 2])
def test_ssm_pure_and_hybrid(every):
    torch.manual_seed(0)
    m = FriendLM(_cfg(ssm_every=every, n_layers=2)).eval()
    assert sum(type(b.attn).__name__ == "SelectiveSSM" for b in m.backbone.blocks) == (2 if every == 1 else 1)
    x = torch.randint(0, 200, (2, 20))
    with torch.no_grad():
        full = m(x)["logits"]
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 5) % 200
        assert torch.allclose(full[:, :12], m(x2)["logits"][:, :12], atol=1e-5)          # causal
        o = m(x[:, :7], kv_cache=m.empty_cache(), start_pos=0)
        outs = [o["logits"]]
        for p in range(7, 20):
            o = m(x[:, p:p + 1], kv_cache=o["kv_cache"], start_pos=p)
            outs.append(o["logits"])
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)                           # recurrent state == scan
    loss = m.train()(x, targets=x)["loss"]
    loss.backward()
    ssm = next(b.attn for b in m.backbone.blocks if type(b.attn).__name__ == "SelectiveSSM")
    assert ssm.A_log.grad is not None and ssm.A_log.grad.abs().sum() > 0
