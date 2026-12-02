"""Recurrent conversational memory (attention-pooled write, LSTM/GRU, gated cross-attention read)."""
import pytest
import torch

from krishna.config import ModelConfig
from krishna.model.friendlm import FriendLM, LSTMMemory, RecurrentMemory


def _cfg(**kw):
    base = dict(vocab_size=300, n_layers=4, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=48)
    base.update(kw)
    return ModelConfig("t", **base)


def _state(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(1, model.cfg.lstm_hidden, generator=g)
    return h, torch.randn(1, model.cfg.lstm_hidden, generator=g)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_memory_is_identity_at_init(cell):
    torch.manual_seed(0)
    m = FriendLM(_cfg(memory_cell=cell)).eval()
    assert isinstance(m.memory, RecurrentMemory)
    x = torch.randint(0, 300, (1, 20))
    with torch.no_grad():
        a = m(x)["logits"]
        b = m(x, mem_state=_state(m))["logits"]
    assert torch.equal(a, b)          # an untrained memory cannot damage the language model


def test_memory_changes_output_once_open_and_gradients_reach_write_path():
    torch.manual_seed(0)
    m = FriendLM(_cfg())
    with torch.no_grad():
        m.memory.alpha.fill_(0.5)
    x = torch.randint(0, 300, (1, 16))
    st = m.memory.init_state(1, "cpu")
    out = m(x, return_hidden=True)
    st = m.memory.update(out["hidden"], torch.ones_like(x, dtype=torch.bool), st)    # write turn 1
    y = m(x, targets=x, loss_mask=torch.ones_like(x), mem_state=st)                  # read in turn 2
    y["loss"].backward()
    for name in ("pool_query", "pool_key.weight", "cell.weight_ih", "to_slots.weight", "wq.weight", "alpha"):
        g = dict(m.memory.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    with torch.no_grad():
        assert not torch.allclose(m(x)["logits"], m(x, mem_state=st)["logits"])


def test_write_ignores_masked_tokens():
    torch.manual_seed(0)
    mem = RecurrentMemory(64, 48)
    h = torch.randn(1, 10, 64)
    mask = torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool)
    h2 = h.clone()
    h2[0, 6:] += 100.0                                  # garbage in padding positions
    s0 = mem.init_state(1, "cpu")
    a, b = mem.update(h, mask, s0), mem.update(h2, mask, s0)
    assert torch.allclose(a[0], b[0], atol=1e-6)


def test_kv_cache_matches_full_forward_with_memory():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    with torch.no_grad():
        m.memory.alpha.fill_(0.7)
    st = _state(m)
    x = torch.randint(0, 300, (1, 24))
    with torch.no_grad():
        full = m(x, mem_state=st)["logits"][0]
        cache = [(None, None)] * m.cfg.n_layers
        o = m(x[:, :8], mem_state=st, kv_cache=cache, start_pos=0)
        outs = [o["logits"][0]]
        for p in range(8, 24):
            o = m(x[:, p:p + 1], mem_state=st, kv_cache=o["kv_cache"], start_pos=p)
            outs.append(o["logits"][0])
    assert torch.allclose(torch.cat(outs), full, atol=1e-4)


def test_memory_stays_causal():
    torch.manual_seed(0)
    m = FriendLM(_cfg()).eval()
    with torch.no_grad():
        m.memory.alpha.fill_(0.7)
    st = _state(m)
    x = torch.randint(0, 300, (1, 20))
    x2 = x.clone()
    x2[0, 12:] = (x2[0, 12:] + 5) % 300
    with torch.no_grad():
        a, b = m(x, mem_state=st)["logits"], m(x2, mem_state=st)["logits"]
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-5)


def test_legacy_checkpoint_loads_with_old_memory(tmp_path):
    cfg = _cfg(memory_type="gated_add")
    m = FriendLM(cfg)
    assert isinstance(m.memory, LSTMMemory)
    conf = cfg.to_dict()
    for k in ("memory_type", "memory_cell", "memory_slots"):      # a config saved before the change
        conf.pop(k)
    torch.save({"config": conf, "model": m.state_dict(), "extra": {}}, tmp_path / "old.pt")
    loaded, _ = FriendLM.load(tmp_path / "old.pt")
    assert isinstance(loaded.memory, LSTMMemory)
    x = torch.randint(0, 300, (1, 10))
    with torch.no_grad():
        assert torch.allclose(loaded(x)["logits"], m(x)["logits"])


def test_grad_checkpointing_path_applies_memory():
    torch.manual_seed(0)
    m = FriendLM(_cfg())
    with torch.no_grad():
        m.memory.alpha.fill_(0.5)
    st = _state(m)
    x = torch.randint(0, 300, (2, 12))
    st2 = (st[0].expand(2, -1), st[1].expand(2, -1))
    ref = m(x, targets=x, loss_mask=torch.ones_like(x), mem_state=st2)["loss"]
    m.backbone.grad_checkpointing = True
    m.train()
    ck = m(x, targets=x, loss_mask=torch.ones_like(x), mem_state=st2)["loss"]
    assert torch.allclose(ref, ck, atol=1e-5)
