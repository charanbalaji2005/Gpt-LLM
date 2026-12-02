"""Optimisers, EMA, calibration metrics, quantisation and export."""
import importlib.util

import pytest
import torch

from krishna.config import ModelConfig, TrainConfig
from krishna.model.friendlm import FriendLM


def _m(**kw):
    torch.manual_seed(0)
    base = dict(vocab_size=128, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, use_lstm_memory=False)
    base.update(kw)
    return FriendLM(ModelConfig("t", **base))


class _DS(torch.utils.data.Dataset):
    def __init__(self, n=64, T=16):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randint(0, 128, (n, T + 1), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        return {"input_ids": x[:-1], "targets": x[1:], "loss_mask": torch.ones(16), "task_id": -1}


@pytest.mark.parametrize("opt", ["adamw", "lion", "adafactor", "sgd"])
def test_optimisers_reduce_loss(opt, tmp_path, monkeypatch):
    import krishna.tracking as tr
    from krishna.training.trainer import Trainer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    m = _m()
    lr = {"adamw": 3e-3, "lion": 3e-4, "adafactor": 1e-2, "sgd": 5e-2}[opt]
    tc = TrainConfig(batch_size=8, grad_accum=1, lr=lr, min_lr=lr, warmup_steps=1, max_steps=40, eval_every=1000,
                     save_every=1000, extra={"optimizer": opt, "layer_decay": 0.9, "ema": 0.9})
    ds = _DS()
    x = ds.x[:8]
    with torch.no_grad():
        before = float(m(x[:, :-1], targets=x[:, 1:])["loss"])
    trn = Trainer(m, tc, "t", torch.device("cpu"), out_dir=tmp_path / "ck")
    trn.fit(ds, None, log=lambda *a: None)
    with torch.no_grad():
        after = float(m(x[:, :-1], targets=x[:, 1:])["loss"])
    assert after < before and trn.ema is not None
    assert {round(g["lr_scale"], 4) for g in trn.opt.param_groups} != {1.0}            # layer-wise LR decay active


def test_layer_decay_orders_learning_rates():
    from krishna.training.optim import param_groups
    gs = param_groups(_m(), 0.1, layer_decay=0.5)
    scales = sorted({g["lr_scale"] for g in gs})
    assert scales[0] < scales[-1] == 1.0


def test_calibration_metrics():
    from krishna.evaluation.calibration import brier, ece, selective
    assert ece([0.9] * 10, [True] * 9 + [False]) < 1e-9                                  # 90% conf, 90% right
    assert ece([0.99] * 10, [True] * 5 + [False] * 5) > 0.4                              # overconfident
    assert brier([1.0, 0.0], [True, False]) == 0.0
    s = selective([0.2, 0.6, 0.95], [False, True, True], thresholds=(0.0, 0.5, 0.9))
    assert s[0]["coverage"] == 1.0 and s[1]["accuracy"] == 1.0 and s[2]["coverage"] == pytest.approx(1 / 3, abs=1e-3)


@pytest.mark.parametrize("bits", [8, 4])
def test_quantisation_quality_and_size(bits):
    from krishna.model.quantize import QuantLinear, compare, quantize_model
    m = _m().eval()
    q = quantize_model(m, bits=bits, group=32)
    assert any(isinstance(x, QuantLinear) for x in q.modules())
    x = torch.randint(0, 128, (4, 17))
    r = compare(m, q, [x])
    assert r["bytes_quant"] < r["bytes_ref"]
    assert r["top1_agreement"] > (0.95 if bits == 8 else 0.7) and r["kl_nats"] < (0.01 if bits == 8 else 0.2)


def test_int4_really_packs_two_weights_per_byte():
    from krishna.model.quantize import QuantLinear
    lin = torch.nn.Linear(64, 32)
    q8, q4 = QuantLinear(lin, 8, 64), QuantLinear(lin, 4, 64)
    assert q4.qweight.numel() * 2 == q8.qweight.numel() and q4.qweight.dtype == torch.uint8
    assert (q8.dequant() - lin.weight).abs().max() < 0.01


def test_dynamic_int8_runs():
    from krishna.model.quantize import dynamic_int8
    q = dynamic_int8(_m())
    assert q(torch.randint(0, 128, (1, 8)))["logits"].shape == (1, 8, 128)


def test_torchscript_and_gguf_export(tmp_path):
    from krishna.model.export import export_gguf, export_torchscript, read_gguf_header, write_manifest
    m = _m().eval()
    ts = torch.jit.load(str(export_torchscript(m, tmp_path / "m.pt", seq=8)))
    x = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        assert torch.allclose(ts(x), m(x)["logits"], atol=1e-5)
    g = export_gguf(m, tmp_path / "m.gguf")
    h = read_gguf_header(g)
    unique = len({v.data_ptr() for v in m.state_dict().values() if v.dim() > 0})
    assert h["magic"] == b"GGUF" and h["version"] == 3 and h["tensors"] == unique
    man = write_manifest(tmp_path, m, [g], "fp", {"gguf": "custom arch"})
    assert "sha256" in man.read_text()


@pytest.mark.skipif(importlib.util.find_spec("onnx") is None, reason="onnx not installed")
def test_onnx_export(tmp_path):
    from krishna.model.export import export_onnx
    assert export_onnx(_m(), tmp_path / "m.onnx").exists()
