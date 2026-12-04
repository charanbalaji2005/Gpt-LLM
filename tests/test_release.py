"""Tests for krishna.release (weights.py, checkpoint.py, runtime.py). CPU only, tiny models, < 1 minute.

  pytest -q -p no:cacheprovider tests/test_release.py

Bugs found in the source are kept as xfail(strict=True) tests so they flip to XPASS (and fail) once fixed.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from krishna.config import TOKENIZER_PATH, ModelConfig
from krishna.model.friendlm import FriendLM
from krishna.release import checkpoint as ck
from krishna.release import weights as W
from krishna.release.weights import WeightsError, export_safetensors, load_safetensors

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 256


# ---------------------------------------------------------------- helpers
def tiny_cfg(vocab: int = VOCAB, **kw) -> ModelConfig:
    base = dict(vocab_size=vocab, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=64, lstm_hidden=32)
    base.update(kw)
    return ModelConfig("t", **base)


def tiny_model(seed: int = 0, **kw) -> FriendLM:
    torch.manual_seed(seed)
    m = FriendLM(tiny_cfg(**kw))
    # make every parameter non-trivial (several params are zero / identity at init, e.g. memory gate alpha)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return m.eval()


def sample_input(vocab: int = VOCAB, n: int = 12) -> torch.Tensor:
    g = torch.Generator().manual_seed(123)
    return torch.randint(0, vocab, (2, n), generator=g)


@torch.no_grad()
def logits_of(m, x):
    return m.eval()(x)["logits"]


def assert_same_weights(a: FriendLM, b: FriendLM):
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert sa[k].dtype == sb[k].dtype, k
        assert torch.equal(sa[k], sb[k]), f"tensor {k} differs"


def rewrite_safetensors(path: Path, mutate_tensors=None, mutate_meta=None, fix_integrity: bool = True):
    """Rewrite a weights file with changed tensors/metadata; optionally re-record its hash in the integrity json
    (so the check under test is not masked by the integrity check)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    with safe_open(str(path), framework="pt") as h:
        meta = dict(h.metadata() or {})
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    if mutate_tensors:
        tensors = mutate_tensors(tensors)
    if mutate_meta:
        meta = mutate_meta(meta)
    save_file(tensors, str(path), metadata=meta)
    if fix_integrity:
        ip = path.parent / f"{path.name[:-len('.safetensors')].split('-0')[0]}.integrity.json"
        rec = json.loads(ip.read_text(encoding="utf-8"))
        rec["files"][path.name] = {"sha256": W.sha256_file(path), "bytes": path.stat().st_size}
        ip.write_text(json.dumps(rec), encoding="utf-8")


# ================================================================ 1. weights round trip
@pytest.mark.parametrize("target", ["dir", "file"])
def test_export_load_roundtrip_bit_identical(tmp_path, target):
    m = tiny_model()
    dest = tmp_path / "w" if target == "dir" else tmp_path / "w" / "model.safetensors"
    summary = export_safetensors(m, dest, metadata={"note": "x"}, tokenizer_fp="abc123")
    assert summary["sharded"] is False
    assert summary["tied"] == {"backbone.lm_head.weight": "backbone.tok_emb.weight"}
    out = tmp_path / "w"
    assert (out / "model.safetensors").is_file() and (out / "model.integrity.json").is_file()
    # tied tensor stored once
    from safetensors import safe_open
    with safe_open(str(out / "model.safetensors"), framework="pt") as h:
        keys = set(h.keys())
        meta = h.metadata()
    assert "backbone.lm_head.weight" not in keys and "backbone.tok_emb.weight" in keys
    assert meta["friendlm_format"] == W.FORMAT and meta["arch_version"] == W.ARCH_VERSION
    assert meta["config_hash"] == W.config_hash(m.cfg)

    m2, info = load_safetensors(dest, tokenizer_fp="abc123")           # config read from metadata
    assert info["warnings"] == [] and info["user_metadata"] == {"note": "x"} and info["tokenizer_fp"] == "abc123"
    assert m2.cfg == m.cfg
    assert_same_weights(m, m2)
    assert m2.backbone.lm_head.weight is m2.backbone.tok_emb.weight       # tie restored (shared storage)
    x = sample_input()
    assert torch.equal(logits_of(m, x), logits_of(m2, x))

    m3, _ = load_safetensors(out, cfg=m.cfg)                             # explicit cfg
    assert torch.equal(logits_of(m, x), logits_of(m3, x))


def test_roundtrip_with_optional_modules(tmp_path):
    """mtp heads + latent reasoner + gated_add memory also round-trip exactly."""
    m = tiny_model(mtp_depth=2, reason_iters=2, memory_type="gated_add")
    export_safetensors(m, tmp_path)
    m2, _ = load_safetensors(tmp_path)
    assert_same_weights(m, m2)
    x = sample_input()
    assert torch.equal(logits_of(m, x), logits_of(m2, x))


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_half_precision_export(tmp_path, dtype):
    m = tiny_model()
    export_safetensors(m, tmp_path, dtype=dtype)
    m2, info = load_safetensors(tmp_path)
    assert info["dtype"] == dtype
    for k, v in m.state_dict().items():
        assert torch.equal(m2.state_dict()[k], v.to(W.DTYPES[dtype]).float()), k
    m3, _ = load_safetensors(tmp_path, dtype=dtype)
    assert next(m3.parameters()).dtype == W.DTYPES[dtype]


def test_export_rejects_bad_args(tmp_path):
    m = tiny_model()
    with pytest.raises(ValueError):
        export_safetensors(m, tmp_path, dtype="int8")
    with pytest.raises(ValueError):
        export_safetensors(m, tmp_path, module_status={"memory": "maybe"})
    with torch.no_grad():
        m.backbone.norm.weight[0] = 1e6                                   # overflows fp16
    with pytest.raises(WeightsError):
        export_safetensors(m, tmp_path, dtype="fp16")


def test_weights_report_and_validate(tmp_path):
    m = tiny_model()
    export_safetensors(m, tmp_path, module_status={"memory": "untrained"})
    rep = W.weights_report(tmp_path)
    assert rep["problems"] == [] and rep["format"] == W.FORMAT and rep["sharded"] is False
    assert rep["params"] == sum(p.numel() for p in m.parameters())   # tied weight counted once
    inv = {g["group"]: g for g in rep["inventory"]}
    assert inv["memory"]["trained"] is False and inv["attention"]["trained"] == "unknown"
    res = W.validate_model(tmp_path)
    assert res["ok"], res


# ================================================================ 2. strict loading rejects bad input
@pytest.fixture()
def exported(tmp_path):
    m = tiny_model()
    export_safetensors(m, tmp_path, tokenizer_fp="tokA")
    return m, tmp_path, tmp_path / "model.safetensors"


def _problems(path, **kw) -> str:
    with pytest.raises(WeightsError) as e:
        load_safetensors(path, **kw)
    return "\n".join(e.value.problems)


def test_tampered_bytes_fail_integrity(exported):
    _, d, f = exported
    data = bytearray(f.read_bytes())
    data[-5] ^= 0xFF                                                      # flip a byte in the tensor data
    f.write_bytes(bytes(data))
    assert "sha256/size mismatch" in _problems(d)
    load_safetensors(d, verify_hashes=False)                             # explicit opt-out still loads


def test_truncated_file_rejected(exported):
    _, d, f = exported
    f.write_bytes(f.read_bytes()[:-100])
    assert "mismatch" in _problems(d)
    p = _problems(d, verify_hashes=False)
    assert "corrupted" in p or "cannot read" in p


def test_missing_integrity_json_is_only_a_warning(exported):
    m, d, _ = exported
    (d / "model.integrity.json").unlink()
    m2, info = load_safetensors(d)
    assert any("not verified" in w for w in info["warnings"])
    assert_same_weights(m, m2)


def test_missing_tensor_rejected(exported):
    _, d, f = exported
    rewrite_safetensors(f, mutate_tensors=lambda t: {k: v for k, v in t.items() if k != "backbone.norm.weight"})
    assert "missing 1 tensors" in _problems(d)


def test_allow_missing_initialises_listed_prefix_only(exported):
    _, d, f = exported
    mem = [k for k in tiny_model().state_dict() if k.startswith("memory.")]
    rewrite_safetensors(f, mutate_tensors=lambda t: {k: v for k, v in t.items() if not k.startswith("memory.")})
    assert "missing" in _problems(d)
    _, info = load_safetensors(d, allow_missing=("memory.",))
    assert sorted(info["initialised"]) == sorted(mem)


def test_wrong_shape_rejected(exported):
    _, d, f = exported

    def shrink(t):
        t["backbone.norm.weight"] = t["backbone.norm.weight"][:-1].clone()
        return t
    rewrite_safetensors(f, mutate_tensors=shrink)
    assert "shape mismatch backbone.norm.weight" in _problems(d, cfg=tiny_cfg())
    assert "shape mismatch backbone.norm.weight" in _problems(d)


def test_unexpected_tensor_strict_vs_lenient(exported):
    m, d, f = exported

    def add(t):
        t["extra.weight"] = torch.zeros(3)
        return t
    rewrite_safetensors(f, mutate_tensors=add)
    assert "unexpected 1 tensors" in _problems(d)
    m2, info = load_safetensors(d, strict=False)
    assert any("unexpected" in w for w in info["warnings"])
    assert_same_weights(m, m2)


def test_wrong_dtype_vs_declared_rejected(exported):
    _, d, f = exported

    def half(t):
        t["backbone.norm.weight"] = t["backbone.norm.weight"].half()
        return t
    rewrite_safetensors(f, mutate_tensors=half)
    assert "declares fp32" in _problems(d)


def test_nonfinite_rejected(exported):
    _, d, f = exported

    def nan(t):
        t["backbone.norm.weight"][0] = float("nan")
        return t
    rewrite_safetensors(f, mutate_tensors=nan)
    assert "non-finite" in _problems(d)


def test_arch_version_mismatch_rejected(exported):
    _, d, f = exported
    rewrite_safetensors(f, mutate_meta=lambda m: {**m, "arch_version": "friendlm-0"})
    assert "arch_version friendlm-0" in _problems(d)


def test_config_mismatch_rejected(exported):
    _, d, _ = exported
    assert "architecture mismatch" in _problems(d, cfg=tiny_cfg(n_layers=3))


def test_tokenizer_fingerprint_mismatch_rejected(exported):
    _, d, _ = exported
    assert "tokenizer mismatch" in _problems(d, tokenizer_fp="tokB")
    load_safetensors(d, tokenizer_fp="tokA")


def test_unknown_declared_dtype_rejected(exported):
    _, d, f = exported
    rewrite_safetensors(f, mutate_meta=lambda m: {**m, "dtype": "fp8"})
    assert "unknown declared dtype" in _problems(d)


@pytest.mark.xfail(strict=True, reason="BUG/GAP: load_safetensors never checks the friendlm_format metadata key "
                                       "(weights.py:409-550); a file declaring an unknown format version loads")
def test_unknown_format_version_rejected(exported):
    _, d, f = exported
    rewrite_safetensors(f, mutate_meta=lambda m: {**m, "friendlm_format": "friendlm-weights/999"})
    with pytest.raises(WeightsError):
        load_safetensors(d)


@pytest.mark.xfail(strict=True, reason="BUG: load_safetensors accepts a header whose config metadata says one "
                                       "architecture while config_hash says another (config_hash metadata is "
                                       "never compared to the stored config, weights.py:446-460)")
def test_inconsistent_config_hash_metadata_rejected(exported):
    _, d, f = exported
    rewrite_safetensors(f, mutate_meta=lambda m: {**m, "config_hash": "0" * 16})
    with pytest.raises(WeightsError):
        load_safetensors(d)


def test_all_problems_reported_together(exported):
    _, d, f = exported

    def two(t):
        t.pop("backbone.norm.weight")
        t["backbone.tok_emb.weight"] = t["backbone.tok_emb.weight"][:, :-1].clone()
        return t
    rewrite_safetensors(f, mutate_tensors=two)
    p = _problems(d)
    assert "missing 1 tensors" in p and "shape mismatch backbone.tok_emb.weight" in p


# ================================================================ 3. sharded export
def test_sharded_roundtrip_bit_identical(tmp_path):
    m = tiny_model()
    s = export_safetensors(m, tmp_path, shard_size_mb=0.03)
    assert s["sharded"] and len(s["files"]) > 1
    assert (tmp_path / W.INDEX_NAME).is_file() and not (tmp_path / "model.safetensors").exists()
    idx = json.loads((tmp_path / W.INDEX_NAME).read_text(encoding="utf-8"))
    assert set(idx["weight_map"].values()) == set(s["files"])
    m2, info = load_safetensors(tmp_path)
    assert len(info["files"]) == len(s["files"])
    assert_same_weights(m, m2)
    assert m2.backbone.lm_head.weight is m2.backbone.tok_emb.weight
    x = sample_input()
    assert torch.equal(logits_of(m, x), logits_of(m2, x))
    m3, _ = load_safetensors(tmp_path / W.INDEX_NAME)                   # index path accepted too
    assert torch.equal(logits_of(m, x), logits_of(m3, x))


def test_sharded_tamper_and_missing_shard(tmp_path):
    m = tiny_model()
    s = export_safetensors(m, tmp_path, shard_size_mb=0.03)
    names = sorted(s["files"])
    f = tmp_path / names[1]
    data = bytearray(f.read_bytes())
    data[-3] ^= 0x01
    f.write_bytes(bytes(data))
    assert "sha256/size mismatch" in _problems(tmp_path)
    f.unlink()
    p = _problems(tmp_path, verify_hashes=False)
    assert "missing weights file" in p


def test_reexport_cleans_stale_files(tmp_path):
    m = tiny_model()
    export_safetensors(m, tmp_path, shard_size_mb=0.03)
    export_safetensors(m, tmp_path)                                       # sharded -> single
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.integrity.json", "model.safetensors"]
    s = export_safetensors(m, tmp_path, shard_size_mb=0.03)               # single -> sharded
    assert not (tmp_path / "model.safetensors").exists()
    assert sorted(p.name for p in tmp_path.glob("*.safetensors")) == sorted(s["files"])
    m2, _ = load_safetensors(tmp_path)
    assert_same_weights(m, m2)


# ================================================================ 4. training checkpoints
def _batch():
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, VOCAB, (2, 16), generator=g)
    return x[:, :-1], x[:, 1:]


def _train_step(m, opt, sched):
    m.train()
    x, y = _batch()
    out = m(x, targets=y)
    opt.zero_grad(set_to_none=True)
    out["loss"].backward()
    opt.step()
    sched.step()


def _make_opt(m):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    return opt, sched


def test_checkpoint_resume_is_bitwise_identical(tmp_path):
    """Save after 2 steps; an uninterrupted 3rd step == restoring into a fresh model/optimizer + 3rd step.
    dropout > 0 makes the 3rd step depend on the restored torch RNG state."""
    m = tiny_model(dropout=0.1)
    opt, sched = _make_opt(m)
    _train_step(m, opt, sched)
    _train_step(m, opt, sched)
    random.seed(11)
    np.random.seed(11)
    d = ck.save_training_checkpoint(tmp_path, m, opt, sched, step=2, tokens_consumed=60,
                                    val_metrics={"val_loss": 3.0}, train_config={"lr": 1e-2})
    assert d.name == "step-000000002" and (d / ck.COMPLETE).is_file()
    assert {p.name for p in d.iterdir()} >= {"model.safetensors", "model.integrity.json", "optimizer.pt",
                                              "scheduler.pt", "trainer_state.json", "COMPLETE"}
    assert not (d / "scaler.pt").exists()
    after_save = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    _train_step(m, opt, sched)                                            # reference: uninterrupted step 3
    ref = {k: v.clone() for k, v in m.state_dict().items()}
    ref_lr = sched.get_last_lr()

    m2 = tiny_model(seed=99, dropout=0.1)                                # different weights
    opt2, sched2 = _make_opt(m2)
    torch.manual_seed(12345)                                              # different RNG
    random.seed(0)
    np.random.seed(0)
    res = ck.load_training_checkpoint(tmp_path, m2, opt2, sched2)        # root -> latest complete version
    assert res["path"] == d and res["state"]["global_step"] == 2 and res["state"]["tokens_consumed"] == 60
    assert res["notes"] == [] and m2.training
    assert m2.backbone.lm_head.weight is m2.backbone.tok_emb.weight
    assert opt2.state_dict()["state"][0]["step"] == 2
    assert torch.equal(torch.get_rng_state(), after_save[0]) and random.getstate() == after_save[1]
    assert np.array_equal(np.random.get_state()[1], after_save[2])
    _train_step(m2, opt2, sched2)                                         # resumed step 3
    for k, v in m2.state_dict().items():
        assert torch.equal(v, ref[k]), f"{k} differs after resume"
    assert sched2.get_last_lr() == ref_lr


def test_checkpoint_load_without_model_builds_from_config(tmp_path):
    m = tiny_model()
    opt, sched = _make_opt(m)
    _train_step(m, opt, sched)
    d = ck.save_training_checkpoint(tmp_path, m, opt, step=1)
    res = ck.load_training_checkpoint(d, restore_rng_state=False)
    assert_same_weights(m, res["model"])
    assert res["state"]["has"] == {"optimizer": True, "scheduler": False, "scaler": False}
    with pytest.raises(FileNotFoundError):                                # scheduler state was not saved
        ck.load_training_checkpoint(d, scheduler=_make_opt(tiny_model())[1])


def test_checkpoint_with_cpu_gradscaler(tmp_path):
    m = tiny_model()
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    d = ck.save_training_checkpoint(tmp_path, m, scaler=scaler, step=1)
    s2 = torch.amp.GradScaler("cpu", init_scale=1.0)
    ck.load_training_checkpoint(d, tiny_model(seed=3), scaler=s2)
    assert s2.get_scale() == scaler.get_scale()


def test_checkpoint_versions_overwrite_prune_and_recovery(tmp_path):
    m = tiny_model()
    for step, vl in ((1, 5.0), (2, 1.0), (3, 4.0)):
        ck.save_training_checkpoint(tmp_path, m, step=step, val_metrics={"val_loss": vl})
    with pytest.raises(FileExistsError):
        ck.save_training_checkpoint(tmp_path, m, step=3)
    ck.save_training_checkpoint(tmp_path, m, step=3, overwrite=True, val_metrics={"val_loss": 4.0})
    assert [v["step"] for v in ck.list_versions(tmp_path)] == [1, 2, 3]
    assert ck.select_best(tmp_path).name == "step-000000002"

    # an interrupted save (temp dir / version without COMPLETE) is ignored by readers
    (tmp_path / ".tmp-step-000000009-dead").mkdir()
    (tmp_path / "step-000000008").mkdir()
    assert len(ck.partial_dirs(tmp_path)) == 2
    assert ck.recover_latest_complete(tmp_path).name == "step-000000003"
    with pytest.raises(ck.IncompleteCheckpointError):
        ck.load_training_checkpoint(tmp_path / "step-000000008")
    shutil.rmtree(tmp_path / "step-000000008")

    # corrupt the newest version -> recovery falls back, direct load refuses
    sf = tmp_path / "step-000000003" / ck.STATE_FILE
    sf.write_text(sf.read_text(encoding="utf-8").replace('"global_step": 3', '"global_step": 30'),
                  encoding="utf-8")
    assert ck.verify_version(tmp_path / "step-000000003")
    assert ck.recover_latest_complete(tmp_path).name == "step-000000002"
    with pytest.raises(ck.IncompleteCheckpointError):
        ck.load_training_checkpoint(tmp_path / "step-000000003")

    # pruning keeps the last N plus the best
    ck.save_training_checkpoint(tmp_path, m, step=4, val_metrics={"val_loss": 3.0}, keep_last=1, keep_best="val_loss")
    assert [v["step"] for v in ck.list_versions(tmp_path)] == [2, 4]

    # rollback moves newer versions aside (never deletes)
    assert ck.rollback(tmp_path, 1).name == "step-000000002"
    ck.rollback(tmp_path, 1, apply=True)
    assert ck.recover_latest_complete(tmp_path).name == "step-000000002"
    assert len(list((tmp_path / "rolled_back").iterdir())) == 1


def test_checkpoint_refuses_unpicklable_optimizer_state(tmp_path):
    m = tiny_model()
    with pytest.raises(TypeError):
        ck.save_training_checkpoint(tmp_path, m, optimizer={"state": {"fn": lambda: 0}}, step=1)
    assert ck.list_versions(tmp_path) == [] and ck.partial_dirs(tmp_path) == []   # temp dir cleaned up


def test_checkpoint_tokenizer_mismatch(tmp_path):
    m = tiny_model()
    d = ck.save_training_checkpoint(tmp_path, m, step=1, tokenizer_fp="tokA")
    with pytest.raises(WeightsError):
        ck.load_training_checkpoint(d, tokenizer_fp="tokB")


def test_rng_serialize_roundtrip():
    random.seed(1)
    random.gauss(0, 1)                                                    # sets gauss_next
    np.random.seed(2)
    np.random.randn()                                                     # sets cached gaussian
    torch.manual_seed(3)
    snap = json.loads(json.dumps(ck.serialize_rng()))
    a = (random.gauss(0, 1), np.random.randn(), torch.randn(3))
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    ck.restore_rng(snap)
    b = (random.gauss(0, 1), np.random.randn(), torch.randn(3))
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])


# ================================================================ 5. runtime
@pytest.fixture(scope="module")
def project_tok_path():
    if not TOKENIZER_PATH.is_file():
        pytest.skip("no trained tokenizer at checkpoints/tokenizer.json")
    return TOKENIZER_PATH


@pytest.fixture()
def packaged(tmp_path, project_tok_path):
    """HF-style dir: config.json + model.safetensors (+ integrity) + tokenizer.json."""
    from krishna.tokenizer.bpe import KrishnaTokenizer
    d = tmp_path / "pkg"
    d.mkdir()
    shutil.copyfile(project_tok_path, d / "tokenizer.json")
    tok = KrishnaTokenizer.load(d / "tokenizer.json")
    m = tiny_model(vocab=tok.vocab_size, max_seq_len=512)
    export_safetensors(m, d, tokenizer_fp=tok.fingerprint)
    (d / "config.json").write_text(json.dumps(m.cfg.to_dict()), encoding="utf-8")
    return d, m, tok


def _no_network(monkeypatch):
    calls = []

    def boom(self, address, *a, **k):
        calls.append(address)
        raise AssertionError(f"network connect attempted: {address!r}")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket.socket, "connect_ex", boom)
    return calls


def test_runtime_load_and_greedy_generation_is_deterministic_and_offline(packaged, monkeypatch):
    from krishna.release.runtime import LocalModel
    d, m, tok = packaged
    calls = _no_network(monkeypatch)
    lm = LocalModel.load(d, device="cpu")
    assert lm.info()["tools"] == [] and lm.neural_only
    assert_same_weights(m, lm.model)                                     # runtime loads the exact weights
    x = sample_input(tok.vocab_size)
    assert torch.equal(logits_of(m, x), logits_of(lm.model, x))

    r1 = lm.chat("hello, how are you?", temperature=0, max_new_tokens=6)
    r2 = lm.chat("hello, how are you?", temperature=0, max_new_tokens=6)
    assert r1.completion_tokens >= 1 and r1.finish_reason in ("length", "stop")
    assert r1.token_ids == r2.token_ids and r1.text == r2.text
    c1 = lm.complete("The sky is", temperature=0, max_new_tokens=5)
    c2 = lm.complete("The sky is", temperature=0, max_new_tokens=5)
    assert c1.token_ids == c2.token_ids and len(c1.token_ids) >= 1

    # same tokens as calling krishna.inference.generate directly with the same prompt
    from krishna.inference.generate import GenConfig, generate
    ids = [tok.bos_id] + tok.encode("The sky is")
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    ref, _ = generate(m, ids, {tok.end_turn_id, tok.eos_id},
                      GenConfig(max_new_tokens=5, temperature=0, repetition_penalty=GenConfig.repetition_penalty),
                      None, None, None, banned)
    assert c1.token_ids == ref
    assert calls == []


def test_runtime_offline_guard_blocks_outbound(packaged, monkeypatch):
    from krishna.release import runtime as rt
    for k in rt._OFFLINE_ENV:
        monkeypatch.setenv(k, "0")
    d, _, _ = packaged
    try:
        lm = rt.LocalModel.load(d, device="cpu", offline=True)
        assert rt.offline_enforced() and os.environ["HF_HUB_OFFLINE"] == "1"
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.2)
        try:
            with pytest.raises(rt.NetworkBlockedError):
                s.connect(("192.0.2.1", 9))                               # TEST-NET-1, never routable
            with pytest.raises(rt.NetworkBlockedError):
                s.connect(("example.invalid", 80))
        finally:
            s.close()
        assert lm.chat("hi", temperature=0, max_new_tokens=3).completion_tokens >= 1
    finally:
        rt.allow_network()
    assert not rt.offline_enforced()


def test_runtime_never_imports_tool_modules(packaged):
    d, _, _ = packaged
    code = (
        "import sys, json\n"
        "from krishna.release.runtime import LocalModel\n"
        f"lm = LocalModel.load({str(d)!r}, device='cpu', offline=True)\n"
        "r = lm.chat('hi', temperature=0, max_new_tokens=3)\n"
        "bad = [m for m in sys.modules if m.startswith(('krishna.engine', 'krishna.grounding', 'krishna.rag',"
        " 'krishna.tools', 'krishna.router'))]\n"
        "print(json.dumps({'bad': bad, 'n': r.completion_tokens}))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["bad"] == [] and res["n"] >= 1


def test_runtime_rejects_vocab_mismatch(tmp_path, project_tok_path):
    from krishna.release.runtime import LocalModel
    d = tmp_path / "pkg"
    d.mkdir()
    shutil.copyfile(project_tok_path, d / "tokenizer.json")
    m = tiny_model(vocab=VOCAB)
    export_safetensors(m, d)
    (d / "config.json").write_text(json.dumps(m.cfg.to_dict()), encoding="utf-8")
    with pytest.raises(RuntimeError, match="vocabulary mismatch"):
        LocalModel.load(d, device="cpu")


@pytest.mark.xfail(strict=True, reason="BUG: runtime._load_hf_dir (runtime.py:353-359) loads only the first "
                                       "*.safetensors file and ignores model.safetensors.index.json, so a sharded "
                                       "export from krishna.release.weights cannot be loaded by the runtime")
def test_runtime_loads_sharded_export(tmp_path, project_tok_path):
    from krishna.release.runtime import LocalModel
    from krishna.tokenizer.bpe import KrishnaTokenizer
    d = tmp_path / "pkg"
    d.mkdir()
    shutil.copyfile(project_tok_path, d / "tokenizer.json")
    tok = KrishnaTokenizer.load(d / "tokenizer.json")
    m = tiny_model(vocab=tok.vocab_size, max_seq_len=512)
    assert export_safetensors(m, d, shard_size_mb=0.5)["sharded"]
    (d / "config.json").write_text(json.dumps(m.cfg.to_dict()), encoding="utf-8")
    lm = LocalModel.load(d, device="cpu")
    assert_same_weights(m, lm.model)


@pytest.mark.xfail(strict=True, reason="GAP: the runtime loads HF dirs with safetensors.torch.load_model "
                                       "(runtime.py:298-304) instead of weights.load_safetensors, so "
                                       "model.integrity.json is never checked and a tampered weights file loads")
def test_runtime_rejects_tampered_weights(packaged):
    from krishna.release.runtime import LocalModel
    d, _, _ = packaged
    f = d / "model.safetensors"
    data = bytearray(f.read_bytes())
    data[-5] ^= 0xFF
    f.write_bytes(bytes(data))
    with pytest.raises(Exception):
        LocalModel.load(d, device="cpu")


# ================================================================ 6. CUDA (opt-in only; GPU may be busy)
@pytest.mark.skipif(not os.environ.get("FRIENDLM_CUDA_TESTS") or not torch.cuda.is_available(),
                    reason="CUDA tests are opt-in: set FRIENDLM_CUDA_TESTS=1 (GPU may be in use by training)")
def test_cuda_load_matches_cpu(tmp_path):
    m = tiny_model()
    export_safetensors(m, tmp_path)
    m2, _ = load_safetensors(tmp_path, device="cuda")
    x = sample_input()
    with torch.no_grad():
        assert torch.allclose(logits_of(m, x), m2(x.cuda())["logits"].cpu(), atol=1e-4)


@pytest.mark.xfail(strict=True, reason="GAP: the runtime takes the expected tokenizer fingerprint only from "
                                       "config.json / friendlm_meta.json (runtime.py:366), never from the "
                                       "tokenizer_fp that export_safetensors writes into the safetensors header, "
                                       "so a same-vocab but different tokenizer is accepted silently")
def test_runtime_checks_tokenizer_fp_from_weights_header(tmp_path, project_tok_path):
    from krishna.release.runtime import LocalModel
    from krishna.tokenizer.bpe import KrishnaTokenizer
    d = tmp_path / "pkg"
    d.mkdir()
    shutil.copyfile(project_tok_path, d / "tokenizer.json")
    tok = KrishnaTokenizer.load(d / "tokenizer.json")
    m = tiny_model(vocab=tok.vocab_size, max_seq_len=512)
    export_safetensors(m, d, tokenizer_fp="0123456789abcdef")            # != tok.fingerprint
    (d / "config.json").write_text(json.dumps(m.cfg.to_dict()), encoding="utf-8")
    with pytest.raises(RuntimeError, match="tokenizer mismatch"):
        LocalModel.load(d, device="cpu")
