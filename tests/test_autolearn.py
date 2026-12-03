"""Auto-learn: promotion rule, atomic promotion, incumbent choice, guards, full cycle with fakes, real SFT chunk."""
import json
import random

import pytest
import torch

from krishna.training import autolearn as A


@pytest.fixture()
def env(tmp_path, monkeypatch):
    for name, p in (("LOG_DIR", tmp_path / "logs"), ("HIST_DIR", tmp_path / "exp"), ("CKPT_DIR", tmp_path / "ck"),
                    ("PROCESSED_DIR", tmp_path / "data" / "processed")):
        monkeypatch.setattr(A, name, p)
    monkeypatch.setattr(A, "STATE", tmp_path / "logs" / "state.json")
    monkeypatch.setattr(A, "LOCK", tmp_path / "logs" / "a.lock")
    monkeypatch.setattr(A, "STATUS", tmp_path / "logs" / "a.status")
    (tmp_path / "data" / "processed" / "train").mkdir(parents=True)
    monkeypatch.setattr(A, "on_ac_power", lambda: True)
    monkeypatch.setattr(A, "other_jobs", lambda exclude=None: [])
    return tmp_path


def _ckpt(path, payload=b"x"):
    import zipfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.pkl", payload)
    return path


def _res(cats=0.5, rank=0.5, mech=True, extra_fail=0):
    from krishna.evaluation.conversation_eval import GATE
    checks = {m: mech for m in A.MECHANICS}
    checks["ranking_friendly"] = True
    for i, c in enumerate(GATE["suite_pass_min"]):
        checks[f"suite_{c}"] = i >= extra_fail
    return {"suite": {"category_pass": {c: cats for c in GATE["suite_pass_min"]}},
            "ranking": {"friendly": {"acc@1": rank}}, "gate": {"checks": checks, "passed": all(checks.values())}}


# ---------------------------------------------------------------- decision
def test_quality_and_decision_rules():
    assert A.quality(_res(0.6, 0.4)) == pytest.approx(0.5)
    inc = _res(0.5, 0.5)
    assert A.decide(_res(0.6, 0.6), inc, 0.02)[0]
    ok, why = A.decide(_res(0.51, 0.5), inc, 0.02)
    assert not ok and "not >=" in why                                   # gain below the noise margin
    ok, why = A.decide(_res(0.9, 0.9, mech=False), inc, 0.02)
    assert not ok and "mechanics" in why                                 # loops / artifacts veto everything
    ok, why = A.decide(_res(0.9, 0.9, extra_fail=2), _res(0.5, 0.5, extra_fail=0), 0.02)
    assert not ok and "fewer gate checks" in why
    assert not A.decide(_res(0.9, 0.9), None, 0.02)[0]                   # never promote without a comparison


def test_other_job_pattern():
    hit = ['"C:\\x\\.venv\\Scripts\\friendlm.exe" train sft --size knb-tiny', "python -I scripts/hf_download.py a",
           "python -m krishna.cli dataset prepare", 'friendlm.exe" tokenizer train']
    miss = ['"C:\\x\\friendlm.exe" chat', "python -m krishna.training.autolearn _train a b",
            "friendlm evaluate conversation", "python -m pytest tests/test_training.py"]
    assert all(A.OTHER_JOB.search(c) for c in hit)
    assert not any(A.OTHER_JOB.search(c) for c in miss)


# ---------------------------------------------------------------- checkpoints
def test_incumbent_prefers_readable_autosft(env):
    sft = _ckpt(A.CKPT_DIR / "s_sft" / "best.pt")
    assert A.incumbent("s") == sft
    auto = _ckpt(A.CKPT_DIR / "s_autosft" / "best.pt")
    assert A.incumbent("s") == auto
    auto.write_bytes(b"\xef\xbf\xbd" * 100)                             # text-mangled zip -> skipped
    assert A.incumbent("s") == sft
    assert A.incumbent("missing") is None


def test_promote_is_atomic_archives_and_never_touches_sft(env):
    sft = _ckpt(A.CKPT_DIR / "s_sft" / "best.pt", b"sft")
    before = sft.read_bytes()
    for i in range(5):
        cand = A.CKPT_DIR / "s_autosft_candidate"
        _ckpt(cand / "best.pt", f"c{i}".encode())
        (cand / "best.json").write_text("{}")
        new = A.promote(cand, "s", keep=3)
        assert A.checkpoint_ok(new)
    hist = sorted((A.CKPT_DIR / "s_autosft" / "history").iterdir())
    assert len(hist) <= 3
    assert not list((A.CKPT_DIR / "s_autosft").glob("*.tmp"))
    assert sft.read_bytes() == before


# ---------------------------------------------------------------- guards and cycle
def test_cycle_guards(env, monkeypatch):
    _ckpt(A.CKPT_DIR / "s_sft" / "best.pt")
    monkeypatch.setattr(A, "on_ac_power", lambda: False)
    assert A.cycle(A.Config(size="s"))["reason"] == "on battery"
    monkeypatch.setattr(A, "on_ac_power", lambda: True)
    monkeypatch.setattr(A, "other_jobs", lambda exclude=None: [(42, "friendlm.exe train sft")])
    assert "another FriendLM job" in A.cycle(A.Config(size="s"))["reason"]
    monkeypatch.setattr(A, "other_jobs", lambda exclude=None: [])
    assert "no readable" in A.cycle(A.Config(size="none"))["reason"]
    A.LOG_DIR.mkdir(parents=True, exist_ok=True)
    import os
    A.LOCK.write_text(str(os.getpid()))                                  # a live holder -> skip
    assert A.cycle(A.Config(size="s"))["reason"] == "another auto-learn cycle is running"
    A.LOCK.unlink()
    lines = (A.HIST_DIR / "history.jsonl").read_text().splitlines()
    assert all(json.loads(x)["outcome"] == "skipped" for x in lines)


@pytest.mark.parametrize("better", [True, False])
def test_cycle_promotes_only_when_better(env, monkeypatch, better):
    sft = _ckpt(A.CKPT_DIR / "s_sft" / "best.pt", b"sft")
    calls = []

    def fake_run(cmd, log_path, timeout_min, poll_s=30.0):
        calls.append(cmd[3])
        _ckpt(A.CKPT_DIR / "s_autosft_candidate" / "best.pt", b"cand")
        return 0, "finished"

    evals = {"incumbent": _res(0.5, 0.5), "candidate": _res(0.7, 0.7) if better else _res(0.5, 0.5)}
    monkeypatch.setattr(A, "run_watched", fake_run)
    monkeypatch.setattr(A, "_evaluate", lambda path, cfg, tag: (evals[tag], "ok"))
    e = A.cycle(A.Config(size="s"))
    assert calls == ["_train"] and e["incumbent"] == str(sft)
    assert e["outcome"] == ("promoted" if better else "rejected")
    assert (A.CKPT_DIR / "s_autosft" / "best.pt").exists() == better
    assert sft.read_bytes() == _ckpt(A.CKPT_DIR / "tmp" / "x.pt", b"sft").read_bytes()   # untouched
    assert A.load_state()["cycles"] == 1 and len(A.load_state()["evals"]) >= 1   # incumbent eval cached
    assert "candidate_eval" in e and "quality" in e["candidate_eval"]


def test_aborted_training_is_recorded(env, monkeypatch):
    _ckpt(A.CKPT_DIR / "s_sft" / "best.pt")
    monkeypatch.setattr(A, "run_watched", lambda *a, **k: (None, "stopped: on battery"))
    e = A.cycle(A.Config(size="s"))
    assert e["outcome"] == "aborted" and e["reason"] == "stopped: on battery"
    assert not (A.CKPT_DIR / "s_autosft").exists()


# ---------------------------------------------------------------- the real training step
def test_train_chunk_writes_candidate_from_init(tmp_path, monkeypatch):
    import krishna.tokenizer.bpe as B
    import krishna.tracking as tr
    import krishna.training.data as D
    from krishna.config import ModelConfig
    from krishna.model.friendlm import FriendLM
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    words = "hello how are you sad happy exam paris capital what why yes no python list sorry great".split()
    tok = B.KrishnaTokenizer.train([" ".join(rnd.choices(words, k=10)) for _ in range(300)], 500,
                                   tmp_path / "tok.json", min_frequency=1)
    monkeypatch.setattr(B.KrishnaTokenizer, "load", classmethod(lambda cls, path=None: tok))
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = [{"task": "friendly", "messages": [{"role": "user", "content": " ".join(rnd.choices(words, k=5))},
                                                   {"role": "assistant", "content": "hello how are you great"}]}
                for _ in range(40)]
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(D, "PROCESSED_DIR", tmp_path / "data")
    cfg = ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                      max_seq_len=128, lstm_hidden=32)
    torch.manual_seed(0)
    init = tmp_path / "ck" / "t_sft" / "best.pt"
    FriendLM(cfg).save(init)
    before = init.read_bytes()
    out = tmp_path / "ck" / "t_autosft_candidate"
    A.train_chunk(str(init), str(out), "t", 4, 1e-3, 2, 1, 64, 1001, A.DEFAULT_GROUPS)
    assert A.checkpoint_ok(out / "best.pt") and init.read_bytes() == before
