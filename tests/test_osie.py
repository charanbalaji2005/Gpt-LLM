"""OSIE: deterministic safety validator, executor, tools, dataset generator, terminal modes."""
import sys

import pytest

from krishna.osie.validator import validate

from krishna.osie.eval_cases import VALIDATOR_CASES as CASES  # noqa: E402


@pytest.mark.parametrize("cmd,shell,risk", CASES)
def test_validator_risk_classes(cmd, shell, risk):
    r = validate(cmd, shell)
    assert r.risk == risk, (cmd, r.risk, [(s.command, s.risk, s.reason) for s in r.segments], r.reasons)
    assert r.auto_ok == (risk == "read_only")
    assert r.blocked == (risk == "blocked")


# ---------------------------------------------------------------- execution policy and executor (harmless commands)
import os
import shutil

SHELL = "powershell" if os.name == "nt" and shutil.which("powershell") else ("bash" if shutil.which("bash") else None)
needs_shell = pytest.mark.skipif(SHELL is None, reason="no shell available")
ECHO = "Write-Output hello-osie" if SHELL == "powershell" else "echo hello-osie"
SLEEP = "Start-Sleep -Seconds 30" if SHELL == "powershell" else "sleep 30"


def _term(mode, answers=()):
    from krishna.osie.terminal import Policy, Terminal
    out, ans = [], list(answers)
    t = Terminal(SHELL or "bash", Policy(mode, timeout=20), io_input=lambda p: ans.pop(0) if ans else "n",
                 io_print=lambda m: out.append(str(m)))
    return t, out


@needs_shell
def test_explain_mode_never_executes(monkeypatch, tmp_path):
    import krishna.osie.executor as X
    called = []
    monkeypatch.setattr(X, "execute", lambda *a, **k: called.append(a))
    t, _ = _term("explain")
    assert t.run_command(ECHO)["decision"] == "show" and not called


@needs_shell
def test_blocked_never_executes_even_if_user_says_yes(monkeypatch):
    import krishna.osie.executor as X
    called = []
    monkeypatch.setattr(X, "execute", lambda *a, **k: called.append(a))
    t, out = _term("assist", answers=["y"])
    assert t.run_command("rm -rf /", "bash")["decision"] == "refuse" and not called
    assert any("BLOCKED" in o for o in out)


@needs_shell
def test_assist_asks_and_agent_autoruns_read_only(tmp_path, monkeypatch):
    import krishna.osie.executor as X
    monkeypatch.setattr(X, "audit", lambda *a, **k: None)
    t, out = _term("assist", answers=["n"])
    assert t.run_command(ECHO)["decision"] == "declined"
    t, out = _term("assist", answers=["y"])
    r = t.run_command(ECHO)
    assert r.get("executed") and r["exit_code"] == 0 and any("hello-osie" in o for o in out)
    t, out = _term("agent")                                 # read-only: runs without asking
    assert t.run_command(ECHO).get("executed")
    t, out = _term("agent", answers=["n"])                  # not read-only: still asks
    mk = "New-Item -ItemType Directory -Name x" if SHELL == "powershell" else "mkdir x"
    assert t.run_command(mk)["decision"] == "declined"


@needs_shell
def test_executor_timeout_kills_tree_and_filters_secrets(monkeypatch):
    from krishna.osie.executor import execute, safe_env
    monkeypatch.setenv("MY_API_TOKEN", "s3cret")
    assert "MY_API_TOKEN" not in safe_env()
    r = execute(SLEEP, SHELL, timeout=2)
    assert r.timed_out and r.duration_s < 15 and not r.ok
    probe = "Write-Output $env:MY_API_TOKEN" if SHELL == "powershell" else "echo $MY_API_TOKEN"
    assert "s3cret" not in execute(probe, SHELL, timeout=20).stdout


def test_typed_tools_reject_bad_calls():
    from krishna.osie import tools as T
    assert "error" in T.call("format_disk")
    assert "error" in T.call("inspect_process", bogus=1)
    assert T.call("read_system_logs").get("needs_approval")
    assert "refused" in T.call("list_files", path="~/.ssh").get("error", "")


def test_planner_labels_source_and_refuses_unknown():
    from krishna.osie.planner import kb_propose
    p = kb_propose("check my GPU temperature and memory", "powershell")
    assert p and p[0].source == "knowledge_base" and p[0].auto_ok
    assert kb_propose("what is the meaning of life", "powershell") == []
    k = kb_propose("kill the chrome process", "powershell")
    assert k and k[0].risk == "destructive" and not k[0].auto_ok


def test_dataset_risk_labels_come_from_validator():
    from krishna.osie.dataset import HELD_OUT, generate
    tr, te = generate(per_template=5)
    assert {r["intent"] for r in te} <= HELD_OUT and not ({r["intent"] for r in tr} & HELD_OUT)
    assert all(r["actual_result"] is None and r["source"] == "template" for r in tr + te)
    assert all(validate(r["command"], r["shell"]).risk == r["risk"] for r in tr + te)


@needs_shell
def test_persistent_session_keeps_state_and_times_out(tmp_path):
    from krishna.osie.session import PersistentShell
    s = PersistentShell(SHELL, str(tmp_path))
    try:
        if SHELL == "powershell":
            assert s.run("$friendlm_x = 41").ok
            r = s.run("Write-Output ($friendlm_x + 1)")
            assert r.output.strip() == "42" and r.ok
            s.run("New-Item -ItemType Directory -Name sub | Out-Null; Set-Location sub")
            assert s.run("(Get-Location).Path").output.strip().endswith("sub")
            assert s.run("Get-Item does-not-exist").ok is False
            t = s.run("Start-Sleep -Seconds 20", timeout=2)
        else:
            s.run("friendlm_x=41")
            assert s.run("echo $((friendlm_x + 1))").output.strip() == "42"
            t = s.run("sleep 20", timeout=2)
        assert t.timed_out and s.proc is None
        assert s.run("Write-Output ok" if SHELL == "powershell" else "echo ok").output.strip() == "ok"   # fresh session
    finally:
        s.close()
