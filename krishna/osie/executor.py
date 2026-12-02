"""Command execution engine (OSIE 3, 12): subprocess with shell=False argument arrays and explicit shell adapters.

  * argv adapters: powershell/pwsh -NoProfile -NonInteractive -Command, bash -c, wsl -e bash -c, docker sandbox
  * restricted environment: an allow-list of system variables; anything that looks like a secret is never passed
  * stdout/stderr streamed line by line (UTF-8, errors replaced), size-capped
  * timeout + cancellation (threading.Event) kill the WHOLE process tree (taskkill /T on Windows, killpg on POSIX)
  * every execution is written to the osie_audit table (command, shell, risk, mode, approval, exit, duration)
The executor never decides whether a command is allowed: callers must pass a ValidationResult that is not
blocked, and approval is enforced by the terminal policy (krishna/osie/terminal.py).
"""
from __future__ import annotations

import os
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from krishna.config import STATE_DB

SAFE_ENV = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "COMSPEC", "LANG",
            "LC_ALL", "PSMODULEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS", "SYSTEMDRIVE",
            "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "APPDATA", "LOCALAPPDATA", "CUDA_PATH", "TERM",
            "USERNAME", "USER", "LOGNAME", "SHELL", "WSLENV", "WSL_DISTRO_NAME"}
SECRET_HINT = ("KEY", "TOKEN", "SECRET", "PASS", "CRED", "AUTH", "COOKIE", "SESSION", "PRIVATE")
AUDIT = """CREATE TABLE IF NOT EXISTS osie_audit(t REAL, command TEXT, shell TEXT, risk TEXT, mode TEXT,
    approved TEXT, exit_code INTEGER, duration REAL, timed_out INTEGER, cancelled INTEGER, sandbox INTEGER)"""


@dataclass
class ExecResult:
    command: str
    shell: str
    argv: list[str]
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_s: float = 0.0
    timed_out: bool = False
    cancelled: bool = False
    truncated: bool = False
    sandbox: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and not self.cancelled


def safe_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k.upper() in SAFE_ENV and not any(h in k.upper() for h in SECRET_HINT)}
    env["PYTHONIOENCODING"] = "utf-8"
    for k, v in (extra or {}).items():
        if not any(h in k.upper() for h in SECRET_HINT):
            env[k] = v
    return env


def powershell_exe(prefer: str = "powershell") -> str | None:
    if prefer == "pwsh" and shutil.which("pwsh"):
        return "pwsh"
    return shutil.which("powershell") or shutil.which("pwsh")


def argv_for(command: str, shell: str, sandbox_image: str | None = None, workdir: Path | None = None) -> list[str]:
    if sandbox_image:
        mount = []
        if workdir:
            mount = ["-v", f"{Path(workdir).resolve()}:/work", "-w", "/work"]
        return ["docker", "run", "--rm", "--network", "none", "--memory", "512m", "--cpus", "1", "--pids-limit", "128",
                "--read-only", "--tmpfs", "/tmp", *mount, sandbox_image, "bash", "-c", command]
    if shell in ("powershell", "pwsh"):
        exe = powershell_exe(shell) or "powershell"
        pre = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
        return [exe, "-NoProfile", "-NonInteractive", "-Command", pre + command]
    if shell == "wsl":
        return ["wsl", "-e", "bash", "-c", command]
    if shell == "cmd":
        return ["cmd", "/d", "/s", "/c", command]
    return [shutil.which("bash") or "bash", "-c", command]


def kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=10)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def execute(command: str, shell: str = "powershell", cwd: Path | None = None, timeout: float = 30.0,
            on_output=None, cancel: threading.Event | None = None, max_output: int = 200_000,
            sandbox_image: str | None = None, env_extra: dict | None = None) -> ExecResult:
    argv = argv_for(command, shell, sandbox_image, cwd)
    res = ExecResult(command, shell, argv, sandbox=bool(sandbox_image))
    kw = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=str(cwd) if cwd else None,
              env=safe_env(env_extra), shell=False)
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(argv, **kw)
    except FileNotFoundError as e:
        res.stderr, res.exit_code = f"shell not available: {e}", 127
        return res
    out, err, size = [], [], [0]

    def pump(stream, sink, name):
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", errors="replace")
            if size[0] < max_output:
                sink.append(line)
                size[0] += len(line)
                if on_output:
                    on_output(name, line)
            else:
                res.truncated = True
        stream.close()

    th = [threading.Thread(target=pump, args=(proc.stdout, out, "stdout"), daemon=True),
          threading.Thread(target=pump, args=(proc.stderr, err, "stderr"), daemon=True)]
    for t in th:
        t.start()
    while proc.poll() is None:
        if time.perf_counter() - t0 > timeout:
            res.timed_out = True
            kill_tree(proc)
            break
        if cancel is not None and cancel.is_set():
            res.cancelled = True
            kill_tree(proc)
            break
        time.sleep(0.02)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
    for t in th:
        t.join(timeout=2)
    res.duration_s = round(time.perf_counter() - t0, 3)
    res.exit_code = proc.returncode
    res.stdout, res.stderr = "".join(out), "".join(err)
    return res


def audit(res: ExecResult, risk: str, mode: str, approved: str, db: Path | None = None) -> None:
    with sqlite3.connect(db or STATE_DB, timeout=30) as c:
        c.execute(AUDIT)
        c.execute("INSERT INTO osie_audit VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                  (time.time(), res.command, res.shell, risk, mode, approved, res.exit_code, res.duration_s,
                   int(res.timed_out), int(res.cancelled), int(res.sandbox)))


def docker_image_available(image: str) -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=15)
        return r.returncode == 0
    except Exception:
        return False
