"""Persistent terminal sessions (spec 25 / OSIE 4).

PersistentShell keeps ONE shell process alive per session, so variables and the working directory persist between
commands (cd, $x = ...). Each command is written on its own line, followed by a sentinel line
    PowerShell:  Write-Output "__FRIENDLM_END_<n>__ $?"
    bash:        echo "__FRIENDLM_END_<n>__ $?"
and output is read until the sentinel, giving per-command stdout and success status. Timeouts kill the whole
session process tree (the next command starts a fresh session). Every command must already have passed the
deterministic validator / approval policy (krishna/osie/terminal.py); this class does not decide permissions.

True PTY/ConPTY (full-screen programs, terminal resizing) needs `pywinpty` on Windows or the stdlib `pty` on
POSIX; `pty_available()` reports which is usable. The sentinel session covers line-oriented commands.
"""
from __future__ import annotations

import importlib.util
import os
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

from krishna.osie.executor import kill_tree, safe_env


def pty_available() -> dict:
    return {"posix_pty": os.name != "nt" and importlib.util.find_spec("pty") is not None,
            "conpty_pywinpty": importlib.util.find_spec("winpty") is not None}


@dataclass
class SessionResult:
    command: str
    output: str
    ok: bool | None
    duration_s: float
    timed_out: bool = False


class PersistentShell:
    def __init__(self, shell: str = "powershell", cwd: str | None = None):
        self.shell, self.cwd, self.n = shell, cwd, 0
        self.proc = None
        self._q: queue.Queue = queue.Queue()

    def _start(self):
        if self.shell in ("powershell", "pwsh"):
            exe = shutil.which(self.shell) or shutil.which("powershell")
            argv = [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "-"]
        else:
            argv = [shutil.which("bash") or "bash", "--noprofile", "--norc"]
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     cwd=self.cwd, env=safe_env(), **kw)
        self._q = queue.Queue()

        def pump(stream, q):
            for line in iter(stream.readline, b""):
                q.put(line.decode("utf-8", errors="replace"))
            q.put(None)
        threading.Thread(target=pump, args=(self.proc.stdout, self._q), daemon=True).start()
        if self.shell in ("powershell", "pwsh"):
            self._send("[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'")

    def _send(self, line: str):
        self.proc.stdin.write((line + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def run(self, command: str, timeout: float = 30.0) -> SessionResult:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self.n += 1
        tag = f"__FRIENDLM_END_{self.n}__"
        t0 = time.perf_counter()
        self._send(command)
        self._send(f'Write-Output "{tag} $?"' if self.shell in ("powershell", "pwsh") else f'echo "{tag} $?"')
        out, ok = [], None
        while True:
            left = timeout - (time.perf_counter() - t0)
            if left <= 0:
                self.close()
                return SessionResult(command, "".join(out), None, round(time.perf_counter() - t0, 3), True)
            try:
                line = self._q.get(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if line is None:
                break
            if tag in line:
                flag = line.split(tag, 1)[1].strip().lower()
                ok = flag in ("true", "0")
                break
            out.append(line)
        return SessionResult(command, "".join(out), ok, round(time.perf_counter() - t0, 3))

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            kill_tree(self.proc)
        self.proc = None
