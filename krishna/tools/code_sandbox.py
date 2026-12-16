"""Isolated code execution for DSA/programming verification.

Backends, strongest first (auto-selected):
  docker   docker run --network none --memory 256m --cpus 1 --read-only (Windows/Linux/macOS)
  unshare  Linux user+network namespace (no network) + resource limits
  rlimit   POSIX resource limits only (CPU, memory, file size, processes) - network NOT blocked
  basic    timeout + temp dir only. Only used if you pass allow_unsafe=True.
Generated code is NEVER run directly on your machine without one of these.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

LANGS = {
    "python": {"file": "main.py", "compile": None, "run": [sys.executable, "-I", "-S", "main.py"],
               "image": "python:3.12-slim", "docker_run": ["python", "-I", "main.py"]},
    "c": {"file": "main.c", "compile": ["gcc", "-O2", "-std=c17", "-o", "main", "main.c", "-lm"],
          "run": ["./main"], "image": "gcc:14"},
    "cpp": {"file": "main.cpp", "compile": ["g++", "-O2", "-std=c++17", "-o", "main", "main.cpp"],
            "run": ["./main"], "image": "gcc:14"},
    "java": {"file": "Main.java", "compile": ["javac", "Main.java"], "run": ["java", "-Xmx128m", "Main"],
             "image": "eclipse-temurin:21"},
}


@dataclass
class RunResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    time_s: float = 0.0
    error: str = ""


@dataclass
class TestReport:
    language: str
    backend: str
    compiled: bool
    passed: int = 0
    total: int = 0
    results: list[dict] = field(default_factory=list)
    compile_error: str = ""

    @property
    def all_passed(self) -> bool:
        return self.compiled and self.total > 0 and self.passed == self.total


def _limits(cpu_s: int, mem_mb: int):
    def apply():  # runs in the child process before exec (POSIX only)
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))       # max 1 MB files
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))                 # no fork bombs
        os.setsid()
    return apply


def _unshare_works() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5).returncode == 0
    except Exception:
        return False


def pick_backend(allow_unsafe: bool = False, offline: bool = False) -> str:
    if shutil.which("docker"):
        try:
            if subprocess.run(["docker", "info"], capture_output=True, timeout=8).returncode == 0:
                return "docker"
        except Exception:
            pass
    if _unshare_works():
        return "unshare"
    if os.name == "posix" and not offline:
        return "rlimit"
    if allow_unsafe:
        return "basic"
    raise RuntimeError("No sandbox available. Install Docker Desktop (recommended on Windows), "
                       "or pass --unsafe-local to run with timeouts only (only for code you trust).")


class Sandbox:
    def __init__(self, backend: str | None = None, cpu_s: int = 5, mem_mb: int = 256,
                 allow_unsafe: bool = False, offline: bool = False):
        self.backend = backend or pick_backend(allow_unsafe, offline)
        self.offline = offline
        self.cpu_s, self.mem_mb = cpu_s, mem_mb

    def _cmd(self, argv: list[str], workdir: Path, lang: str) -> list[str]:
        if self.backend == "docker":
            spec = LANGS[lang]
            inner = spec.get("docker_run", argv) if argv == spec["run"] else argv
            pull_policy = ["--pull", "never"] if self.offline else []
            return ["docker", "run", *pull_policy, "--rm", "-i", "--network", "none", f"--memory={self.mem_mb}m", "--cpus=1",
                    "--pids-limit=64", "--read-only", "--tmpfs", "/tmp:size=16m", "-v", f"{workdir}:/work",
                    "-w", "/work", "--security-opt", "no-new-privileges", spec["image"], *inner]
        if self.backend == "unshare":
            return ["unshare", "-rn", *argv]
        return argv

    def _exec(self, argv, workdir: Path, lang: str, stdin: str = "", timeout: float | None = None) -> RunResult:
        t0 = time.perf_counter()
        env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8", "HOME": str(workdir)}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            p = subprocess.run(self._cmd(argv, workdir, lang), input=stdin, capture_output=True, text=True,
                               cwd=workdir, env=env, timeout=timeout or self.cpu_s * 2 + (20 if self.backend == "docker" else 0),
                               preexec_fn=_limits(self.cpu_s, self.mem_mb) if self.backend in ("rlimit", "unshare") else None)
            rc = p.returncode
            reason = {-24: "time limit exceeded (CPU)", -9: "killed (memory/time limit)", 137: "killed (memory limit)",
                      -11: "segmentation fault", -25: "output file size limit"}.get(rc, f"exit code {rc}")
            return RunResult(rc == 0, p.stdout[-20000:], p.stderr[-5000:], time.perf_counter() - t0, "" if rc == 0 else reason)
        except subprocess.TimeoutExpired:
            return RunResult(False, "", "", time.perf_counter() - t0, "time limit exceeded")
        except FileNotFoundError as e:
            return RunResult(False, "", "", 0.0, f"toolchain missing: {e.filename}")

    def run_tests(self, code: str, lang: str, tests: list[dict]) -> TestReport:
        if lang not in LANGS:
            raise ValueError(f"unsupported language {lang}; use one of {list(LANGS)}")
        spec = LANGS[lang]
        with tempfile.TemporaryDirectory(prefix="krishna_") as d:
            wd = Path(d)
            (wd / spec["file"]).write_text(code, encoding="utf-8")
            rep = TestReport(lang, self.backend, compiled=True, total=len(tests))
            if spec["compile"]:
                c = self._exec(spec["compile"], wd, lang, timeout=60)
                if not c.ok:
                    rep.compiled, rep.compile_error = False, (c.stderr or c.error)[:2000]
                    return rep
            for t in tests:
                r = self._exec(spec["run"], wd, lang, stdin=t.get("input", ""))
                expected = str(t.get("output", "")).split()
                passed = r.ok and r.stdout.split() == expected      # whitespace-insensitive compare
                rep.passed += passed
                rep.results.append({"input": t.get("input", "")[:200], "expected": " ".join(expected)[:200],
                                    "got": r.stdout.strip()[:200], "passed": passed, "time_s": round(r.time_s, 4),
                                    "error": r.error or r.stderr[:300]})
            return rep


def extract_code(text: str, lang_hint: str | None = None) -> tuple[str, str] | None:
    """Pull the first fenced code block out of a model reply."""
    import re
    m = re.search(r"```(\w+)?\n(.*?)```", text, re.S)
    if not m:
        return None
    lang = (m.group(1) or lang_hint or "python").lower()
    lang = {"py": "python", "c++": "cpp", "cc": "cpp"}.get(lang, lang)
    return lang, m.group(2)
