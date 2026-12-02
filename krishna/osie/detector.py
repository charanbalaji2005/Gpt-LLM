"""Detect the ACTUAL operating system, shells, versions, distribution and tools (OSIE 1). Read-only probes only."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

TOOLS = ["git", "gh", "python", "pip", "node", "npm", "docker", "nvidia-smi", "nvcc", "cmake", "gcc", "g++", "javac",
         "winget", "choco", "apt", "dnf", "pacman", "wsl", "bash", "pwsh", "powershell", "curl", "wget", "ssh"]


def _run(argv: list[str], timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return r.stdout.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


@lru_cache(maxsize=1)
def detect() -> dict:
    info = {"os": platform.system(), "release": platform.release(), "version": platform.version(),
            "machine": platform.machine(), "python": platform.python_version(), "in_wsl": False,
            "distribution": None, "shells": {}, "tools": {}, "default_shell": None}
    if info["os"] == "Linux":
        osr = Path("/etc/os-release")
        if osr.exists():
            kv = dict(l.split("=", 1) for l in osr.read_text().splitlines() if "=" in l)
            info["distribution"] = kv.get("PRETTY_NAME", "").strip('"')
        info["in_wsl"] = "microsoft" in platform.release().lower() or "WSL_DISTRO_NAME" in os.environ
    for t in TOOLS:
        p = shutil.which(t)
        if p:
            info["tools"][t] = p
    if shutil.which("powershell"):
        info["shells"]["powershell"] = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                             "$PSVersionTable.PSVersion.ToString()"]) or "unknown"
    if shutil.which("pwsh"):
        info["shells"]["pwsh"] = _run(["pwsh", "-NoProfile", "-NonInteractive", "-Command",
                                       "$PSVersionTable.PSVersion.ToString()"]) or "unknown"
    bash = shutil.which("bash")
    if bash:
        v = _run([bash, "--version"]).splitlines()
        info["shells"]["bash"] = v[0] if v else "unknown"
    if info["os"] == "Windows" and shutil.which("wsl"):
        out = _run(["wsl", "-l", "-q"]).replace("\x00", "")
        distros = [l.strip() for l in out.splitlines() if l.strip()]
        if distros:
            info["shells"]["wsl"] = ", ".join(distros)
    info["default_shell"] = "powershell" if info["os"] == "Windows" else "bash"
    return info


def shell_for(requested: str | None = None) -> str:
    """The shell commands should be generated for. Linux commands are never produced for PowerShell unless WSL
    is explicitly selected (OSIE 1)."""
    info = detect()
    if requested:
        if requested not in ("powershell", "pwsh", "bash", "wsl", "cmd"):
            raise ValueError(f"unsupported shell {requested}")
        return requested
    return info["default_shell"]
