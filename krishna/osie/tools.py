"""Typed OSIE tools (OSIE 15). The language model requests a TOOL with typed arguments; it never emits free-form
text that is executed. Inspection tools are read-only, implemented with fixed argument arrays, and still pass
through the validator. Results are structured dicts that are handed back to the language model / user.

Tool                 args                      side effects
detect_os            -                          none
inspect_system       -                          none
inspect_gpu          -                          none (nvidia-smi query)
inspect_disk         -                          none
inspect_process      top:int=10                 none
inspect_network      -                          none
list_files           path:str, limit:int=50     none (credential directories refused)
inspect_training     -                          none (FriendLM SQLite runs + checkpoints)
read_system_logs     n:int=20                   none, but PRIVACY: needs approval
validate_command     command:str, shell:str     none
explain_command      command:str, shell:str     none
translate_command    command:str, to:str        none (approximate, per command)
execute_command      command:str, shell:str     via the terminal policy only (approval rules)
"""
from __future__ import annotations

import json
import os
import shutil
import string
import subprocess
from pathlib import Path

from krishna.osie import detector
from krishna.osie.knowledge import ALIASES_PS, BASH, POWERSHELL
from krishna.osie.validator import _cmd_name, _words, validate

PRIVATE_DIRS = (".ssh", ".aws", ".kaggle", ".gnupg", ".azure", ".config/gcloud", "AppData/Roaming/Microsoft/Credentials")


def _json_ps(script: str, timeout: float = 20.0):
    """Run a FIXED read-only PowerShell query and parse its JSON output."""
    v = validate(script, "powershell")
    if not v.auto_ok:
        raise PermissionError(f"internal tool query is not read-only: {v.risk}")
    exe = shutil.which("powershell") or shutil.which("pwsh")
    r = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command",
                        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; " + script],
                       capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    out = r.stdout.decode("utf-8", errors="replace").strip()
    if not out:
        return []
    data = json.loads(out)
    return data if isinstance(data, list) else [data]


def _run(argv: list[str], timeout: float = 15.0) -> tuple[int, str]:
    r = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.decode("utf-8", errors="replace")


def detect_os() -> dict:
    return detector.detect()


def inspect_system() -> dict:
    d = detector.detect()
    out = {"os": d["os"], "release": d["release"], "machine": d["machine"], "cpu_count": os.cpu_count()}
    if d["os"] == "Windows":
        try:
            cs = _json_ps("Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory "
                          "| ConvertTo-Json")
            os_ = _json_ps("Get-CimInstance Win32_OperatingSystem | Select-Object Caption,FreePhysicalMemory,"
                           "LastBootUpTime | ConvertTo-Json")
            cpu = _json_ps("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores | ConvertTo-Json")
            out.update(model=cs[0].get("Model"), ram_gb=round(int(cs[0]["TotalPhysicalMemory"]) / 1e9, 1),
                       free_ram_gb=round(int(os_[0]["FreePhysicalMemory"]) * 1024 / 1e9, 1),
                       os_name=os_[0].get("Caption"), cpu=cpu[0].get("Name"), cores=cpu[0].get("NumberOfCores"))
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
    elif Path("/proc/meminfo").exists():
        mem = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
        out["ram_gb"] = round(int(mem["MemTotal"].split()[0]) / 1e6, 1)
        out["free_ram_gb"] = round(int(mem.get("MemAvailable", "0 kB").split()[0]) / 1e6, 1)
    return out


def inspect_gpu() -> dict:
    if not shutil.which("nvidia-smi"):
        return {"available": False, "reason": "nvidia-smi not found"}
    fields = "name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw"
    code, out = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) == 7:
            gpus.append({"name": v[0], "driver": v[1], "temp_c": float(v[2]), "util_pct": float(v[3]),
                         "mem_used_mb": float(v[4]), "mem_total_mb": float(v[5]),
                         "power_w": float(v[6]) if v[6] not in ("[N/A]", "N/A") else None})
    code2, procs = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv,noheader,nounits"])
    apps = [dict(zip(("pid", "name", "mem_mb"), [x.strip() for x in l.split(",")])) for l in procs.strip().splitlines() if l]
    return {"available": True, "gpus": gpus, "compute_processes": apps}


def inspect_disk() -> dict:
    vols = []
    roots = [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")] if os.name == "nt" else ["/"]
    for r in roots:
        try:
            u = shutil.disk_usage(r)
            vols.append({"mount": r, "total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1),
                         "used_pct": round(100 * u.used / u.total, 1)})
        except OSError:
            continue
    return {"volumes": vols}


def inspect_process(top: int = 10) -> dict:
    top = max(1, min(int(top), 50))
    if os.name == "nt":
        rows = _json_ps(f"Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First {top} "
                        f"Id,ProcessName,CPU,WorkingSet64 | ConvertTo-Json")
        return {"processes": [{"pid": r["Id"], "name": r["ProcessName"], "cpu_s": round(r["CPU"] or 0, 1),
                               "mem_mb": round(r["WorkingSet64"] / 1e6, 1)} for r in rows]}
    code, out = _run(["ps", "-eo", "pid,comm,%cpu,rss", "--sort=-rss"])
    rows = [l.split(None, 3) for l in out.strip().splitlines()[1:top + 1]]
    return {"processes": [{"pid": int(a), "name": b, "cpu_pct": float(c), "mem_mb": round(int(d) / 1024, 1)}
                          for a, b, c, d in rows]}


def inspect_network() -> dict:
    if os.name == "nt":
        rows = _json_ps("Get-NetIPAddress | Where-Object { $_.AddressState -eq 'Preferred' } | Select-Object "
                        "InterfaceAlias,IPAddress,AddressFamily | ConvertTo-Json")
        fam = {2: "IPv4", 23: "IPv6"}
        return {"addresses": [{"interface": r["InterfaceAlias"], "ip": r["IPAddress"],
                               "family": fam.get(r["AddressFamily"], r["AddressFamily"])} for r in rows]}
    code, out = _run(["ip", "-brief", "address"])
    return {"addresses": [{"interface": p[0], "state": p[1], "ips": p[2:]} for p in
                          (l.split() for l in out.strip().splitlines()) if p]}


def list_files(path: str = ".", limit: int = 50) -> dict:
    p = Path(path).expanduser().resolve()
    s = str(p).replace("\\", "/")
    if any(f"/{d}" in s for d in PRIVATE_DIRS):
        return {"error": "refused: credential/private directory"}
    if not p.exists():
        return {"error": f"{p} does not exist"}
    items = []
    for c in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[: max(1, min(limit, 500))]:
        try:
            items.append({"name": c.name, "dir": c.is_dir(), "size": None if c.is_dir() else c.stat().st_size})
        except OSError:
            continue
    return {"path": str(p), "items": items}


def inspect_training() -> dict:
    """FriendLM-specific: recent runs, latest metrics, checkpoints, GPU processes (never interrupts training)."""
    import sqlite3
    from krishna.config import CKPT_DIR, STATE_DB
    out = {"runs": [], "checkpoints": []}
    if Path(STATE_DB).exists():
        with sqlite3.connect(STATE_DB) as c:
            for rid, stage, model, status in c.execute("SELECT id,stage,model,status FROM runs ORDER BY id DESC LIMIT 5"):
                last = c.execute("SELECT name, value, step FROM metrics WHERE run_id=? AND name IN "
                                 "('train_loss','val_loss','memory_loss','lm') ORDER BY step DESC LIMIT 2",
                                 (rid,)).fetchall()
                out["runs"].append({"id": rid, "stage": stage, "model": model, "status": status,
                                    "latest": [{"metric": n, "value": round(v, 4), "step": s} for n, v, s in last]})
    for p in sorted(Path(CKPT_DIR).glob("*/best.pt")):
        out["checkpoints"].append({"name": p.parent.name, "mb": round(p.stat().st_size / 1e6, 1)})
    out["gpu"] = inspect_gpu()
    return out


def read_system_logs(n: int = 20) -> dict:
    n = max(1, min(int(n), 200))
    if os.name == "nt":
        rows = _json_ps(f"Get-WinEvent -LogName System -MaxEvents {n} | Select-Object TimeCreated,Id,"
                        f"LevelDisplayName,ProviderName,Message | ConvertTo-Json", timeout=30)
        return {"events": [{"time": str(r.get("TimeCreated")), "id": r.get("Id"), "level": r.get("LevelDisplayName"),
                            "provider": r.get("ProviderName"), "message": (r.get("Message") or "")[:300]} for r in rows]}
    code, out = _run(["journalctl", "-n", str(n), "--no-pager", "-o", "short-iso"])
    return {"events": out.strip().splitlines()}


def validate_command(command: str, shell: str = "powershell") -> dict:
    r = validate(command, shell)
    return {"risk": r.risk, "auto_ok": r.auto_ok, "blocked": r.blocked, "needs_approval": r.needs_approval,
            "segments": [{"command": s.command, "risk": s.risk, "why": s.reason} for s in r.segments],
            "reasons": r.reasons}


def explain_command(command: str, shell: str = "powershell") -> dict:
    r = validate(command, shell)
    table = POWERSHELL if r.shell == "powershell" else BASH
    parts = []
    for s in r.segments:
        key = ALIASES_PS.get(s.command, s.command) if r.shell == "powershell" else s.command
        meaning = table.get(key, BASH.get(key, ("", "", {}, "")))[0] or "not in the knowledge base"
        parts.append({"segment": s.text, "command": s.command, "meaning": meaning, "risk": s.risk, "note": s.reason})
    return {"command": command, "shell": r.shell, "overall_risk": r.risk, "parts": parts,
            "source": "deterministic knowledge base"}


def translate_command(command: str, to: str = "bash") -> dict:
    src = "powershell" if to != "powershell" else "bash"
    words = _words(command)
    if not words:
        return {"error": "empty"}
    name = _cmd_name(words[0])
    if src == "powershell":
        entry = POWERSHELL.get(ALIASES_PS.get(name, name))
    else:
        entry = BASH.get(name)
    if not entry or not entry[3]:
        return {"command": command, "to": to, "translation": None, "note": "no known equivalent"}
    return {"command": command, "to": to, "translation": entry[3],
            "note": "approximate equivalent of the main command; flags/arguments are not translated"}


REGISTRY = {
    "detect_os": (detect_os, {}),
    "inspect_system": (inspect_system, {}),
    "inspect_gpu": (inspect_gpu, {}),
    "inspect_disk": (inspect_disk, {}),
    "inspect_process": (inspect_process, {"top": int}),
    "inspect_network": (inspect_network, {}),
    "list_files": (list_files, {"path": str, "limit": int}),
    "inspect_training": (inspect_training, {}),
    "read_system_logs": (read_system_logs, {"n": int}),
    "validate_command": (validate_command, {"command": str, "shell": str}),
    "explain_command": (explain_command, {"command": str, "shell": str}),
    "translate_command": (translate_command, {"command": str, "to": str}),
}
NEEDS_APPROVAL = {"read_system_logs"}


def call(name: str, approved: bool = False, **kwargs) -> dict:
    """Typed tool call: unknown tools / argument names / types are rejected before anything runs."""
    if name not in REGISTRY:
        return {"error": f"unknown tool {name}"}
    fn, schema = REGISTRY[name]
    bad = [k for k in kwargs if k not in schema]
    if bad:
        return {"error": f"unknown arguments {bad} for {name}"}
    try:
        args = {k: schema[k](v) for k, v in kwargs.items()}
    except (TypeError, ValueError) as e:
        return {"error": f"bad argument type: {e}"}
    if name in NEEDS_APPROVAL and not approved:
        return {"needs_approval": True, "tool": name, "why": "reads private system logs"}
    try:
        return fn(**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
