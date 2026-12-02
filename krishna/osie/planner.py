"""Natural language -> command proposals (OSIE 2, 10).

Two sources, always labelled:
  model           FriendLM generates "```shell\\ncommand\\n```" for "[shell] request" (after it was trained on the OSIE
                  data; the checkpoint must say so in extra["osie"]). The command is validated before display.
  knowledge_base  deterministic retrieval over the template intents (token overlap with every paraphrase); slots
                  are filled from the request (numbers, quoted paths, hosts, known process/package names). Used while
                  the neural command model is untrained, and as a cross-check.
If nothing matches well enough the planner says so; it never invents a command to look capable.

troubleshoot(): bounded read-only diagnostic loop for gpu / disk / memory / network / python / training problems:
inspect -> measure -> findings -> PROPOSED repairs (repairs are never executed by the loop itself).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from krishna.osie import tools as T
from krishna.osie.dataset import SLOTS, TEMPLATES, _fill
from krishna.osie.validator import validate

_TOK = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "my", "me", "in", "of", "is", "to", "do", "i", "how", "what", "show", "which", "on", "for",
        "this", "are", "it", "can", "you", "please", "with", "all"}


@dataclass
class Proposal:
    command: str
    shell: str
    source: str
    explanation: str
    risk: str
    auto_ok: bool
    blocked: bool
    score: float = 0.0
    intent: str = ""
    validation: dict = field(default_factory=dict)


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall(s.lower()) if t not in STOP}


def _extract_slots(text: str) -> dict:
    vals = {}
    m = re.search(r"\b(\d{1,4})\b", text)
    if m:
        vals["n"] = m.group(1)
    q = re.search(r"['\"]([^'\"]+)['\"]", text)
    m = re.search(r"([A-Za-z]:\\[^\s'\"]*|~?/[^\s'\"]*|\b[\w.-]+\.(?:txt|log|py|yaml|yml|json|md|csv|cfg|ini)\b)", text)
    if m:
        p = m.group(1)
        vals["file" if "." in p.split("\\")[-1].split("/")[-1] else "path"] = p
        vals.setdefault("upath", p)
    if q:
        vals.setdefault("pattern", q.group(1))
    m = re.search(r"\b((?:[a-z0-9-]+\.)+[a-z]{2,}|\d{1,3}(?:\.\d{1,3}){3})\b", text, re.I)
    if m and not re.search(r"\.(txt|log|py|yaml|json|md|csv)$", m.group(1)):
        vals["host"] = m.group(1)
    for key in ("proc", "pkg", "svc", "dir"):
        for v in SLOTS[key]:
            if re.search(rf"\b{re.escape(v)}\b", text, re.I):
                vals.setdefault(key, v)
    m = re.search(r"(?:folder|directory|dir)\s+(?:called\s+|named\s+)?([\w.-]+)", text, re.I)
    if m:
        vals["dir"] = m.group(1)
    return vals


def kb_propose(request: str, shell: str, k: int = 1, min_score: float = 0.34) -> list[Proposal]:
    q = _toks(request)
    if not q:
        return []
    scored = []
    for intent, phrases, cmds, expl, _ in TEMPLATES:
        sh = "bash" if shell == "wsl" else ("powershell" if shell in ("pwsh", "cmd") else shell)
        if sh not in cmds:
            continue
        best = 0.0
        for ph in phrases:
            p = _toks(re.sub(r"\{\w+\}", "", ph))
            if p:
                best = max(best, len(q & p) / len(q | p) + 0.25 * len(q & p) / len(p))
        scored.append((best, intent, cmds[sh], expl, sh))
    scored.sort(reverse=True)
    out = []
    vals = _extract_slots(request)
    for score, intent, tmpl, expl, sh in scored[:k]:
        if score < min_score:
            continue
        missing = [s for s in re.findall(r"\{(\w+)\}", tmpl) if s not in vals]
        filled = _fill(tmpl, {**{s: f"<{s}>" for s in missing}, **vals})
        v = validate(filled, sh)
        out.append(Proposal(filled, sh, "knowledge_base", expl + (f" (fill in: {', '.join(missing)})" if missing else ""),
                            v.risk, v.auto_ok and not missing, v.blocked, round(score, 3), intent,
                            T.validate_command(filled, sh)))
    return out


def model_propose(engine, request: str, shell: str) -> list[Proposal]:
    """Neural proposal (only when the checkpoint was trained with OSIE data)."""
    if engine is None or engine.model is None or not getattr(engine, "osie_trained", False):
        return []
    text, _ = engine._generate(f"[{shell}] {request}", "code", None, None)
    m = re.search(r"```(?:\w+)?\n(.*?)```", text, re.S)
    cmd = (m.group(1) if m else text.splitlines()[0] if text else "").strip()
    if not cmd:
        return []
    v = validate(cmd, shell)
    return [Proposal(cmd, shell, "model", text[m.end():].strip() if m else "", v.risk, v.auto_ok, v.blocked,
                     validation=T.validate_command(cmd, shell))]


def propose(request: str, shell: str, engine=None) -> list[Proposal]:
    return model_propose(engine, request, shell) + kb_propose(request, shell)


# ---------------------------------------------------------------- troubleshooting
PLAYBOOK_KEYS = {
    "gpu": ("gpu", "cuda", "vram", "graphics", "nvidia", "oom", "out of memory"),
    "disk": ("disk", "space", "storage", "drive", "full"),
    "memory": ("ram", "memory", "slow", "lag", "freez"),
    "network": ("internet", "wifi", "wi-fi", "network", "connect", "dns", "offline"),
    "python": ("python", "pip", "module", "import", "venv", "package"),
    "training": ("training", "train", "loss", "checkpoint", "friendlm", "model"),
}


def classify_problem(text: str) -> list[str]:
    low = text.lower()
    hits = [k for k, words in PLAYBOOK_KEYS.items() if any(w in low for w in words)]
    return hits or ["memory", "disk"]


def troubleshoot(problem: str, max_steps: int = 6) -> dict:
    """Bounded, read-only. Every finding is computed from MEASURED tool output with explicit thresholds."""
    steps, findings, repairs = [], [], []
    for area in classify_problem(problem):
        if len(steps) >= max_steps:
            break
        if area == "gpu" or area == "training":
            g = T.call("inspect_gpu")
            steps.append(("inspect_gpu", g))
            for gpu in g.get("gpus", []):
                used = gpu["mem_used_mb"] / max(1.0, gpu["mem_total_mb"])
                if used > 0.9:
                    findings.append(f"GPU memory {gpu['mem_used_mb']:.0f}/{gpu['mem_total_mb']:.0f} MB ({used:.0%}) in use")
                    repairs.append("close other GPU programs (see compute_processes) or reduce --batch / use --grad-ckpt")
                if gpu["temp_c"] >= 85:
                    findings.append(f"GPU temperature {gpu['temp_c']:.0f} C (>= 85 C)")
                    repairs.append("improve cooling / lower the power limit; training may throttle")
            if not g.get("available"):
                findings.append("nvidia-smi not available: NVIDIA driver missing or not on PATH")
        if area == "training":
            t = T.call("inspect_training")
            steps.append(("inspect_training", {k: t[k] for k in ("runs", "checkpoints")}))
            stuck = [r for r in t["runs"] if r["status"] == "running"]
            if stuck:
                findings.append(f"{len(stuck)} run(s) marked 'running' in the tracker (may be crashed or still active)")
        if area == "disk":
            d = T.call("inspect_disk")
            steps.append(("inspect_disk", d))
            for v in d.get("volumes", []):
                if v["used_pct"] > 90:
                    findings.append(f"{v['mount']} is {v['used_pct']}% full ({v['free_gb']} GB free)")
                    repairs.append("find the largest files: 'find the 20 largest files in <folder>' (read-only), then "
                                   "delete or move what you no longer need (needs your approval)")
        if area == "memory":
            s = T.call("inspect_system")
            p = T.call("inspect_process", top=5)
            steps += [("inspect_system", s), ("inspect_process", p)]
            if s.get("ram_gb") and s.get("free_ram_gb") is not None and s["free_ram_gb"] / s["ram_gb"] < 0.15:
                findings.append(f"free RAM {s['free_ram_gb']} of {s['ram_gb']} GB (< 15%)")
                top = ", ".join(f"{x['name']} {x['mem_mb']:.0f} MB" for x in p.get("processes", [])[:3])
                repairs.append(f"largest processes: {top}; close what you do not need")
        if area == "network":
            n = T.call("inspect_network")
            steps.append(("inspect_network", n))
            v4 = [a for a in n.get("addresses", []) if a.get("family") == "IPv4" and not str(a.get("ip", "")).startswith("127.")]
            if not v4 and n.get("addresses") is not None:
                findings.append("no non-loopback IPv4 address: the adapter is not connected / no DHCP lease")
                repairs.append("check Wi-Fi/Ethernet is enabled; then test reachability with 'ping 8.8.8.8' (approval)")
        if area == "python":
            steps.append(("python", {"note": "proposed read-only checks: 'which python version do I have', "
                                             "'list installed python packages', 'does pytorch see my GPU'"}))
    return {"problem": problem, "areas": classify_problem(problem), "steps": steps[:max_steps],
            "findings": findings or ["no threshold exceeded in the measured data"], "proposed_repairs": repairs,
            "note": "read-only diagnostics; repairs are proposals and need your approval to run"}
