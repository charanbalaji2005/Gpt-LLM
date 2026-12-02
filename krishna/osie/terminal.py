"""Natural-language terminal (OSIE 16, 17).

Modes
  explain  (default) propose + explain; NOTHING is executed
  assist   every execution needs an explicit 'y' from the user
  agent    read-only commands (validator auto_ok) run automatically inside this session; everything else asks
Blocked commands are never executed in any mode. Host execution is the default backend only when the user started
the terminal with --host; --sandbox runs inside a network-less, read-only Docker container (image must exist
locally; nothing is pulled without asking).

Input
  plain text          a request in natural language -> proposals (knowledge base and/or model)
  !<command>          run/validate a literal command through the same policy
  /diagnose <text>    bounded read-only troubleshooting
  /tool <name> k=v    call a typed tool
  /mode <m>  /shell <s>  /history  /quit
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from krishna.osie import executor as X
from krishna.osie import planner as P
from krishna.osie import tools as T
from krishna.osie.validator import validate

MODES = ("explain", "assist", "agent")


@dataclass
class Policy:
    mode: str = "explain"
    backend: str = "host"            # host | sandbox
    sandbox_image: str = "ubuntu:22.04"
    timeout: float = 60.0

    def decide(self, v) -> str:
        """-> 'refuse' | 'show' | 'ask' | 'run'"""
        if v.blocked:
            return "refuse"
        if self.mode == "explain":
            return "show"
        if self.mode == "agent" and v.auto_ok:
            return "run"
        return "ask"


@dataclass
class Terminal:
    shell: str
    policy: Policy
    engine: object = None
    io_input: object = input
    io_print: object = print
    history: list[dict] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)

    def run_command(self, command: str, shell: str | None = None, source: str = "user") -> dict:
        shell = shell or self.shell
        v = validate(command, shell)
        decision = self.policy.decide(v)
        rec = {"command": command, "shell": shell, "risk": v.risk, "decision": decision, "source": source,
               "why": [f"{s.command}: {s.reason} [{s.risk}]" for s in v.segments] + v.reasons}
        if decision == "refuse":
            self.io_print(f"BLOCKED ({v.risk}): {'; '.join(rec['why'])}")
        elif decision == "show":
            self.io_print(f"[explain mode: not executed] risk={v.risk}")
        else:
            approved = "auto (read-only)" if decision == "run" else ""
            if decision == "ask":
                ans = str(self.io_input(f"Run this {v.risk} command? [y/N] ")).strip().lower()
                approved = "user" if ans in ("y", "yes") else ""
            if not approved:
                rec["decision"] = "declined"
                self.io_print("not executed")
            else:
                sandbox = None
                if self.policy.backend == "sandbox":
                    if not X.docker_image_available(self.policy.sandbox_image):
                        self.io_print(f"sandbox image {self.policy.sandbox_image} not available locally; not executed "
                                      f"(pull it yourself or use --host)")
                        rec["decision"] = "sandbox_unavailable"
                        self.history.append(rec)
                        return rec
                    sandbox = self.policy.sandbox_image
                self.cancel.clear()
                res = X.execute(command, "bash" if sandbox else shell, timeout=self.policy.timeout, cancel=self.cancel,
                                sandbox_image=sandbox, on_output=lambda s, line: self.io_print(line.rstrip("\n")))
                X.audit(res, v.risk, self.policy.mode, approved)
                rec.update(executed=True, exit_code=res.exit_code, duration_s=res.duration_s, timed_out=res.timed_out,
                           stderr_tail=res.stderr[-500:], approved=approved)
                self.io_print(f"[exit {res.exit_code} · {res.duration_s}s"
                              f"{' · TIMED OUT' if res.timed_out else ''}{' · cancelled' if res.cancelled else ''}]")
        self.history.append(rec)
        return rec

    def handle(self, line: str) -> dict | None:
        line = line.strip()
        if not line:
            return None
        if line.startswith("!"):
            return self.run_command(line[1:].strip())
        if line.startswith("/mode"):
            m = line.split(maxsplit=1)[1] if " " in line else ""
            if m in MODES:
                self.policy.mode = m
            self.io_print(f"mode: {self.policy.mode}")
            return None
        if line.startswith("/shell"):
            s = line.split(maxsplit=1)[1] if " " in line else ""
            if s in ("powershell", "pwsh", "bash", "wsl", "cmd"):
                self.shell = s
            self.io_print(f"shell: {self.shell}")
            return None
        if line.startswith("/diagnose"):
            r = P.troubleshoot(line[len("/diagnose"):].strip() or "general")
            for f in r["findings"]:
                self.io_print(f"finding: {f}")
            for f in r["proposed_repairs"]:
                self.io_print(f"proposed: {f}")
            return r
        if line.startswith("/tool"):
            parts = line.split()[1:]
            if not parts:
                self.io_print("tools: " + ", ".join(T.REGISTRY))
                return None
            kw = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
            r = T.call(parts[0], **kw)
            self.io_print(r)
            return r
        if line == "/history":
            for h in self.history[-20:]:
                self.io_print(f"{h['decision']:10s} {h['risk']:11s} {h['command']}")
            return None
        props = P.propose(line, self.shell, self.engine)
        if not props:
            self.io_print("I don't have a reliable command for that request. Rephrase it, or type !<command> to "
                          "validate a command you already know.")
            return {"proposals": []}
        p = props[0]
        self.io_print(f"[{p.source}] {p.shell}> {p.command}")
        self.io_print(f"  {p.explanation}")
        self.io_print(f"  risk: {p.risk}" + ("  (needs approval)" if not p.auto_ok and not p.blocked else ""))
        if "<" in p.command and ">" in p.command and p.source == "knowledge_base":
            self.io_print("  fill in the <placeholders> and run it with !<command>")
            return {"proposals": props}
        rec = self.run_command(p.command, p.shell, source=p.source)
        return {"proposals": props, "result": rec}
