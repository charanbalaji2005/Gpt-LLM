"""Deterministic command safety engine (OSIE section 11). Independent of the neural model.

validate(command, shell) parses the FULL structure, not keywords:
  * statements split on ; && || newlines (and & in bash), pipelines on |, all quote/escape aware
  * nested code is extracted and validated recursively: $( ... ), `...`, PowerShell { script blocks }
  * wrappers are looked through: sudo X, xargs X, nohup X, time X, env X, & X (PowerShell call operator)
  * redirections > >> to files are writes (reversible); to raw devices are blocked
  * piping INTO an interpreter (| sh, | bash, | iex, | powershell) is remote code execution: blocked
  * sensitive patterns (credential stores, encoded commands, security-control disabling, rm -rf /) apply anywhere
  * unknown commands are never read-only: they need approval
Result: overall risk = the most severe segment; auto_ok only if EVERYTHING is read_only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from krishna.osie.knowledge import ALIASES_PS, BASH, POWERSHELL, RISK_ORDER, SENSITIVE_PATTERNS, worst

INTERPRETERS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "python", "python3", "perl", "ruby", "node", "powershell",
                "pwsh", "cmd", "iex", "invoke-expression"}
WRAPPERS = {"sudo": "privileged", "doas": "privileged", "xargs": None, "nohup": None, "time": None, "env": None,
            "nice": None, "timeout": None, "watch": None, "exec": None, "command": None, "builtin": None}


@dataclass
class Segment:
    text: str
    command: str
    risk: str
    reason: str


@dataclass
class ValidationResult:
    command: str
    shell: str
    risk: str
    segments: list[Segment] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.risk == "blocked"

    @property
    def auto_ok(self) -> bool:
        return self.risk == "read_only" and all(s.risk == "read_only" for s in self.segments)

    @property
    def needs_approval(self) -> bool:
        return not self.auto_ok and not self.blocked


# ---------------------------------------------------------------- lexing
def _split_top(text: str, shell: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Split into (separator_before, piece) at top level; returns pieces and nested code bodies.
    Separators: ';' '&&' '||' '\\n' '&' (bash) and '|' (pipe). Nested: $( ), ` `, { } (PowerShell)."""
    pieces, nested = [], []
    buf, sep = [], ""
    i, n = 0, len(text)
    quote = None
    esc_char = "`" if shell == "powershell" else "\\"

    def flush(next_sep):
        nonlocal buf, sep
        pieces.append((sep, "".join(buf).strip()))
        buf, sep = [], next_sep

    while i < n:
        c = text[i]
        if quote:
            if c == esc_char and quote == '"' and i + 1 < n:
                buf += [c, text[i + 1]]
                i += 2
                continue
            if c == "$" and i + 1 < n and text[i + 1] == "(" and quote == '"':     # substitution inside "..."
                j, body = _matching(text, i + 1, "(", ")")
                nested.append(body)
                buf.append(text[i:j + 1])
                i = j + 1
                continue
            if c == quote:
                quote = None
            buf.append(c)
            i += 1
            continue
        if c in ("'", '"'):
            quote = c
            buf.append(c)
            i += 1
            continue
        if c == esc_char and i + 1 < n:
            buf += [c, text[i + 1]]
            i += 2
            continue
        if c == "$" and i + 1 < n and text[i + 1] == "(":
            j, body = _matching(text, i + 1, "(", ")")
            nested.append(body)
            buf.append(text[i:j + 1])
            i = j + 1
            continue
        if c == "`" and shell != "powershell":
            j = text.find("`", i + 1)
            j = n if j < 0 else j
            nested.append(text[i + 1:j])
            buf.append(text[i:j + 1])
            i = j + 1
            continue
        if c == "{" and shell == "powershell":
            j, body = _matching(text, i, "{", "}")
            nested.append(body)
            buf.append(text[i:j + 1])
            i = j + 1
            continue
        two = text[i:i + 2]
        if two in ("&&", "||"):
            flush(two)
            i += 2
            continue
        if c in (";", "\n"):
            flush(c)
            i += 1
            continue
        if c == "|":
            flush("|")
            i += 1
            continue
        if c == "&" and shell != "powershell" and not (i > 0 and text[i - 1] in "<>") and two != "&>":
            flush("&")
            i += 1
            continue
        buf.append(c)
        i += 1
    flush("")
    return [(s, p) for s, p in pieces if p], nested


def _matching(text: str, start: int, open_c: str, close_c: str) -> tuple[int, str]:
    depth, i, quote = 0, start, None
    while i < len(text):
        c = text[i]
        if quote:
            if c == quote:
                quote = None
        elif c in ("'", '"'):
            quote = c
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i, text[start + 1:i]
        i += 1
    return len(text) - 1, text[start + 1:]


def _words(piece: str) -> list[str]:
    return re.findall(r"""'[^']*'|"[^"]*"|\S+""", piece)


def _cmd_name(word: str) -> str:
    w = word.strip("'\"").replace("\\", "/").split("/")[-1].lower()
    return w[:-4] if w.endswith(".exe") else w


# ---------------------------------------------------------------- classification
def _classify_piece(piece: str, shell: str, after_pipe: bool) -> Segment:
    words = _words(piece)
    redirect_risk, redirect_reason = "read_only", ""
    clean = []
    k = 0
    while k < len(words):                                        # strip redirections, judge their targets
        w = words[k]
        m = re.match(r"^(\d?>>?|&>|>\|)(.*)$", w)
        if m and not w.startswith("2>&1"):
            target = m.group(2) or (words[k + 1] if k + 1 < len(words) else "")
            k += 1 if m.group(2) else 2
            t = target.strip("'\"").lower()
            if t in ("/dev/null", "$null", "nul") or t.startswith("&"):
                continue
            if re.match(r"/dev/(sd|nvme|hd|mmcblk)", t):
                redirect_risk, redirect_reason = "blocked", f"writes to raw device {target}"
            else:
                redirect_risk, redirect_reason = worst(redirect_risk, "reversible"), f"writes file {target}"
            continue
        if w.startswith("<"):
            k += 1 if len(w) > 1 else 2
            continue
        clean.append(w)
        k += 1
    if not clean:
        return Segment(piece, "", redirect_risk, redirect_reason or "redirection only")
    # bash env assignments
    while shell != "powershell" and clean and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", clean[0]):
        clean = clean[1:]
    if shell == "powershell" and clean and clean[0] in ("&", "."):
        clean = clean[1:]
    if not clean:
        return Segment(piece, "", redirect_risk, redirect_reason or "assignment")
    first = clean[0]
    if shell == "powershell" and (first.startswith("$") or first.startswith("(") or first.startswith("[")
                                  or re.match(r"^['\"\d-]", first)):
        risk = "read_only"
        reason = "expression"
        if re.search(r"\.(Delete|Kill|Remove|Terminate|Invoke|Create)\w*\(", piece, re.I):
            risk, reason = "destructive", "method call with side effects"
        return Segment(piece, first, worst(risk, redirect_risk), "; ".join(x for x in (reason, redirect_reason) if x))
    name = _cmd_name(first)
    rest = " ".join(clean[1:])
    if name in WRAPPERS and rest.strip():                        # look through wrappers (bare `env` lists secrets)
        inner = _classify_piece(rest, shell, after_pipe) if rest else Segment(piece, name, "read_only", "")
        base = WRAPPERS[name] or "read_only"
        return Segment(piece, f"{name} {inner.command}".strip(), worst(worst(base, inner.risk), redirect_risk),
                       f"{name} wrapper; {inner.reason}" + (f"; {redirect_reason}" if redirect_reason else ""))
    if after_pipe and name in INTERPRETERS:
        return Segment(piece, name, "blocked", "pipes data into an interpreter (remote code execution)")
    table = POWERSHELL if shell == "powershell" else BASH
    key = ALIASES_PS.get(name, name) if shell == "powershell" else name
    if key not in table and shell == "powershell" and name in BASH:   # native exe called from PowerShell
        table, key = BASH, name
    if key in INTERPRETERS and key not in table:
        risk, reason = "reversible", f"runs a {key} script/command (needs approval)"
    elif key not in table:
        risk, reason = "reversible", f"unknown command '{name}': requires approval"
    else:
        meaning, base, flags, _ = table[key]
        risk, reason = base, meaning
        low = " " + rest.lower() + " "
        hits = [(f, r) for f, r in flags.items()
                if re.search(r"(?<![\w-])" + re.escape(f.lower()) + r"(?![\w])", low)]
        raising = [(f, r) for f, r in hits if r != "read_only"]
        if raising:                                              # risk-raising flags only make it worse
            for f, r in raising:
                risk = worst(risk, r)
            reason = f"{meaning} ({', '.join(f for f, _ in raising)})"
        elif base == "reversible" and any(r == "read_only" for _, r in hits):
            risk, reason = "read_only", f"{meaning} (query flag)"   # e.g. python --version, unzip -l
    return Segment(piece, name, worst(risk, redirect_risk), reason + (f"; {redirect_reason}" if redirect_reason else ""))


def validate(command: str, shell: str = "bash", _depth: int = 0) -> ValidationResult:
    shell = "powershell" if shell in ("powershell", "pwsh", "ps") else ("bash" if shell != "cmd" else "cmd")
    res = ValidationResult(command, shell, "read_only")
    if not command.strip():
        res.reasons.append("empty command")
        return res
    for pat, risk in SENSITIVE_PATTERNS:
        if re.search(pat, command, re.I):
            res.risk = worst(res.risk, risk)
            res.reasons.append(f"sensitive pattern ({risk}): /{pat[:40]}/")
    pieces, nested = _split_top(command, "powershell" if shell == "powershell" else "bash")
    for sep, piece in pieces:
        seg = _classify_piece(piece, shell if shell != "cmd" else "powershell", after_pipe=sep == "|")
        res.segments.append(seg)
        res.risk = worst(res.risk, seg.risk)
    if _depth < 4:
        for body in nested:
            if body.strip():
                sub = validate(body, shell, _depth + 1)
                res.risk = worst(res.risk, sub.risk)
                res.segments += sub.segments
                res.reasons += [f"nested: {r}" for r in sub.reasons]
    return res
