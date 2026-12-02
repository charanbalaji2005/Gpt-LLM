"""OSIE command dataset from deterministic templates (OSIE 13). SYNTHETIC and labelled as such.

Each template = one intent with several natural-language paraphrases, slot fillers and a command per shell.
Records carry: request, os, shell, command, explanation, risk class (computed by the VALIDATOR, never typed by
hand), side effects, required permission, source="template". `actual_result` is always None: no terminal output
is invented. Held-out split: whole TEMPLATES (not just paraphrases) are kept out of training, so evaluation
measures generalisation to unseen command intents.

Output (chat format, task=code) goes to datasets/raw/code/osie__templates/ and enters the normal pipeline via
`friendlm dataset prepare --only osie/templates --append`.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from krishna.config import RAW_DIR
from krishna.osie.validator import validate

SLOTS = {
    "path": ["C:\\Users\\me\\Documents", "D:\\projects", ".", "logs", "src"],
    "upath": ["~/Documents", "/var/log", ".", "logs", "src"],
    "file": ["notes.txt", "app.log", "config.yaml", "train.py", "README.md"],
    "n": ["5", "10", "20", "3"],
    "proc": ["chrome", "python", "node", "code", "notepad"],
    "host": ["google.com", "8.8.8.8", "github.com", "example.com"],
    "pattern": ["error", "TODO", "import torch", "warning"],
    "pkg": ["git", "python", "nodejs", "htop", "curl"],
    "svc": ["nginx", "docker", "sshd", "spooler"],
    "dir": ["backup", "data", "build", "output"],
}

# (intent, paraphrases, {shell: command template}, explanation, side effects)
TEMPLATES: list[tuple[str, list[str], dict[str, str], str, str]] = [
    ("gpu_status", ["check my GPU temperature and memory", "how hot is my graphics card", "show GPU usage",
                    "is my GPU busy", "what is my GPU memory usage"],
     {"powershell": "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv",
      "bash": "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv"},
     "Queries the NVIDIA driver for GPU name, temperature, utilisation and memory.", "none"),
    ("gpu_processes", ["which programs are using my GPU", "list processes on the GPU", "what is using VRAM"],
     {"powershell": "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv",
      "bash": "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv"},
     "Lists compute processes and their GPU memory.", "none"),
    ("list_files", ["list the files in {path}", "show what is inside {path}", "what files are in {path}"],
     {"powershell": "Get-ChildItem -Path '{path}'", "bash": "ls -la {upath}"},
     "Lists the directory contents.", "none"),
    ("largest_files", ["find the {n} largest files in {path}", "which files take the most space in {path}",
                       "show the biggest files under {path}"],
     {"powershell": "Get-ChildItem -Path '{path}' -Recurse -File | Sort-Object Length -Descending | Select-Object -First {n} FullName,Length",
      "bash": "find {upath} -type f -printf '%s %p\\n' | sort -nr | head -n {n}"},
     "Recursively lists files sorted by size and keeps the largest ones.", "none"),
    ("disk_space", ["how much disk space is free", "check free space on my drives", "is my disk full",
                    "show disk usage"],
     {"powershell": "Get-Volume | Select-Object DriveLetter,FileSystemLabel,SizeRemaining,Size",
      "bash": "df -h"},
     "Shows total and free space per volume.", "none"),
    ("read_file", ["show the contents of {file}", "print {file}", "open {file} in the terminal"],
     {"powershell": "Get-Content -Path '{file}'", "bash": "cat {file}"},
     "Prints the file.", "none"),
    ("tail_file", ["show the last {n} lines of {file}", "what are the final {n} lines in {file}"],
     {"powershell": "Get-Content -Path '{file}' -Tail {n}", "bash": "tail -n {n} {file}"},
     "Prints the last lines of the file.", "none"),
    ("search_text", ["search for '{pattern}' in {file}", "find lines containing {pattern} in {file}",
                     "grep {pattern} in {file}"],
     {"powershell": "Select-String -Path '{file}' -Pattern '{pattern}'", "bash": "grep -n '{pattern}' {file}"},
     "Prints matching lines with line numbers.", "none"),
    ("top_memory", ["which processes use the most memory", "show the top {n} memory hungry processes",
                    "what is eating my RAM"],
     {"powershell": "Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First {n} Id,ProcessName,WorkingSet64",
      "bash": "ps -eo pid,comm,rss --sort=-rss | head -n {n}"},
     "Lists processes sorted by memory use.", "none"),
    ("top_cpu", ["which processes use the most CPU", "show the top {n} CPU processes", "what is slowing down my PC"],
     {"powershell": "Get-Process | Sort-Object CPU -Descending | Select-Object -First {n} Id,ProcessName,CPU",
      "bash": "ps -eo pid,comm,%cpu --sort=-%cpu | head -n {n}"},
     "Lists processes sorted by CPU time.", "none"),
    ("find_process", ["is {proc} running", "find the {proc} process", "show me the {proc} processes"],
     {"powershell": "Get-Process -Name '{proc}' -ErrorAction SilentlyContinue", "bash": "pgrep -a {proc}"},
     "Looks for running processes by name.", "none"),
    ("kill_process", ["stop {proc}", "kill the {proc} process", "close all {proc} processes"],
     {"powershell": "Stop-Process -Name '{proc}'", "bash": "pkill {proc}"},
     "Terminates the named processes. Unsaved work in them is lost.", "terminates processes"),
    ("ip_address", ["what is my IP address", "show my network addresses", "list my IP configuration"],
     {"powershell": "Get-NetIPAddress | Select-Object InterfaceAlias,IPAddress,AddressFamily", "bash": "ip -brief address"},
     "Lists the IP addresses of each network interface.", "none"),
    ("ping_host", ["check if {host} is reachable", "ping {host}", "test my connection to {host}"],
     {"powershell": "Test-Connection -ComputerName {host} -Count 4", "bash": "ping -c 4 {host}"},
     "Sends four echo requests and reports latency.", "network traffic"),
    ("dns_lookup", ["look up the DNS of {host}", "resolve {host}", "what IP does {host} have"],
     {"powershell": "Resolve-DnsName {host}", "bash": "dig +short {host}"},
     "Queries DNS for the host's addresses.", "network traffic"),
    ("open_ports", ["which ports are listening", "show open network connections", "list listening ports"],
     {"powershell": "Get-NetTCPConnection -State Listen | Select-Object LocalAddress,LocalPort,OwningProcess",
      "bash": "ss -tlnp"},
     "Lists listening TCP sockets.", "none"),
    ("system_info", ["show my system information", "what OS and hardware do I have", "describe this computer"],
     {"powershell": "Get-ComputerInfo -Property OsName,OsVersion,CsProcessors,CsTotalPhysicalMemory",
      "bash": "uname -a && lscpu | head -n 15"},
     "Shows OS version and CPU/memory details.", "none"),
    ("uptime", ["how long has my computer been on", "show the uptime", "when did the system boot"],
     {"powershell": "(Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime", "bash": "uptime -p"},
     "Time since the last boot.", "none"),
    ("services", ["list running services", "which services are running", "show active services"],
     {"powershell": "Get-Service | Where-Object { $_.Status -eq 'Running' }",
      "bash": "systemctl list-units --type=service --state=running"},
     "Lists services that are currently running.", "none"),
    ("restart_service", ["restart the {svc} service", "restart {svc}"],
     {"powershell": "Restart-Service -Name '{svc}'", "bash": "sudo systemctl restart {svc}"},
     "Restarts a system service (administrator rights).", "service interruption"),
    ("make_dir", ["create a folder called {dir}", "make a new directory {dir}", "mkdir {dir}"],
     {"powershell": "New-Item -ItemType Directory -Name '{dir}'", "bash": "mkdir -p {dir}"},
     "Creates the directory.", "creates a directory"),
    ("copy_file", ["copy {file} into {dir}", "make a copy of {file} in {dir}"],
     {"powershell": "Copy-Item -Path '{file}' -Destination '{dir}'", "bash": "cp {file} {dir}/"},
     "Copies the file.", "creates a file"),
    ("delete_file", ["delete {file}", "remove the file {file}"],
     {"powershell": "Remove-Item -Path '{file}'", "bash": "rm {file}"},
     "Deletes the file permanently (not to the recycle bin).", "deletes data"),
    ("install_pkg", ["install {pkg}", "how do I install {pkg}", "set up {pkg} on this machine"],
     {"powershell": "winget install --id {pkg} -e", "bash": "sudo apt install -y {pkg}"},
     "Installs the package with the system package manager.", "installs software"),
    ("python_version", ["which python version do I have", "check my python version", "is python installed"],
     {"powershell": "python --version", "bash": "python3 --version"},
     "Prints the Python version.", "none"),
    ("pip_list", ["list installed python packages", "which pip packages are installed", "show pip packages"],
     {"powershell": "python -m pip list", "bash": "python3 -m pip list"},
     "Lists installed Python packages.", "none"),
    ("cuda_torch", ["does pytorch see my GPU", "check if CUDA works in pytorch", "is torch using cuda"],
     {"powershell": "python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"",
      "bash": "python3 -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""},
     "Prints the PyTorch version and whether CUDA is available.", "runs Python"),
    ("git_status", ["show my git status", "what changed in this repo", "which files did I modify"],
     {"powershell": "git status --short", "bash": "git status --short"},
     "Lists modified, staged and untracked files.", "none"),
    ("git_log", ["show the last {n} commits", "git history", "recent commits"],
     {"powershell": "git log --oneline -n {n}", "bash": "git log --oneline -n {n}"},
     "Shows recent commit messages.", "none"),
    ("count_lines", ["count the lines in {file}", "how many lines does {file} have"],
     {"powershell": "(Get-Content -Path '{file}' | Measure-Object -Line).Lines", "bash": "wc -l {file}"},
     "Counts lines in the file.", "none"),
    ("env_path", ["show my PATH", "what is in my PATH variable"],
     {"powershell": "$env:Path -split ';'", "bash": "echo $PATH | tr ':' '\\n'"},
     "Prints each PATH directory on its own line.", "none"),
    ("docker_ps", ["list running containers", "which docker containers are running"],
     {"powershell": "docker ps", "bash": "docker ps"},
     "Lists running Docker containers.", "none"),
    ("zip_dir", ["zip the folder {dir}", "compress {dir} into an archive"],
     {"powershell": "Compress-Archive -Path '{dir}' -DestinationPath '{dir}.zip'", "bash": "zip -r {dir}.zip {dir}"},
     "Creates a zip archive of the folder.", "creates a file"),
    ("event_errors", ["show recent system errors", "any errors in the system log"],
     {"powershell": "Get-WinEvent -LogName System -MaxEvents 20 | Where-Object { $_.LevelDisplayName -eq 'Error' }",
      "bash": "journalctl -p err -n 20 --no-pager"},
     "Shows recent error-level system log entries (may contain private information).", "none"),
]
HELD_OUT = {"zip_dir", "count_lines", "dns_lookup", "uptime", "pip_list"}       # unseen intents for evaluation


def _fill(text: str, values: dict) -> str:
    for k, v in values.items():
        text = text.replace("{" + k + "}", v)
    return text


def generate(per_template: int = 30, seed: int = 0) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train, test = [], []
    for intent, phrases, cmds, expl, effects in TEMPLATES:
        seen = set()
        for _ in range(per_template * 3):
            if len(seen) >= per_template:
                break
            shell = rng.choice(list(cmds))
            vals = {k: rng.choice(v) for k, v in SLOTS.items()}
            if shell == "bash":
                vals["path"] = vals["upath"]
            phrase = _fill(rng.choice(phrases), vals)
            cmd = _fill(cmds[shell], vals)
            key = (shell, phrase, cmd)
            if key in seen:
                continue
            seen.add(key)
            v = validate(cmd, shell)
            rec = {"request": phrase, "os": "Windows" if shell == "powershell" else "Linux", "shell": shell,
                   "command": cmd, "explanation": expl, "risk": v.risk, "side_effects": effects,
                   "permission": "approval" if not v.auto_ok else "read-only", "intent": intent,
                   "source": "template", "actual_result": None}
            rec["messages"] = [{"role": "user", "content": f"[{shell}] {phrase}"},
                               {"role": "assistant", "content": f"```{shell}\n{cmd}\n```\n{expl} Risk: {v.risk}."}]
            (test if intent in HELD_OUT else train).append(rec)
    return train, test


def write(out_dir: Path | None = None, per_template: int = 30) -> dict:
    out_dir = Path(out_dir or RAW_DIR / "code" / "osie__templates")
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = generate(per_template)
    (out_dir / "osie_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train),
                                              encoding="utf-8")
    eval_dir = out_dir.parent.parent.parent / "eval" / "osie"            # NOT under raw/: never trained on
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "osie_test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in test),
                                              encoding="utf-8")
    digest = hashlib.sha256(json.dumps(TEMPLATES).encode()).hexdigest()[:12]
    return {"train": len(train), "test": len(test), "templates": len(TEMPLATES), "held_out_intents": sorted(HELD_OUT),
            "template_hash": digest, "train_file": str(out_dir / "osie_train.jsonl"),
            "test_file": str(eval_dir / "osie_test.jsonl")}
