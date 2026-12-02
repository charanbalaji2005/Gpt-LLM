# Operating System Intelligence Engine (OSIE): spec as provided by the user

Relayed by session friendlm-d8 on 2026-12-02 (examples and tables slightly condensed by the relay). Status and
implementation notes are in `docs/PROGRESS.md`. Queued behind Stage 0; section 20 says not to interrupt dataset
processing or foundation training.

## Overview
Add an OSIE to FriendLM so the model can understand, generate, explain, execute and debug Linux and Windows
PowerShell commands, working as a natural-language terminal assistant (AI system administrator).

Capability table (Linux | Windows PowerShell): file management (ls, cp, mv | Get-ChildItem, Copy-Item); process
management (ps, top, kill | Get-Process, Stop-Process); network diagnostics (ip, ping, ss | Get-NetIPAddress,
Test-NetConnection); system information (uname, lscpu | Get-ComputerInfo); disk management (df, du, lsblk | Get-Disk,
Get-Volume); GPU monitoring (nvidia-smi); package management (apt, dnf | winget); scripting (Bash | PowerShell);
development (Git, Docker, Python); error diagnosis.

Illustrative examples (not real output): "Check my GPU temperature and memory." -> proposes
`nvidia-smi --query-gpu=name,temperature.gpu,memory.used,memory.total --format=csv` and, after authorized execution,
explains the actual readings. "Why is my Linux Wi-Fi not connecting?" -> proposes `nmcli device status`,
`nmcli radio wifi`, `ip addr`, `rfkill list`, analyzes results before suggesting repairs.

## Requirements (sections 1-20)
1. Cross-platform: Windows 10/11, PowerShell 5.1 and 7, Bash, Zsh, Ubuntu, Debian, Fedora, Arch, WSL/WSL2, Docker,
   authorized remote Linux servers. Detect the actual OS, shell, shell version, distribution, installed tools and
   environment. No Linux commands for PowerShell unless WSL is explicitly selected.
2. Neural command intelligence connected to KNB, ANCF, HCCE and RLRE: NL->command, command->explanation, syntax
   understanding, argument prediction, cross-OS translation, error correction, multi-step planning, terminal output
   comprehension, troubleshooting, script generation. Shared representations + lightweight heads; not exclusively
   hard-coded mappings.
3. Execution engine: subprocess + platform adapters; stdout, stderr, exit codes, duration, streaming, working dirs,
   env vars, Unicode-safe output, cancellation, timeouts, process-tree termination, sessions. Argument arrays and
   shell=False where practical; explicit validated shell adapter otherwise. Never pass unrestricted generated text
   into an elevated shell.
4. Persistent terminal sessions: PTY (Linux), ConPTY (Windows), WebSocket streaming, per-session working dirs,
   history, isolation, resizing, interactive processes.
5. OS knowledge: file systems, permissions, users/groups, processes/threads, services, CPU/RAM/GPU, disks, network,
   DNS, IPs, firewalls, env vars, packages, logs, virtualization, containers, configuration.
6. Linux commands: ls, cd, pwd, mkdir, touch, cp, mv, rm, find, grep, cat, head, tail, less, awk, sed, cut, sort,
   uniq, chmod, chown, stat, ps, top, htop, kill, free, df, du, lsblk, uname, lscpu, uptime, ip, ss, ping, curl,
   wget, systemctl, journalctl, apt, dnf, pacman, tar, gzip, zip, unzip, nmcli, rfkill; Bash scripting.
7. PowerShell: Get-ChildItem, Get-Content, Set-Content, Copy-Item, Move-Item, Remove-Item, New-Item, Get-Process,
   Stop-Process, Get-Service, Start-Service, Get-ComputerInfo, Get-CimInstance, Get-WinEvent, Get-NetIPAddress,
   Get-NetAdapter, Test-NetConnection, Get-Disk, Get-Volume, Get-Command, Get-Help, Select-Object, Where-Object,
   ForEach-Object, Sort-Object, Measure-Object, ConvertTo-Json, Invoke-RestMethod, winget; object pipeline.
8. Dev environment: Git/GitHub CLI, Python + venvs, pip, Node/npm, C/C++, Java, CUDA, CMake, Docker, WSL, PyTorch,
   DB clients, dev servers; diagnose dependency and build errors, propose verified fixes.
9. GPU/ML: NVIDIA detection, nvidia-smi monitoring, CUDA checks, GPU memory/temperature, PyTorch diagnostics,
   training-process inspection, dataset stats, checkpoint inspection, training-log analysis, OOM troubleshooting
   (RTX 4050 6 GB). Never interrupt an active training process without explicit authorization.
10. Bounded troubleshooting loop: understand -> detect OS -> inspect -> explain -> select safe diagnostic -> validate
    -> approval when needed -> execute -> analyze real output -> refine -> propose repair -> verify after approved
    repair. Limited steps, runtime, resources.
11. Deterministic command safety engine, independent of the neural model. Classes: read-only diagnostics,
    reversible modifications, software installation, network operations, privileged, destructive,
    credential-sensitive. Read-only may auto-execute only inside an authorized session and scope; explicit approval
    for modifications, installs, process termination, service changes, permission changes, admin actions,
    destructive operations. Block unauthorized access, credential extraction, disabling security controls,
    unrestricted destructive commands. No automatic sudo/admin. Validate full command structure (pipes,
    redirection, substitutions, nesting, encoded arguments); not keyword blacklists only. Dry-run and rollback where
    possible.
12. Isolation: Docker sandbox, restricted filesystem, configurable network, CPU/memory limits, timeouts, restricted
    env vars, workspace boundaries, audit logging. Host execution is a separate, explicitly authorized mode. Never
    expose API keys, passwords, tokens or unrelated personal files to the model.
13. Datasets from licensed sources (NL2Bash, man pages, GNU docs, distro docs, Microsoft PowerShell docs, help
    examples, Git/Docker docs, verified command-output examples). Record fields: request, OS, shell, command,
    explanation, permissions, expected output, side effects, risk class, error examples, corrected command, actual
    execution result. Synthetic examples via deterministic templates + isolated execution, validated. Never
    fabricate terminal results.
14. Objectives: command generation, OS/shell classification, argument prediction, output comprehension, error
    diagnosis, planning, risk classification, tool selection. Train after foundation training; test generalization
    to unseen command combinations.
15. Typed tools: detect_os, inspect_system, inspect_gpu, list_files, inspect_process, inspect_network, inspect_disk,
    read_system_logs, execute_command, validate_command, explain_command, translate_command, inspect_training,
    cancel_execution. The model produces structured tool requests, not unrestricted executable text.
16. CLI: friendlm terminal [--shell powershell|bash|wsl] [--explain-only] [--sandbox] [--host] [--debug];
    terminal diagnose; terminal evaluate; terminal benchmark.
17. Modes: Explain (no execution, default), Assist (approval before each execution), Agent (bounded authorized
    diagnostics, read-only automatic, approval for modifications).
18. Optional frontend: NL input, terminal, shell selection, preview, risk indicators, approval dialog, live output,
    history, resource monitoring, error explanations, cancel, sessions (XTerm.js + WebSockets).
19. Evaluation B0-B5 (foundation, +command data, +OS classification, +recurrent command reasoning, +execution
    feedback, complete OSIE+KNB+ANCF+HCCE+RLRE): syntax accuracy, semantic correctness, execution success,
    cross-platform compatibility, error diagnosis, multi-step completion, unsafe-command detection, permission
    enforcement, output comprehension, latency, GPU memory. Isolated environments, held-out tasks.
20. Order: do not interrupt dataset processing or foundation training; validate the nano model first; then the
    deterministic execution + safety infrastructure; then the command intelligence module; finally adaptive
    reasoning, autonomous troubleshooting and the frontend.

Final objective: a cross-platform AI OS assistant that understands instructions, generates appropriate commands,
executes authorized tasks, interprets real terminal output and explains results. No claims of unrestricted autonomy;
no fabricated command execution. No separate LLM for OSIE: FriendLM's Transformer + command data + deterministic
execution engine.
