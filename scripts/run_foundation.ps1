# Stage 1-3 foundation pipeline: wait for prepare + atomic swap, then tokenizer -> overfit -> pretrain.
# Stops at the first failing stage. Logs: logs/foundation_<stage>.log, progress in logs/foundation.status
param([string]$WaitPids = "", [string]$Size = "knb-tiny", [int]$Steps = 30000)
$ErrorActionPreference = "Stop"
[int[]]$PidList = @($WaitPids -split "[,\s]+" | Where-Object { $_ } | ForEach-Object { [int]$_ })
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
$fl = ".venv\Scripts\friendlm.exe"
function Write-Status($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Tee-Object -Append logs\foundation.status }

Write-Status "waiting for prepare (pids $PidList) and staging swap"
while (($PidList.Count -and (Get-Process -Id $PidList -ErrorAction SilentlyContinue)) -or (Test-Path datasets\processed.staging)) { Start-Sleep 30 }
if (-not (Test-Path datasets\processed\train\pretrain.jsonl)) { Write-Status "FAIL: no processed/train/pretrain.jsonl after prepare"; exit 1 }

$stages = @(
  @{ n = "tokenizer"; a = @("tokenizer", "train", "--vocab", "8192") },
  @{ n = "tokenizer_test"; a = @("tokenizer", "test") },
  @{ n = "overfit"; a = @("train", "overfit", "--steps", "150") },
  @{ n = "pretrain"; a = @("train", "pretrain", "--size", $Size, "--steps", "$Steps", "--batch", "16", "--accum", "2", "--seq", "512", "--lr", "6e-4") }
)
foreach ($s in $stages) {
  # Never race a manually started run (user or another session) on the GPU / tokenizer.json.
  $other = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '(friendlm\.exe"?|krishna\.cli)\s+(train|tokenizer|dataset)\s' }
  if ($other) { Write-Status "CANCELLED before $($s.n): another FriendLM job is running (pid $($other.ProcessId -join ','))"; exit 3 }
  Write-Status "start $($s.n): friendlm $($s.a -join ' ')"
  $p = Start-Process -FilePath $fl -ArgumentList $s.a -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "logs\foundation_$($s.n).log" -RedirectStandardError "logs\foundation_$($s.n).err.log"
  if ($p.ExitCode -ne 0) { Write-Status "FAIL $($s.n) exit $($p.ExitCode)"; exit $p.ExitCode }
  Write-Status "done $($s.n)"
}
Write-Status "ALL DONE"
