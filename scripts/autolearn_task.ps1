# FriendLM auto-learn: register / remove / inspect the Windows scheduled task.
#
#   powershell -ExecutionPolicy Bypass -File scripts\autolearn_task.ps1 -Install      # at log-on, charger only
#   powershell -ExecutionPolicy Bypass -File scripts\autolearn_task.ps1 -Status
#   powershell -ExecutionPolicy Bypass -File scripts\autolearn_task.ps1 -Uninstall
#   powershell -ExecutionPolicy Bypass -File scripts\autolearn_task.ps1 -RunNow       # one cycle now (same guards)
#
# The task starts 10 minutes after you log on, only on AC power, and Windows stops it if the laptop switches to
# battery. Each run is ONE gated cycle (krishna/training/autolearn.py): train a capped SFT chunk from the current
# best model into a candidate folder, evaluate it, and keep it only if it measures better. Your existing
# checkpoints are never overwritten. Results: experiments\autolearn\history.jsonl, logs\autolearn.status.
param([switch]$Install, [switch]$Uninstall, [switch]$Status, [switch]$RunNow,
      [string]$Size = "knb-tiny", [int]$Steps = 4000, [int]$DelayMinutes = 10)
$ErrorActionPreference = "Stop"
$Name = "FriendLM AutoLearn"
$Repo = Split-Path $PSScriptRoot -Parent
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$TaskArgs = "-m krishna.training.autolearn cycle --size $Size --steps $Steps"

if ($Install) {
    if (-not (Test-Path $Py)) { throw "virtual environment not found: $Py" }
    $action = New-ScheduledTaskAction -Execute $Py -Argument $TaskArgs -WorkingDirectory $Repo
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $trigger.Delay = "PT$($DelayMinutes)M"
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 3) -MultipleInstances IgnoreNew `
        -StartWhenAvailable
    # Windows PowerShell 5.1 has no switches for these (only -AllowStartIfOnBatteries / -DontStopIfGoingOnBatteries);
    # set the properties explicitly so the charger-only rule never depends on a default.
    $settings.DisallowStartIfOnBatteries = $true
    $settings.StopIfGoingOnBatteries = $true
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
        -Description "FriendLM gated SFT continuation (krishna/training/autolearn.py). Charger only; never overwrites existing checkpoints." `
        -Force | Out-Null
    Write-Output "Installed '$Name': at log-on (+$DelayMinutes min), AC power only, $Steps steps per cycle, size $Size."
}
elseif ($Uninstall) {
    if (Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $Name -Confirm:$false
        Write-Output "Removed '$Name'."
    } else { Write-Output "'$Name' is not installed." }
}
elseif ($RunNow) {
    Set-Location $Repo
    & $Py -m krishna.training.autolearn cycle --size $Size --steps $Steps
}
else {
    $t = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
    if ($t) {
        $i = Get-ScheduledTaskInfo -TaskName $Name
        Write-Output "Task: $($t.State); last run $($i.LastRunTime) (result $($i.LastTaskResult)); next $($i.NextRunTime)"
    } else { Write-Output "Task '$Name' is not installed." }
    Set-Location $Repo
    & $Py -m krishna.training.autolearn status
}
