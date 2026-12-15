# wait_then_run.ps1 - wait (up to MaxHours) until a file exists, then run a .ps1 with arguments in this same process. ASCII only; launch via wmi_start.ps1.
# Usage: powershell -File wait_then_run.ps1 -WaitFor <path> -Script <ps1> -ScriptArgs "<args>" [-MaxHours 6]
param([string]$WaitFor, [string]$Script, [string]$ScriptArgs = "", [double]$MaxHours = 6)
$deadline = (Get-Date).AddHours($MaxHours)
while ((Get-Date) -lt $deadline -and -not (Test-Path $WaitFor)) { Start-Sleep 60 }
Write-Output "[wait done] $(Get-Date -Format s) found=$(Test-Path $WaitFor)"
$cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$Script`" $ScriptArgs"
Write-Output "[run] $cmd"
Invoke-Expression $cmd
