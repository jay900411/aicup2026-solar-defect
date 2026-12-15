# wait_done.ps1 - block inside ONE ssh session until a .DONE marker appears (or MaxMin minutes pass), then print it and the log tail.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File wait_done.ps1 -Done <path> [-Log <path>] [-MaxMin 200]
# Keeps polling on the remote side so the local side never loops over new ssh connections. ASCII only.
param([string]$Done, [string]$Log = '', [int]$MaxMin = 200)
$t = 0
while (-not (Test-Path -LiteralPath $Done) -and $t -lt $MaxMin) { Start-Sleep -Seconds 60; $t++ }
if (Test-Path -LiteralPath $Done) { Get-Content -LiteralPath $Done } else { 'STILL_RUNNING after ' + $t + ' min' }
if ($Log -and (Test-Path -LiteralPath $Log)) { Get-Content -LiteralPath $Log -Tail 3 }
