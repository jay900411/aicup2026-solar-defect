# chain_baseline.ps1 - wait (up to 2 h) for setup_baseline_env.ps1 to finish, then run the official baseline. ASCII only; launch via wmi_start.ps1.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$deadline = (Get-Date).AddHours(2)
while ((Get-Date) -lt $deadline) {
  $log = Get-Content "$Root\logs\setup_baseline_env.log" -ErrorAction SilentlyContinue
  if ($log -match '^\[done\]') { break }
  Start-Sleep 60
}
Write-Output "[env ready] $(Get-Date -Format s)"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_baseline.ps1"
