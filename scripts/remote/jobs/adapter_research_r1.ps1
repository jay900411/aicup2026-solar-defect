$ErrorActionPreference = 'Stop'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\adapter-0b23061"
$env:TEMP = "$Root\cache\tmp"
$env:TMP = "$Root\cache\tmp"
$env:HF_HOME = "$Root\cache\hf"
$env:TORCH_HOME = "$Root\cache\torch"
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
Set-Location $Code
Write-Output "START $(Get-Date -Format s)"
& "$Root\envs\py311\python.exe" -I -X utf8 "$Code\tools\run_adapter_research.py" --root $Root --out "$Root\runs\research_20261107\joint_adapter_r1"
$CodeResult = $LASTEXITCODE
"DONE exit=$CodeResult" | Set-Content "$Root\logs\adapter_research_r1.DONE" -Encoding ascii
exit $CodeResult
