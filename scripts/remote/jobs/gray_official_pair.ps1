# Run the registered serial official-label study. Use the project job launcher with a fresh, named log.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\gray_label_study.py" --run --plan "$PSScriptRoot\gray_official_pair.json" --plan-sha256 cd45d320a07b46f21d6cbda24ae7a2e8965e399ad2c3d90859d7f1dc32180f73
exit $LASTEXITCODE
