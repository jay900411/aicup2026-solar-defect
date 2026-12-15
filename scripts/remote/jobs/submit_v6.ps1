# Cached VLM candidate assembly only. No GPU inference or online upload.
param(
    [string]$CodeRoot = '',
    [Parameter(Mandatory=$true)][string]$Revision
)
$ErrorActionPreference = 'Stop'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
if (-not $CodeRoot) { $CodeRoot = "$Root\code" }
$env:TEMP = "$Root\cache\tmp"
$env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'
& "$Root\envs\py311\python.exe" -I -X utf8 "$CodeRoot\tools\build_vlm_submission.py" --root $Root --out "$Root\runs\submit\v6" --code-revision $Revision
exit $LASTEXITCODE
