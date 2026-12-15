# AI CUP solar: gray-IR official-example VLM field run (full fit, reload, blind score, build). ASCII only.
# Lives at the root of its code_releases package; started once through wmi_start.ps1 with a fresh, named log.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gray_vlm_field_job.py" --run --base "$PSScriptRoot\inputs\v39a.json"
exit $LASTEXITCODE
