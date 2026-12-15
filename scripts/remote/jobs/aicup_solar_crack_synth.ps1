# AI CUP solar: paint synthetic EO cracks (spot, arc, break) on normal modules for crack VLM training. CPU only. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:CUDA_VISIBLE_DEVICES = ''
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\crack_synth_eo.py" --pairs 1200
exit $LASTEXITCODE
