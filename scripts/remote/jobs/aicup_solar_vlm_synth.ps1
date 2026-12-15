# AI CUP solar: regenerate the 2f synthetic seg0 frames, refine modules with the approved g1 refiner, save lossless frames for VLM training. CPU only. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:CUDA_VISIBLE_DEVICES = ''
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\vlm_synth_2f.py"
exit $LASTEXITCODE
