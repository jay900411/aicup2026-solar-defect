# AI CUP solar crack GAN v2 e3j SMOKE (2500 steps): e3i + shadow chroma kept relative to the module (hand-painted) + light branch offsets nearly equal across channels in [0,1] (no brown shadows under dark lighting). ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crackgan_e3js --tool crack_gan_eo_v2.py --need-mib 12000 -- --cfg e3j --synth runs/synth_keep/aicup_synth/crack_eo_v7 --smoke 2500 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --eval-bs 64
exit $LASTEXITCODE
