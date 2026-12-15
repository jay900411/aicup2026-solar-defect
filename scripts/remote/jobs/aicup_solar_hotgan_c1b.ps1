# AI CUP solar test 2: hotspot colour GAN (GAN outputs pseudo-colour training images), queued after upload-A crack model A2. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_hotgan_c1b --after runs/research_20261203/chain_jobs/aicup_solar_crack_deployA2/DONE --tool hot_gan_colour.py --need-mib 16000 -- --cfg c1 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --segments "$PSScriptRoot\code\docs\ops\test_segments.json" --iters 10000 --bs 32 --eval-bs 64
exit $LASTEXITCODE
