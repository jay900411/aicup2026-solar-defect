# AI CUP solar test 2 hotspot GAN h11 FULL (8000 steps), queued; launched only after the h11 smoke output is approved. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_hotgan_h11 --tool hot_gan_colour_v2.py --need-mib 12000 -- --cfg h11 --core-frac 0 --core-target abs --core-jump-cap 0 --surv-jump-max 0.95 --surv-dark-board 100 --surv-dark-jump 0.5 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --segments "$PSScriptRoot\code\docs\ops\test_segments.json" --iters 8000
exit $LASTEXITCODE
