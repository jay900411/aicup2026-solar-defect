# AI CUP solar upload A crack: re-run only the post-training stages of EO crack GAN e1 from its saved G_ema.pt (the guard stopped it after training). ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crackgan_e1r --tool crack_gan_eo.py --need-mib 12000 -- --cfg e1r --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --load-g runs/synth_keep/aicup_synth/crack_gan/e1/G_ema.pt --eval-bs 64
exit $LASTEXITCODE
