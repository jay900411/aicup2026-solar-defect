# AI CUP solar upload B crack: second EO crack GAN e2 (looser low-frequency term, lets the GAN change crack and module surface more), queued after test 2. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crackgan_e2 --after runs/research_20261203/vlm_seg0aug_jobs/aicup_solar_test2_colourgan_v1/DONE --tool crack_gan_eo.py --need-mib 16000 -- --cfg e2 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --lam-low 1.0 --iters 10000
exit $LASTEXITCODE
