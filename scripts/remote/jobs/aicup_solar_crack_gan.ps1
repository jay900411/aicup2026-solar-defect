# AI CUP solar: wait for the test-1 full fit to finish and the GPU to free, then refine synthetic EO cracks with the 3-channel refiner. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\crack_gan_job.py" --name aicup_solar_crackgan_e1 --after runs/research_20261203/vlm_seg0aug_jobs/aicup_solar_test1_graysyn_v1/DONE --boxes "$Root\code_releases\aicup_solar_seg0aug_087f44f\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --cfg e1 --iters 10000
exit $LASTEXITCODE
