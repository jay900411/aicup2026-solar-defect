# AI CUP solar test 2: VLM full fit = official native gray (untouched) + GAN colour synthetic pairs; score pseudo-colour frames in raw colour. Queued after c1b. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\vlm_aug_job.py" --run --base "$PSScriptRoot\inputs\v49b.json" --name aicup_solar_test2_colourgan_v2 --arm colourgan --synth runs/synth_keep/aicup_synth/vlm2f_g1 --refined runs/synth_keep/aicup_synth/hot_gan_colour/c1/refined --after runs/research_20261203/chain_jobs/aicup_solar_hotgan_c1b/DONE
exit $LASTEXITCODE
