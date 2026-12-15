# AI CUP solar crack VLM deploy A12 = official crack training + crack GAN v2 e3i SMOKE refined pairs, minus the 108 daytime dark-arc pairs and the 320 white-spot pairs drawn on dark boards (12/04: official white-spot cracks are all on bright daytime boards; A9d flagged dark boards with white specks). 772 synthetic pairs kept. Launched after training was approved. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crack_deployA12 --tool crack_vlm_fold.py --precheck -- --code code_releases/vlmhn-5bd76ec/src --split-json data/derived/split_gray4.json --fold 0 --test-eo --boxes code_releases/aicup_solar_seg0aug_087f44f/inputs/v49b.json --synth runs/synth_keep/aicup_synth/crack_eo_v7 --refined runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/refined --survival-v2 runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/survival_v2.json --exclude-pairs runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/exclude_daytime_arcs_dark_spots.json --out runs/research_20261203/crack_vlm_folds/deployA12_f0
exit $LASTEXITCODE
