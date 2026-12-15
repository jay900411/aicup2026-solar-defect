# AI CUP solar crack VLM deploy A9s = upload-A crack half: official crack training + crack GAN v2 e3i SMOKE refined pairs (the approved version, acceptable except for the daytime cases), hand-painted v5 synth. ASCII only.
# Queued after the EO crack refiner job; CPU precheck first. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crack_deployA9s --tool crack_vlm_fold.py --precheck -- --code code_releases/vlmhn-5bd76ec/src --split-json data/derived/split_gray4.json --fold 0 --test-eo --boxes code_releases/aicup_solar_seg0aug_087f44f/inputs/v49b.json --synth runs/synth_keep/aicup_synth/crack_eo_v7 --refined runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/refined --survival-v2 runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/survival_v2.json --out runs/research_20261203/crack_vlm_folds/deployA9s_f0
exit $LASTEXITCODE
