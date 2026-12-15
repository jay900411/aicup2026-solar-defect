# AI CUP solar crack VLM deploy A6 = upload-A crack half: official crack training + crack GAN v2 e3f refined pairs from hand-painted v3 (per-sample survival, neighbours pasted). Launched only after the e3f preview is approved. ASCII only.
# Queued after the EO crack refiner job; CPU precheck first. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crack_deployA6 --tool crack_vlm_fold.py --precheck -- --code code_releases/vlmhn-5bd76ec/src --split-json data/derived/split_gray4.json --fold 0 --test-eo --boxes code_releases/aicup_solar_seg0aug_087f44f/inputs/v49b.json --synth runs/synth_keep/aicup_synth/crack_eo_v5 --refined runs/synth_keep/aicup_synth/crack_gan/e3f/refined --survival-v2 runs/synth_keep/aicup_synth/crack_gan/e3f/survival_v2.json --out runs/research_20261203/crack_vlm_folds/deployA6_f0
exit $LASTEXITCODE
