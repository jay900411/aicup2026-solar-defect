# AI CUP solar: upload-B crack model = zero-shot VLM (no training), scores every v49b EO box plus the fold-3 held-out modules.
# Queued after the upload-A crack job; CPU precheck first. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crack_z0B --after runs/research_20261203/chain_jobs/aicup_solar_crack_deployA/DONE --tool crack_vlm_fold.py --precheck -- --code code_releases/vlmhn-5bd76ec/src --split-json data/derived/split_gray4.json --fold 3 --zero-shot --test-eo --boxes code_releases/aicup_solar_seg0aug_087f44f/inputs/v49b.json --out runs/research_20261203/crack_vlm_folds/z0_f3
exit $LASTEXITCODE
