# AI CUP solar upload B crack model = VLM trained on official EO + e2-refined synthetic colour cracks (all training data), scores every v49b EO box. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\gpu_chain_job.py" --name aicup_solar_crack_deployB --after runs/research_20261203/chain_jobs/aicup_solar_crackgan_e2/DONE --tool crack_vlm_fold.py --precheck -- --code code_releases/vlmhn-5bd76ec/src --split-json data/derived/split_gray4.json --fold 0 --test-eo --boxes "$PSScriptRoot\inputs\v49b.json" --synth runs/synth_keep/aicup_synth/crack_eo_v4 --refined runs/synth_keep/aicup_synth/crack_gan/e2/refined --survival-gate runs/synth_keep/aicup_synth/crack_gan/e2/metrics.json --out runs/research_20261203/crack_vlm_folds/deployB_f0
exit $LASTEXITCODE
