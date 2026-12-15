# AI CUP solar: test 1 = official native-gray training crops (same as v49b) + GAN-refined synthetic 2f pairs (gray), no programmatic pseudo-colour rendering;
# score pseudo-colour test frames after Ironbow-to-gray; add-only build on v49b. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\vlm_aug_job.py" --run --base "$PSScriptRoot\inputs\v49b.json" --name aicup_solar_test1_graysyn_v1 --arm none --synth runs/synth_keep/aicup_synth/vlm2f_g1
exit $LASTEXITCODE
