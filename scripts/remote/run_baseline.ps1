# run_baseline.ps1 - run the official baseline (usage A: provided weights, no training) on our data layout; outputs to runs\baseline_ref. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Py = "$Root\envs\py312\python.exe"
$Base = "$Root\baseline\aicup_tutorial\aicup_pv_baseline"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:HF_HUB_OFFLINE = '1'
# kit files must sit in the baseline's data folder
New-Item -ItemType Directory -Force -Path "$Base\data" | Out-Null
Copy-Item -Force "$Root\data\evaluation_kit\author-kit_1012\make_submission.py", "$Root\data\evaluation_kit\author-kit_1012\test_images.csv", "$Root\data\evaluation_kit\author-kit_1012\sample_submission.json" "$Base\data\"
Set-Location $Base
Write-Output "[start] $(Get-Date -Format s)"
& $Py pipeline.py all --reason-model weights/qwen_reason --train-root "$Root\data\train\9_16_train_set\train" --test-root "$Root\data\test\9_30_test_set\test" --work "$Root\runs\baseline_ref" 2>&1 | ForEach-Object { "$_" }
Write-Output "[pipeline exit] $LASTEXITCODE"
& $Py data\make_submission.py --check "$Root\runs\baseline_ref\submission.json" 2>&1 | ForEach-Object { "$_" }
Write-Output ("[sha256] " + (Get-FileHash -Algorithm SHA256 "$Root\runs\baseline_ref\submission.json").Hash.ToLower())
Write-Output "[done] $(Get-Date -Format s)"
"DONE" | Out-File -FilePath "$Root\logs\baseline_ref.DONE" -Encoding ascii
