# vlm_features_train_ir_r1.ps1 - training IR modules (all hotspots plus sampled normals) rendered as test-like pseudo-color;
# Qwen3-VL-8B as a frozen feature extractor (inference only, no training).
# Runs a smoke test (32 modules) and, only if it passes, the full set. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\vlmfeat-20261112b"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_features_train_ir_r1.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Code\vlm_features_train_ir.py" --out runs\vlm_feat_train_ir_smoke --limit 32 2>&1 | ForEach-Object { "$_" }
$s = $LASTEXITCODE
if ($s -ne 0) { "DONE exit=$s stage=smoke" | Out-File -Encoding ascii $Done; exit $s }
& $Py -B -X utf8 "$Code\vlm_features_train_ir.py" --out runs\vlm_feat_train_ir_r1 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=full" | Out-File -Encoding ascii $Done
exit $t
