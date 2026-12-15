# vlm_train_ir_r1.ps1 - seg-0 hotspot: Qwen3-VL-8B LoRA on vision (last 12 blocks + mergers) and language (q/k/v/o),
# trained only on training-set IR labels rendered as pseudo-color; seg-0 bands are kept for independent validation.
# Runs a smoke test (2 steps, 32 seg-0 modules, 64 hold-out modules) and, only if it passes, the full run. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\vlmtrain-20261112"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_train_ir_r1.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Code\vlm_train_ir_seg0.py" --out runs\vlm_train_ir_smoke --max-steps 2 --seg0-limit 32 --holdout-limit 64 2>&1 | ForEach-Object { "$_" }
$s = $LASTEXITCODE
if ($s -ne 0) { "DONE exit=$s stage=smoke" | Out-File -Encoding ascii $Done; exit $s }
& $Py -B -X utf8 "$Code\vlm_train_ir_seg0.py" --out runs\vlm_train_ir_r1 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=full" | Out-File -Encoding ascii $Done
exit $t
