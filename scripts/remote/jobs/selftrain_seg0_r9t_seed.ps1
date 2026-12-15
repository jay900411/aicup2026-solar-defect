# selftrain_seg0_r9t_seed.ps1 - one extra seed of the r9t all-label run (same flags as selftrain_seg0_r9t.ps1 'full').
# Usage via wmi_start: -ScriptArgs "-Seed 1". ASCII only.
param([int]$Seed = 1)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113t"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9t_s$Seed.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) seed=$Seed"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Out = "runs\selftrain_seg0_r9t_full_s$Seed"
if (Test-Path "$Root\$Out") { "DONE exit=5 stage=out_exists" | Out-File -Encoding ascii $Done; exit 5 }
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out $Out --epochs 4 --bs 512 --workers 6 --seed $Seed --base runs\cls\ir_tg_t_foldall\ep8.pt --src-crops data\derived\crops_rect_ext_tunghai --norm image --pseudo-source runs\research_20261112\cls_ir_norm_ep8.json --pos-top 600 --neg-frac 0.8 --hard-negatives --extra-negatives runs\selftrain_seg0_r6_extra_neg.json --extra-positives runs\cotrain_extra_pos.json --fold-file runs\research_20261113\seg0_folds_spectral4.json --purge-clusters runs\research_20261113\seg0_clusters_r08.json 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train" | Out-File -Encoding ascii $Done; exit $t }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
