# selftrain_seg0_r9b_leakfree.ps1 - the round-9 co-training recipe unchanged (seed 0), but with leak-free folds: seg-0 frames are
# re-shoots of the same modules and most re-shoots cross compositions, so the old composition folds leak measured-band labels
# through twins. Folds come from a spectral partition of the re-shoot graph, and training rows whose physical module has a view
# in the held-out fold are purged. Purpose: measure how much the round-9 anchor / within-band checks were inflated by the leak.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113a"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9b.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_r9b_leakfree --epochs 4 --bs 512 --workers 8 --seed 0 --base runs\cls\ir_rect_noctx_norm_all\ep8.pt --norm image --pseudo-source runs\research_20261112\cls_ir_norm_ep8.json --pos-top 600 --neg-frac 0.8 --hard-negatives --extra-negatives runs\selftrain_seg0_r6_extra_neg.json --extra-positives runs\cotrain_extra_pos.json --fold-file runs\research_20261113\seg0_folds_spectral4.json --purge-clusters runs\research_20261113\seg0_clusters_r08.json 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain" | Out-File -Encoding ascii $Done
exit $t
