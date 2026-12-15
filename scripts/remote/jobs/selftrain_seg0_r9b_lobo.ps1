# selftrain_seg0_r9b_lobo.ps1 - honest leave-one-band-out check of the leak-free round-9 recipe (seed 0): for each band whose
# measured labels the recipe uses (c05, agree, add100 as positives; dis, vlm2, rm105, c210 as negatives), retrain with that band's
# members stripped of all measured labels (--lobo-positions), so the evaluator can predict the band's hit rate from a model that
# never saw it. v9c, v9d and st129 are not used as labels, so their existing errors are already honest.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113b"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9b_lobo.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($b in @('c05', 'agree', 'add100', 'dis', 'vlm2', 'rm105', 'c210')) {
  Write-Output "[band] $b $(Get-Date -Format s)"
  & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out "runs\selftrain_seg0_r9b_lobo_$b" --epochs 4 --bs 512 --workers 8 --seed 0 --base runs\cls\ir_rect_noctx_norm_all\ep8.pt --norm image --pseudo-source runs\research_20261112\cls_ir_norm_ep8.json --pos-top 600 --neg-frac 0.8 --hard-negatives --extra-negatives runs\selftrain_seg0_r6_extra_neg.json --extra-positives runs\cotrain_extra_pos.json --fold-file runs\research_20261113\seg0_folds_spectral4.json --purge-clusters runs\research_20261113\seg0_clusters_r08.json --lobo-positions "runs\research_20261113\lobo\band_$b.json" 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=$b" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
