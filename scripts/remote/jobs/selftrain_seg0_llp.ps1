# selftrain_seg0_llp.ps1 - learning from label proportions (DLLP) for seg-0 hotspots: the 9 measured bands enter only as bag-level
# proportion losses (no hard labels), with the same leak-free folds and purge as the round-9 recipe.
# Order: (1) 1-epoch smoke run right away; (2) wait for the current-recipe LOBO job to finish (shared GPU); (3) full model seed 0;
# (4) leave-one-band-out for each of the 9 bands; (5) full model seeds 1 and 2 for the ensemble.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113c"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_llp.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Common = @('--bs', '512', '--base', 'runs\cls\ir_rect_noctx_norm_all\ep8.pt', '--norm', 'image', '--pseudo-source', 'runs\research_20261112\cls_ir_norm_ep8.json', '--pos-top', '600', '--neg-frac', '0.8', '--fold-file', 'runs\research_20261113\seg0_folds_spectral4.json', '--purge-clusters', 'runs\research_20261113\seg0_clusters_r08.json', '--llp-bands', 'runs\research_20261113\lobo\bands_rates.json')
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_llp_smoke --epochs 1 --workers 4 --seed 0 @Common 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=smoke" | Out-File -Encoding ascii $Done; exit $t }
Write-Output "[smoke done] $(Get-Date -Format s)"
$Wait = "$Root\logs\selftrain_seg0_r9b_lobo.DONE"
$deadline = (Get-Date).AddMinutes(90)
while (-not (Test-Path $Wait)) {
  if ((Get-Date) -gt $deadline) { "DONE exit=4 stage=wait_timeout" | Out-File -Encoding ascii $Done; exit 4 }
  Start-Sleep -Seconds 30
}
Write-Output "[lobo job finished] $(Get-Date -Format s) $((Get-Content $Wait -Raw).Trim())"
$Runs = @(@('full_s0', '0', ''))
foreach ($b in @('c05', 'agree', 'dis', 'vlm2', 'v9c', 'v9d', 'st129', 'rm105', 'c210')) { $Runs += ,@("lobo_$b", '0', $b) }
$Runs += ,@('full_s1', '1', ''); $Runs += ,@('full_s2', '2', '')
foreach ($r in $Runs) {
  Write-Output "[run] $($r[0]) $(Get-Date -Format s)"
  $Extra = @(); if ($r[2]) { $Extra = @('--llp-exclude', $r[2]) }
  & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out "runs\selftrain_seg0_llp_$($r[0])" --epochs 4 --workers 8 --seed $r[1] @Common @Extra 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=$($r[0])" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
