# selftrain_seg0_r9c_prop.ps1 - (1) two extra honest LOBO runs for the current leak-free recipe (v9c and st129 members also carried
# measured labels through overlaps with other label sets); (2) the same recipe with measured labels propagated to every re-shot view of
# the same physical module (--propagate-clusters): full model seed 0, leave-one-band-out for all 9 bands plus add100, seeds 1 and 2.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113d"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9c_prop.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Common = @('--epochs', '4', '--bs', '512', '--workers', '8', '--base', 'runs\cls\ir_rect_noctx_norm_all\ep8.pt', '--norm', 'image', '--pseudo-source', 'runs\research_20261112\cls_ir_norm_ep8.json', '--pos-top', '600', '--neg-frac', '0.8', '--hard-negatives', '--extra-negatives', 'runs\selftrain_seg0_r6_extra_neg.json', '--extra-positives', 'runs\cotrain_extra_pos.json', '--fold-file', 'runs\research_20261113\seg0_folds_spectral4.json', '--purge-clusters', 'runs\research_20261113\seg0_clusters_r08.json')
$Prop = @('--propagate-clusters', 'runs\research_20261113\seg0_clusters_r08.json')
$Runs = @()
$Runs += ,@('selftrain_seg0_r9b_lobo_v9c', '0', 'v9c', 'cur')
$Runs += ,@('selftrain_seg0_r9b_lobo_st129', '0', 'st129', 'cur')
$Runs += ,@('selftrain_seg0_r9c_full_s0', '0', '', 'prop')
foreach ($b in @('c05', 'agree', 'add100', 'dis', 'vlm2', 'v9c', 'v9d', 'st129', 'rm105', 'c210')) { $Runs += ,@("selftrain_seg0_r9c_lobo_$b", '0', $b, 'prop') }
$Runs += ,@('selftrain_seg0_r9c_full_s1', '1', '', 'prop')
$Runs += ,@('selftrain_seg0_r9c_full_s2', '2', '', 'prop')
Write-Output "[plan] $($Runs.Count) runs: $(($Runs | ForEach-Object { $_[0] }) -join ', ')"
foreach ($r in $Runs) {
  $name = $r[0]; $seed = $r[1]; $band = $r[2]; $kind = $r[3]
  if (Test-Path "runs\$name\oof_scores.json") { Write-Output "[skip] $name (oof exists)"; continue }
  Write-Output "[run] $name seed=$seed band=$band kind=$kind $(Get-Date -Format s)"
  $Extra = @()
  if ($band) { $Extra += @('--lobo-positions', "runs\research_20261113\lobo\band_$band.json") }
  if ($kind -eq 'prop') { $Extra += $Prop }
  & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out "runs\$name" --seed $seed @Common @Extra 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=$name" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
