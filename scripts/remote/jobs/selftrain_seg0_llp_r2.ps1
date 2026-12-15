# selftrain_seg0_llp_r2.ps1 - rerun of selftrain_seg0_llp.ps1 after a PowerShell bug: @(@('full_s0','0','')) flattens a single
# nested array, so the first run got name 'f' and seed 'u' and argparse exited 2. The run list is now built with an empty array
# plus unary-comma appends. The smoke run already passed and the current-recipe LOBO job is done, so neither is repeated.
# Runs: full model seed 0; leave-one-band-out for each of the 9 bands; full model seeds 1 and 2. Skips runs that already have oof scores.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113c"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_llp_r2.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Common = @('--bs', '512', '--base', 'runs\cls\ir_rect_noctx_norm_all\ep8.pt', '--norm', 'image', '--pseudo-source', 'runs\research_20261112\cls_ir_norm_ep8.json', '--pos-top', '600', '--neg-frac', '0.8', '--fold-file', 'runs\research_20261113\seg0_folds_spectral4.json', '--purge-clusters', 'runs\research_20261113\seg0_clusters_r08.json', '--llp-bands', 'runs\research_20261113\lobo\bands_rates.json')
$Runs = @()
$Runs += ,@('full_s0', '0', '')
foreach ($b in @('c05', 'agree', 'dis', 'vlm2', 'v9c', 'v9d', 'st129', 'rm105', 'c210')) { $Runs += ,@("lobo_$b", '0', $b) }
$Runs += ,@('full_s1', '1', '')
$Runs += ,@('full_s2', '2', '')
Write-Output "[plan] $($Runs.Count) runs: $(($Runs | ForEach-Object { $_[0] }) -join ', ')"
foreach ($r in $Runs) {
  $name = $r[0]; $seed = $r[1]; $excl = $r[2]
  if (Test-Path "runs\selftrain_seg0_llp_$name\oof_scores.json") { Write-Output "[skip] $name (oof exists)"; continue }
  Write-Output "[run] $name seed=$seed exclude=$excl $(Get-Date -Format s)"
  $Extra = @(); if ($excl) { $Extra = @('--llp-exclude', $excl) }
  & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out "runs\selftrain_seg0_llp_$name" --epochs 4 --workers 8 --seed $seed @Common @Extra 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=$name" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
