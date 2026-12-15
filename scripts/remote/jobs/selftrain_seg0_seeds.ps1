# selftrain_seg0_seeds.ps1 - two more seeds of the second-version self-training (hard negatives), for a 3-model ensemble.
# Same code snapshot as r2 (code_releases\selftrain-20261111b); only --seed and --out differ. Writes one DONE file at the end. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261111b"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_seeds.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$t = 0
foreach ($s in @(1, 2)) {
  $r = 2 + $s
  & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out "runs\selftrain_seg0_r$r" --epochs 4 --bs 512 --workers 8 --hard-negatives --seed $s 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { $t = $LASTEXITCODE; break }
}
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain_seeds" | Out-File -Encoding ascii $Done
exit $t
