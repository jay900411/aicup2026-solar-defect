# cls_ir_norm_variants_r2.ps1 - continuation of cls_ir_norm_variants_r1 (that run stopped after scoring ep4 because a
# PowerShell function returned the classify output lines together with the exit code). No functions here: every call
# runs at script level and $LASTEXITCODE is read right after it. Trains two more seeds of the per-image-normalized
# module-only classifier and one context-channel variant (training labels only), and scores the v5c test crops. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\combo-b111890\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Res = "$Root\runs\research_20261112"
$Done = "$Root\logs\cls_ir_norm_variants_r2.DONE"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Crops = "$Root\runs\submit\v5c\crops_ir"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$jobs = @(
  @{ name = 's1'; out = "$Root\runs\cls\ir_rect_noctx_norm_all_s1"; extra = @('--no-context', '--seed', '1') },
  @{ name = 's2'; out = "$Root\runs\cls\ir_rect_noctx_norm_all_s2"; extra = @('--no-context', '--seed', '2') },
  @{ name = 'ctx'; out = "$Root\runs\cls\ir_rect_ctx_norm_all"; extra = @() }
)
foreach ($j in $jobs) {
  if (Test-Path $j.out) { "DONE exit=5 stage=out_exists_$($j.name)" | Out-File -Encoding ascii $Done; exit 5 }
  $trainArgs = @("$Code\train_cls.py", '--crops', "$Root\data\derived\crops_rect", '--mod', 'IR', '--groups', $Groups, '--train-all',
                 '--out', $j.out, '--epochs', '12', '--bs', '128', '--norm', 'image', '--save-epochs', '8,12') + $j.extra
  & $Py -B -X utf8 @trainArgs 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=train_$($j.name)" | Out-File -Encoding ascii $Done; exit $t }
  foreach ($ep in @(8, 12)) {
    $tag = if ($j.name -eq 'ctx') { "cls_ir_ctx_norm_ep$ep.json" } else { "cls_ir_norm_$($j.name)_ep$ep.json" }
    & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$($j.out)\ep$ep.pt" --crops $Crops --mod IR --out "$Res\$tag" 2>&1 | ForEach-Object { "$_" }
    $c = $LASTEXITCODE
    if ($c -ne 0) { "DONE exit=$c stage=classify_$($j.name)_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
  }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
