# gray4_cnn.ps1 - grey like-for-like comparison (12/02 registration in docs/ops/experiments.md): the three CNN comparators on the
# two folds that replace old fold C (old fold C trained on 3 flights only, which inflated unseen-flight false alarms; 11/19 entry).
# Split json from make_split_gray4.py: fold 1 = G04, fold 2 = G02+G03 (= old folds A and B; their existing models are reused),
# fold 3 = G01,G07,G10,G12, fold 4 = G05,G06,G08,G09,G11. Seed 0 everywhere.
#   B   : code\src train_cls, crops_rect, module only, 12 epochs, bs 128, no norm (flags of cls_ir_bnoctx_folds.ps1)
#   M11 : extcls-20261113a, crops_rect_ext_tunghai (EXT rows train only), --norm image, epochs 8 and 12 saved (cls_ir_tg_t.ps1)
#   C3e : c3e-20261116b, the M11 recipe plus entity-balanced hotspot sampling (cls_ir_c3e.ps1)
# Run from a code_releases\<tag> folder (root = two levels up). Training labels and the Tunghai crops only; no test data, no
# leaderboard information. ASCII only.
$ErrorActionPreference = 'Continue'
$Rel = $PSScriptRoot
$Root = Split-Path -Parent (Split-Path -Parent $Rel)
$Py = "$Root\envs\py311\python.exe"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Split = "$Root\data\derived\split_gray4.json"
$Ent = "$Root\runs\research_20261116\hot_entities_r08_manifest.json"
$Done = "$Root\logs\gray4_cnn.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) rel=$Rel"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Ent)) { 'DONE exit=4 stage=no_entity_json' | Out-File -Encoding ascii $Done; exit 4 }
& $Py -I -B -X utf8 "$Rel\make_split_gray4.py" --groups $G --out $Split 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=split" | Out-File -Encoding ascii $Done; exit 1 }
$Common = @('--mod', 'IR', '--groups', $G, '--protocol', 'json', '--split-json', $Split, '--epochs', '12', '--bs', '128', '--no-context', '--seed', '0')
$jobs = @(
  @{ tag = 'ir_rect_noctx_gray4'; src = "$Root\code\src"; crops = "$Root\data\derived\crops_rect"; extra = @('--save-epochs', '12') },
  @{ tag = 'ir_tg_t_gray4'; src = "$Root\code_releases\extcls-20261113a\src"; crops = "$Root\data\derived\crops_rect_ext_tunghai"; extra = @('--norm', 'image', '--save-epochs', '8,12') },
  @{ tag = 'ir_c3e_gray4'; src = "$Root\code_releases\c3e-20261116b\src"; crops = "$Root\data\derived\crops_rect_ext_tunghai"; extra = @('--norm', 'image', '--save-epochs', '8,12', '--entity-json', $Ent) }
)
foreach ($f in @(3, 4)) {
  foreach ($j in $jobs) {
    $Out = "$Root\runs\cls\$($j.tag)_f${f}_s0"
    if (Test-Path "$Out\val_probs_cls_ep12.npy") { Write-Output "[skip] $Out done"; continue }
    if (Test-Path $Out) { "DONE exit=6 stage=partial_$($j.tag)_$f" | Out-File -Encoding ascii $Done; exit 6 }
    $env:PYTHONPATH = $j.src
    $X = $j.extra
    Write-Output "[train] $($j.tag) fold $f $(Get-Date -Format s)"
    & $Py -B -X utf8 "$($j.src)\spkit\train_cls.py" --crops $j.crops --fold $f --out $Out @Common @X 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$($j.tag)_$f" | Out-File -Encoding ascii $Done; exit 1 }
  }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
