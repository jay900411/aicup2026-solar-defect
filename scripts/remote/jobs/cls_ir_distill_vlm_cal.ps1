# cls_ir_distill_vlm_cal.ps1 - calibrated rerun (11/17 03:58 fix: rows with w skip the class upweight, sampler*loss = w). VLM teacher distillation, cross-fitted: training crops (crops_rect, GT labels) plus seg-0 test
# crops soft-labelled by the 8B VLM hotspot probability s (two rows per crop: hotspot w=s, normal w=1-s; spkit.distill).
# Cross-fitting on the leak-minimized spectral folds (seg0_folds_spectral4.json): half A = folds 0,1, half B = folds 2,3.
# Each student trains on the other half's soft rows (re-shot clusters touching the held-out half are purged) and is scored on
# all test crops; evaluation uses only its held-out half. B recipe (module only, 12 epochs, bs 128, no norm), seeds 1..3.
# No leaderboard information is used. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_distill_vlm_cal.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Base = "$Root\data\derived\crops_rect"
$Extra = "$Root\runs\submit\v5c\crops_ir"
$Vlm = "$Root\runs\research_20261109\vlm_ir_full_out.json"
$Frames = "$Root\runs\selftrain_seg0_r2\summary.json"
$Folds = "$Root\runs\research_20261113\seg0_folds_spectral4.json"
$Clusters = "$Root\runs\research_20261113\seg0_clusters_r08.json"
$Res = "$Root\runs\research_20261117"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($need in $Vlm, $Frames, $Folds, $Clusters, "$Base\manifest_IR.csv", "$Extra\manifest_IR.csv") {
    if (-not (Test-Path $need)) { "DONE exit=7 stage=missing_input" | Out-File -Encoding ascii $Done; Write-Output "missing $need"; exit 7 }
}
$Halves = @('A', 'B')
$Hold = @('0,1', '2,3')
for ($h = 0; $h -lt $Halves.Count; $h++) {
    $Set = "$Root\data\derived\crops_rect_distill_vlm_cal_hold" + $Halves[$h]
    if (Test-Path "$Set\manifest_IR.csv") { Write-Output "[set] reuse $Set"; continue }
    if (Test-Path $Set) { "DONE exit=4 stage=set_incomplete_" + $Halves[$h] | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_distill_set.py" --base $Base --extra $Extra --vlm $Vlm --frames-json $Frames --out $Set --k 1.0 --fold-file $Folds --holdout $Hold[$h] --clusters $Clusters 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_" + $Halves[$h] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
foreach ($s in 1, 2, 3) {
    for ($h = 0; $h -lt $Halves.Count; $h++) {
        $Set = "$Root\data\derived\crops_rect_distill_vlm_cal_hold" + $Halves[$h]
        $Out = "$Root\runs\cls\ir_rect_noctx_distillcal_hold" + $Halves[$h] + "_s$s"
        if (Test-Path $Out) { "DONE exit=5 stage=out_exists_" + $Halves[$h] + "_s$s" | Out-File -Encoding ascii $Done; exit 5 }
        Write-Output "[train] half $($Halves[$h]) seed $s $(Get-Date -Format s)"
        & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops $Set --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --seed $s 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_" + $Halves[$h] + "_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops $Extra --mod IR --out ("$Res\cls_ir_distillcal_hold" + $Halves[$h] + "_s$s.json") 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_" + $Halves[$h] + "_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
