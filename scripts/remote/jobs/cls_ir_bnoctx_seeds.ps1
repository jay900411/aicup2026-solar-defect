# cls_ir_bnoctx_seeds.ps1 - true B-recipe seed ensemble (11/17): the v5c IR classifier ir_rect_noctx_all/ep12 recipe (module only, no per-image norm,
# features on, --train-all --epochs 12 --bs 128 --no-context on crops_rect), only --seed varies (1..5). Each last.pt is scored on the v5c test
# crops. Diagnostic for how much of B's seg-0 decisions are seed noise; kill-switch registered in experiments.md before results. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_seeds.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Res = "$Root\runs\research_20261116"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_all_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$Res\cls_ir_bnoctx_s$s.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
