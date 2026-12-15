# simscale_diag.ps1 - seg-0 scale rendering diagnostic (11/18). Builds crops_rect_simhe_s61: the c4 seg-0 rendering
# simulation (per-frame equalize -> palette -> chroma 1/4 -> JPEG q95 -> nearest-color inversion) but the whole training frame
# is first shrunk (INTER_AREA) so that the module long side is about 61 px (seg-0 measured 59-62 px; shrink only).
# Then scores existing leave-group-out models (<prefix>A/B/C\ep12.pt) on it into runs\research_20261118\lofo_simhe_s61.
# Training labels only; no test labels, no leaderboard information. ASCII only.
param([string]$Models)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\simscale_diag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$D = "$Root\data\derived\crops_rect_simhe_s61"
$Res = "$Root\runs\research_20261118\lofo_simhe_s61"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) models=$Models"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$D\manifest_IR.csv")) {
    if (Test-Path $D) { 'DONE exit=4 stage=sim_incomplete' | Out-File -Encoding ascii $Done; exit 4 }
    Write-Output "[sim] build $D $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $D --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode he --sim-quality 95 --sim-chroma-down 4 --sim-scale-long 61 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_sim" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
New-Item -ItemType Directory -Force -Path $Res | Out-Null
foreach ($m in ($Models -split ',')) {
    $m = $m.Trim(); if (-not $m) { continue }
    foreach ($f in 'A', 'B', 'C') {
        $W = "$Root\runs\cls\$m$f\ep12.pt"
        $O = "$Res\$m$f.json"
        if (-not (Test-Path $W)) { "DONE exit=8 stage=missing_weights_$m$f" | Out-File -Encoding ascii $Done; exit 8 }
        if (Test-Path $O) { continue }
        Write-Output "[score] $m$f $(Get-Date -Format s)"
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops $D --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_$m$f" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
