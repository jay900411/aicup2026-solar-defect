# lofo_simhe_score.ps1 - score the leave-group-out fold models (B recipe flipped seeds 0-2, no-flip nohv seeds 0-2; folds A/B/C, epoch 12)
# on the training crops rendered with the seg-0 style pipeline (crops_rect_simhe_c4: histogram-equalised AGC -> ironbow -> chroma 1/4 ->
# JPEG -> LUT inversion, row-aligned with crops_rect). Purpose (11/18): measure with real labels how much the seg-0 rendering destroys
# held-out discrimination. Output: runs\research_20261118\lofo_simhe\<model>.json (classify_crops format). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\lofo_simhe_score.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$Crops = "$Root\data\derived\crops_rect_simhe_c4"
$Res = "$Root\runs\research_20261118\lofo_simhe"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Crops\crops_IR.npy")) { "DONE exit=6 stage=missing_crops" | Out-File -Encoding ascii $Done; exit 6 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
$Models = @('ir_rect_noctx_fold', 'ir_rect_noctx_flip_s1_fold', 'ir_rect_noctx_flip_s2_fold', 'ir_rect_noctx_nohv_fold', 'ir_rect_noctx_nohv_s1_fold', 'ir_rect_noctx_nohv_s2_fold')
foreach ($m in $Models) {
    foreach ($f in 'A', 'B', 'C') {
        $W = "$Root\runs\cls\$m$f\ep12.pt"
        $O = "$Res\$m$f.json"
        if (-not (Test-Path $W)) { "DONE exit=8 stage=missing_weights_$m$f" | Out-File -Encoding ascii $Done; exit 8 }
        if (Test-Path $O) { continue }
        Write-Output "[score] $m$f $(Get-Date -Format s)"
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops $Crops --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_$m$f" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
