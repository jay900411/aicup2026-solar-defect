# cls_lofo_variants.ps1 - real-label re-evaluation (11/20) of two closed IR recognizer variants on the true leave-one-flight-out
# instrument (train on the other eleven flights via data\derived\split_by_flight.json, B recipe otherwise: module only, 12 epochs,
# bs 128). The two variants were closed on 11/17 with a seg-0 batch-correlation instrument that was later tagged for recomputation;
# their seg-0 picks were never measured by an upload. Training labels only; no test data, no leaderboard information. ASCII only.
#   color : seg-0 measured rendering kept in colour (crops_rect_color_he_c4 main, crops_rect_color_he_c2 swapped in, p_sim 0.5, --color)
#           scored on crops_rect_color_he_c4 and crops_rect_color_he_c2 (held-out flight rows are read later)
#   he    : per-frame histogram equalization (crops_rect_he); scored on crops_rect_he and on crops_rect_simhe_c4 / _s61
#           (the same renderings the B recipe LOFO runs were scored on, runs\research_20261118\lofo1)
# Usage: cls_lofo_variants.ps1 [-Variants color,he] [-Flights 1,2,3,4] [-Seeds 0,1]
param([string]$Variants = 'color,he', [string]$Flights = '1,2,3,4', [string]$Seeds = '0,1')
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { Write-Output 'no root'; exit 2 }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_lofo_variants.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Split = "$Root\data\derived\split_by_flight.json"
$D = "$Root\data\derived"
$Res = "$Root\runs\research_20261120\lofo_var"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) variants=$Variants flights=$Flights seeds=$Seeds"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Split)) { 'DONE exit=5 stage=no_split_json' | Out-File -Encoding ascii $Done; exit 5 }
foreach ($need in "$D\crops_rect_color_he_c4\manifest_IR.csv", "$D\crops_rect_color_he_c2\manifest_IR.csv", "$D\crops_rect_he\manifest_IR.csv", "$D\crops_rect_simhe_c4\manifest_IR.csv", "$D\crops_rect_simhe_s61\manifest_IR.csv") {
    if (-not (Test-Path $need)) { "DONE exit=6 stage=missing_$need" | Out-File -Encoding ascii $Done; exit 6 }
}
New-Item -ItemType Directory -Force -Path $Res | Out-Null
foreach ($v in ($Variants -split ',')) {
    $v = $v.Trim()
    foreach ($f in ($Flights -split ',')) {
        $f = $f.Trim()
        foreach ($s in ($Seeds -split ',')) {
            $s = $s.Trim()
            $Tag = "${v}_G${f}_s$s"
            $Out = "$Root\runs\cls\ir_rect_noctx_lofo_$Tag"
            $freeGB = (Get-PSDrive D).Free / 1GB
            Write-Output ("[free] D: {0:N2} GB before $Tag" -f $freeGB)
            if ($freeGB -lt 1.0) { "DONE exit=8 stage=low_disk_before_$Tag" | Out-File -Encoding ascii $Done; exit 8 }
            if (-not (Test-Path "$Out\ep12.pt") -and -not (Test-Path "$Out\last.pt")) {
                Write-Output "[train] $Tag $(Get-Date -Format s)"
                if ($v -eq 'color') {
                    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$D\crops_rect_color_he_c4" --mod IR --groups $G --protocol json --split-json $Split --fold $f --out $Out --epochs 12 --bs 128 --save-epochs 12 --no-context --color --sim-crops "$D\crops_rect_color_he_c2" --p-sim 0.5 --seed $s 2>&1 | ForEach-Object { "$_" }
                } elseif ($v -eq 'he') {
                    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$D\crops_rect_he" --mod IR --groups $G --protocol json --split-json $Split --fold $f --out $Out --epochs 12 --bs 128 --save-epochs 12 --no-context --seed $s 2>&1 | ForEach-Object { "$_" }
                } else { "DONE exit=7 stage=unknown_variant_$v" | Out-File -Encoding ascii $Done; exit 7 }
                if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$Tag" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
            }
            if ($v -eq 'color') { $Sets = @('color_he_c4', 'color_he_c2') } else { $Sets = @('he', 'simhe_c4', 'simhe_s61') }
            $W = "$Out\ep12.pt"; if (-not (Test-Path $W)) { $W = "$Out\last.pt" }  # last.pt is written after the final (12th) epoch
            foreach ($c in $Sets) {
                $O = "$Res\${Tag}_$c.json"
                if (Test-Path $O) { continue }
                Write-Output "[score] $Tag $c $(Get-Date -Format s)"
                & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops "$D\crops_rect_$c" --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
                if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=score_${Tag}_$c" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
            }
            # keep only the epoch-12 weights once scored (best.pt is unused; last.pt duplicates ep12.pt) so D: does not fill up again
            if ((Test-Path "$Out\ep12.pt") -and ((Get-Item -LiteralPath "$Out\ep12.pt").Length -ge 100MB)) {
                foreach ($x in 'best.pt', 'last.pt') { if (Test-Path "$Out\$x") { Remove-Item -LiteralPath "$Out\$x" -Force } }
            }
        }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
