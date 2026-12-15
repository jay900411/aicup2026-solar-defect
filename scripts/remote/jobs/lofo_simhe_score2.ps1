# lofo_simhe_score2.ps1 - like lofo_simhe_score.ps1 but with a model list: -Models <comma list of run dir prefixes without the fold letter>
# and -Tag <name for the DONE file>. Scores each <prefix>A/B/C\ep12.pt on crops_rect_simhe_c4 (seg-0 style rendering of the training
# crops) into runs\research_20261118\lofo_simhe\<prefix><fold>.json. ASCII only.
param([string]$Models, [string]$Tag)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\lofo_simhe_score2_$Tag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$Crops = "$Root\data\derived\crops_rect_simhe_c4"
$Res = "$Root\runs\research_20261118\lofo_simhe"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) tag=$Tag models=$Models"
if (-not $Tag) { Write-Output 'missing tag'; exit 2 }
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
foreach ($m in ($Models -split ',')) {
    $m = $m.Trim(); if (-not $m) { continue }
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
