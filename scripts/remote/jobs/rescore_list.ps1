# rescore_list.ps1 - re-score crops with existing classifier weights so the outputs carry lp_cls (log probabilities; 11/19:
# p_cls is rounded to 5 decimals and collapsed scores tie). -List <text file, one job per line: weights|crops_dir|out_json>,
# -Tag <name for the DONE file>. Skips jobs whose output already exists. Our own weights and crops only; no labels read. ASCII only.
param([string]$List, [string]$Tag)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\rescore_$Tag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) list=$List"
if (-not $Tag) { Write-Output 'missing tag'; exit 2 }
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $List)) { 'DONE exit=4 stage=no_list' | Out-File -Encoding ascii $Done; exit 4 }
$n = 0
foreach ($line in (Get-Content -LiteralPath $List)) {
    $line = $line.Trim(); if (-not $line) { continue }
    $p = $line.Split('|')
    if ($p.Count -ne 3) { "DONE exit=6 stage=bad_line_$n" | Out-File -Encoding ascii $Done; exit 6 }
    $W, $C, $O = $p[0], $p[1], $p[2]
    $n += 1
    if (Test-Path $O) { continue }
    if (-not (Test-Path $W)) { "DONE exit=8 stage=missing_weights_$n" | Out-File -Encoding ascii $Done; exit 8 }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $O) | Out-Null
    Write-Output "[score] $n $W -> $O $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops $C --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_$n" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s) jobs=$n"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
