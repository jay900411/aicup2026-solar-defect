# cls_lofo_flight.ps1 - true leave-one-flight-out for the B recipe (11/18): hold out only flight G<Flight> and train on the other
# eleven (train_cls --protocol json with data\derived\split_by_flight.json), module only, 12 epochs, bs 128, flips on (production B
# recipe). Then score the model on the c4 and s61 seg-0 style rendering crops so the held-out flight can be read in rank space.
# Training labels only; no test data, no leaderboard information. ASCII only.
# Optional: -Variant <name> -Flags <comma list of train_cls flags without dashes; name=value allowed; none = no extra flags>,
# e.g. -Variant nohv -Flags no-hflip,no-vflip. Without -Variant the tag and outputs are exactly as before (flip baseline).
param([string]$Flight, [string]$Seed = '0', [string]$Variant = '', [string]$Flags = 'none')
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Tag = "G${Flight}_s$Seed"
if ($Variant) { $Tag = "${Variant}_G${Flight}_s$Seed" }
$Extra = @()
foreach ($f in ($Flags -split ',')) {
    $f = $f.Trim()
    if (-not $f -or $f -eq 'none') { continue }
    if ($f.Contains('=')) { $kv = $f.Split('=', 2); $Extra += ('--' + $kv[0]); $Extra += $kv[1] } else { $Extra += ('--' + $f) }
}
$Done = "$Root\logs\cls_lofo_flight_$Tag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Split = "$Root\data\derived\split_by_flight.json"
$Out = "$Root\runs\cls\ir_rect_noctx_lofo1_$Tag"
$Res = "$Root\runs\research_20261118\lofo1"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) flight=$Flight seed=$Seed"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Split)) { 'DONE exit=5 stage=no_split_json' | Out-File -Encoding ascii $Done; exit 5 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
if (-not (Test-Path "$Out\ep12.pt")) {
    Write-Output "[train] $Tag $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --protocol json --split-json $Split --fold $Flight --out $Out --epochs 12 --bs 128 --no-context --save-epochs 12 --seed $Seed @Extra 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
foreach ($c in 'c4', 's61') {
    $O = "$Res\${Tag}_$c.json"
    if (Test-Path $O) { continue }
    Write-Output "[score] $Tag $c $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\ep12.pt" --crops "$Root\data\derived\crops_rect_simhe_$c" --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_$c" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
