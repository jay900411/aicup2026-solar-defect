# cls_ir_noflip_folds.ps1 - B recipe without flip augmentation, leave-group-out folds A/B/C (11/18). The labeling convention is
# directional (heat in the left third of a module is almost never an annotated hotspot); flips force the classifier to be
# left-right symmetric so it cannot learn it. Usage: -Tag <tag> -Flags <comma list of train_cls flag names without dashes>,
# e.g. -Tag noh -Flags no-hflip, or -Tag nohv -Flags no-hflip,no-vflip. Exactly the B recipe otherwise (module only, 12 epochs, bs 128,
# no norm, features on), saving the epoch-12 validation probabilities. -Seed sets the seed (default 0; 11/18 multi-seed rerun,
# e.g. -Tag flip_s1 -Flags none -Seed 1 for the flipped baseline; 'none' means no extra flags; a flag with a value is
# written name=value, e.g. pos-cats=hot_hidden_electrical). ASCII only.
param([string]$Tag, [string]$Flags, [int]$Seed = 0)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_noflip_folds_$Tag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) tag=$Tag flags=$Flags seed=$Seed"
if (-not $Tag) { Write-Output 'missing tag'; exit 2 }
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Extra = @()
foreach ($f in ($Flags -split ',')) {
    $f = $f.Trim()
    if (-not $f -or $f -eq 'none') { continue }
    if ($f.Contains('=')) { $kv = $f.Split('=', 2); $Extra += ('--' + $kv[0]); $Extra += $kv[1] } else { $Extra += ('--' + $f) }
}
foreach ($f in 'A', 'B', 'C') {
    $Out = "$Root\runs\cls\ir_rect_noctx_${Tag}_fold$f"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$f" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $Tag fold $f $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --fold $f --protocol group --out $Out --epochs 12 --bs 128 --no-context --save-epochs 12 --seed $Seed @Extra 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$f" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
