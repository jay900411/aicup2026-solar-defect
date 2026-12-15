# dl_data.ps1 - download the shared Drive folder with gdown, verify MD5, extract with tar.exe. ASCII only (PS 5.1).
# The folder link is never stored in the repo: pass -Url or set SP_DATA_URL.
param([string]$Url = $env:SP_DATA_URL)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Raw = "$Root\raw"; $Data = "$Root\data"; $Base = "$Root\baseline"; $Py = "$Root\envs\py311\python.exe"
$env:HF_HOME = "$Root\cache\hf"; $env:PIP_CACHE_DIR = "$Root\cache\pip"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
if (-not $Url) { throw 'pass -Url <shared Drive folder link> or set SP_DATA_URL' }
Write-Output "[start] $(Get-Date -Format s)"
if (-not (Test-Path "$Root\logs\download.SKIPDL")) {
  & $Py -m gdown --folder $Url -O $Raw 2>&1 | ForEach-Object { "$_" }
  Write-Output "[gdown exit] $LASTEXITCODE $(Get-Date -Format s)"
} else { Write-Output "[gdown] skipped (SKIPDL marker present)" }
$expected = @{ '9_16_train_set.zip'='75b7d65bb1ab44e4a25650268a491a89'; '9_30_test_set.zip'='52691f887fbc78f74a3272453cd89abf'; 'SolarDefectDataset_supplement.zip'='00b922944330904de340273a6a589e19'; 'evaluation_kit.zip'='5a2dba4d88b96cac49c3568bdb3fc470' }
$zips = Get-ChildItem -Path $Raw -Recurse -Filter *.zip
$allok = $true
foreach ($z in $zips) {
  $h = (Get-FileHash -Algorithm MD5 -Path $z.FullName).Hash.ToLower(); $exp = $expected[$z.Name]
  if ($exp -eq $null) { $st = 'NOREF' } elseif ($exp -eq $h) { $st = 'OK' } else { $st = 'MISMATCH'; $allok = $false }
  Write-Output ("[md5] {0,-9} {1,14:N0} bytes  {2}  {3}" -f $st, $z.Length, $h, $z.FullName)
}
foreach ($k in $expected.Keys) { if (-not ($zips | Where-Object { $_.Name -eq $k })) { Write-Output "[md5] MISSING   $k"; $allok = $false } }
$map = @{ 'evaluation_kit.zip'="$Data\evaluation_kit"; '9_16_train_set.zip'="$Data\train"; '9_30_test_set.zip'="$Data\test"; 'SolarDefectDataset_supplement.zip'="$Data\supplement"; 'aicup_tutorial code.zip'="$Base\aicup_tutorial" }
foreach ($z in $zips) {
  $dest = $map[$z.Name]; if ($dest -eq $null) { continue }
  if ($expected[$z.Name] -ne $null -and (Get-FileHash -Algorithm MD5 -Path $z.FullName).Hash.ToLower() -ne $expected[$z.Name]) { Write-Output "[extract] SKIP (md5 mismatch) $($z.Name)"; continue }
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  Write-Output "[extract] $($z.Name) -> $dest $(Get-Date -Format s)"
  & tar.exe -xf $z.FullName -C $dest 2>&1 | ForEach-Object { "$_" }
  Write-Output "[extract exit] $LASTEXITCODE"
}
Write-Output "[done] allok=$allok $(Get-Date -Format s)"
"DONE allok=$allok" | Out-File -FilePath "$Root\logs\download.DONE" -Encoding ascii
