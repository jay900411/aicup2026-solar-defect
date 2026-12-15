# vlm_gray4.ps1 - grey VLM like-for-like runs (12/02 registration in docs/ops/experiments.md): Qwen3-VL-8B LoRA on native-resolution
# grey training frames (vlm_train_ir_gray.py), the four folds of make_split_gray4.py, two positive-sampling arms (none = plain,
# entity = entity-balanced), 6 random normals per positive per epoch (amended registration), every held-out module scored. -Runs is a comma list of arm:fold. If -WaitFor is given, first waits for
# that file to exist (the CNN job's DONE file) so the VLM never shares the GPU with the CNN job; each check is logged every 5 minutes.
# Run from a code_releases\<tag> folder (root = two levels up). Training labels only; no test data, no leaderboard information. ASCII only.
param([string]$Runs = 'none:2,none:1,none:3,none:4,entity:2,entity:1,entity:3,entity:4', [string]$WaitFor = '')
$ErrorActionPreference = 'Continue'
$Rel = $PSScriptRoot
$Root = Split-Path -Parent (Split-Path -Parent $Rel)
$Py = "$Root\envs\py311\python.exe"
$Split = "$Root\data\derived\split_gray4.json"
$Ent = "$Root\runs\research_20261125\hot_entities_gtidx.json"
$Code = "$Root\code_releases\vlmhn-5bd76ec\src"
$Done = "$Root\logs\vlm_gray4.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:SP_ROOT = $Root
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) rel=$Rel runs=$Runs wait=$WaitFor"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Split)) { 'DONE exit=4 stage=no_split' | Out-File -Encoding ascii $Done; exit 4 }
if (-not (Test-Path "$Code\spkit\vlm_hardneg.py")) { 'DONE exit=4 stage=no_code' | Out-File -Encoding ascii $Done; exit 4 }
if ($WaitFor) {
  $n = 0
  while (-not (Test-Path $WaitFor)) {
    if ($n % 10 -eq 0) { Write-Output "[wait] $(Get-Date -Format s) absent: $WaitFor" }
    $n++; Start-Sleep -Seconds 30
  }
  Write-Output "[wait] $(Get-Date -Format s) found: $((Get-Content $WaitFor -TotalCount 1))"
}
foreach ($r in ($Runs -split ',')) {
  $arm, $f = $r.Trim().Split(':')
  $Out = "runs\research_20261202\vlm_gray4\${arm}_f${f}_s0"
  if (Test-Path "$Root\$Out\result.json") { Write-Output "[skip] $Out done"; continue }
  if ($arm -eq 'entity') { $X = @('--pos-balance', 'entity', '--entity-json', $Ent) }
  elseif ($arm -eq 'none') { $X = @('--pos-balance', 'none') }
  else { "DONE exit=5 stage=bad_arm_$arm" | Out-File -Encoding ascii $Done; exit 5 }
  Write-Output "[run] $arm fold $f $(Get-Date -Format s)"
  & $Py -B -X utf8 "$Rel\vlm_train_ir_gray.py" --code $Code --split-json $Split --fold $f --out $Out --seed 0 --neg-per-pos 6 @X 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=run_${arm}_$f" | Out-File -Encoding ascii $Done; exit 1 }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
