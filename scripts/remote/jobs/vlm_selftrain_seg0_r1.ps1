# vlm_selftrain_seg0_r1.ps1 - seg-0 hotspot VLM self-training (Qwen3-VL-8B LoRA, 4-fold cross-fitting).
# Waits until the crack detector job (logs\eo_crack1600_r1.DONE) has finished so the two GPU jobs never overlap,
# then runs a smoke test (fold 0, 2 steps, 32 held modules) and, only if it passes, the full run. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\vlmself-20261111"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_selftrain_seg0_r1.DONE"
$Wait = "$Root\logs\eo_crack1600_r1.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$deadline = (Get-Date).AddHours(7)
while (-not (Test-Path $Wait)) {
  if ((Get-Date) -gt $deadline) { "DONE exit=4 stage=wait_timeout" | Out-File -Encoding ascii $Done; exit 4 }
  Start-Sleep -Seconds 60
}
Write-Output "[crack job finished] $(Get-Date -Format s) $((Get-Content $Wait -Raw).Trim())"
Start-Sleep -Seconds 30
& $Py -B -X utf8 "$Code\vlm_selftrain_seg0.py" --out runs\vlm_selftrain_seg0_smoke --folds 0 --max-steps 2 --held-limit 32 2>&1 | ForEach-Object { "$_" }
$s = $LASTEXITCODE
if ($s -ne 0) { "DONE exit=$s stage=smoke" | Out-File -Encoding ascii $Done; exit $s }
& $Py -B -X utf8 "$Code\vlm_selftrain_seg0.py" --out runs\vlm_selftrain_seg0_r1 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=full" | Out-File -Encoding ascii $Done
exit $t
