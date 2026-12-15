# selftrain_seg0_r7.ps1 - seg-0 hotspot self-training round 4: same recipe as r6 (hard negatives plus the 315 measured-wrong modules), but starting from the per-image-normalized classifier (ir_rect_noctx_norm_all ep8) with --norm image. Waits for the VLM fine-tune DONE file so the two GPU jobs do not overlap. ASCII only.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261112b"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r7.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Wait = "$Root\logs\vlm_train_ir_r1.DONE"
$deadline = (Get-Date).AddMinutes(60)
while (-not (Test-Path $Wait)) {
  if ((Get-Date) -gt $deadline) { "DONE exit=4 stage=wait_timeout" | Out-File -Encoding ascii $Done; exit 4 }
  Start-Sleep -Seconds 30
}
Write-Output "[vlm job finished] $(Get-Date -Format s) $((Get-Content $Wait -Raw).Trim())"
Start-Sleep -Seconds 20
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_r7_norm --epochs 4 --bs 512 --workers 8 --hard-negatives --extra-negatives runs\selftrain_seg0_r6_extra_neg.json --base runs\cls\ir_rect_noctx_norm_all\ep8.pt --norm image 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain" | Out-File -Encoding ascii $Done
exit $t
