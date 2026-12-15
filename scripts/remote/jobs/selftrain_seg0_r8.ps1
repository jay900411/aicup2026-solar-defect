# selftrain_seg0_r8.ps1 - seg-0 hotspot self-distillation: base = per-image-normalized classifier (ep8), pseudo-labels = that model's own seg-0 ranking (top 600 hotspot, bottom 80% normal), no labels from the old CNN or VLM and no hard negatives. Waits for cls_ir_norm_variants_r2.DONE so GPU jobs do not overlap. ASCII only.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261112c"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r8.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Wait = "$Root\logs\cls_ir_norm_variants_r2.DONE"
$deadline = (Get-Date).AddMinutes(60)
while (-not (Test-Path $Wait)) {
  if ((Get-Date) -gt $deadline) { "DONE exit=4 stage=wait_timeout" | Out-File -Encoding ascii $Done; exit 4 }
  Start-Sleep -Seconds 30
}
Write-Output "[round-1 job finished] $(Get-Date -Format s) $((Get-Content $Wait -Raw).Trim())"
Start-Sleep -Seconds 20
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_r8_selfdistill --epochs 4 --bs 512 --workers 8 --base runs\cls\ir_rect_noctx_norm_all\ep8.pt --norm image --pseudo-source runs\research_20261112\cls_ir_norm_ep8.json --pos-top 600 --neg-frac 0.8 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain" | Out-File -Encoding ascii $Done
exit $t
