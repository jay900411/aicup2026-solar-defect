# selftrain_seg0_r9.ps1 - seg-0 hotspot co-training: base = per-image-normalized classifier (ep8); positives = its own top-600 plus the publicly measured high-precision sets (CNN>=0.05 and VLM-agree band minus the 105 removed in B, plus the 100 added in A); negatives = its own bottom 80% plus the measured mostly-wrong sets (VLM-disagree, VLM 401-800, the 105 removed in B, the 210 physics additions). ASCII only.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261112d"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Wait = "$Root\logs\selftrain_seg0_r8.DONE"
$deadline = (Get-Date).AddMinutes(60)
while (-not (Test-Path $Wait)) {
  if ((Get-Date) -gt $deadline) { "DONE exit=4 stage=wait_timeout" | Out-File -Encoding ascii $Done; exit 4 }
  Start-Sleep -Seconds 30
}
Write-Output "[r8 finished] $(Get-Date -Format s) $((Get-Content $Wait -Raw).Trim())"
Start-Sleep -Seconds 20
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_r9_cotrain --epochs 4 --bs 512 --workers 8 --base runs\cls\ir_rect_noctx_norm_all\ep8.pt --norm image --pseudo-source runs\research_20261112\cls_ir_norm_ep8.json --pos-top 600 --neg-frac 0.8 --hard-negatives --extra-negatives runs\selftrain_seg0_r6_extra_neg.json --extra-positives runs\cotrain_extra_pos.json 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain" | Out-File -Encoding ascii $Done
exit $t
