# AI CUP solar test 2 hotspot GAN h3 SMOKE (4000 steps), run directly: local edit in the 2f gray domain then per-frame curve; label D real = official modules through the same 2f seg0 rendering (no G02); relaxed low-frequency lock on hot rows. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\hot_gan_colour_v2.py" --cfg h3 --smoke 4000 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --segments "$PSScriptRoot\code\docs\ops\test_segments.json"
exit $LASTEXITCODE
