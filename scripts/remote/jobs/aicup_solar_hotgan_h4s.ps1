# AI CUP solar test 2 hotspot GAN h4 SMOKE (4000 steps), run directly: h3 + hotspot locations from the deterministic 2f regeneration (bright region kept bright and contrasted, dark frame kept, colour D ignores the hotspot area). ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\hot_gan_colour_v2.py" --cfg h4 --smoke 4000 --boxes "$PSScriptRoot\inputs\v49b.json" --boxes-sha256 2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e --segments "$PSScriptRoot\code\docs\ops\test_segments.json"
exit $LASTEXITCODE
