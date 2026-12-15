# AI CUP solar: fold-1 (G04 held out) comparison of VLM training arms: gray-augmented and colour-augmented, each with synthetic 2f hotspots. ASCII only.
# Lives at the root of its code_releases package; started once through wmi_start.ps1 with a fresh, named log.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\vlm_aug_study.py" --run --set syn
exit $LASTEXITCODE
