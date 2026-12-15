# AI CUP solar: crack VLM held-out study (fold 3), queued after the EO crack refiner job. ASCII only.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\crack_vlm_study.py" --after runs/synth_keep/aicup_synth/crack_gan_jobs/aicup_solar_crackgan_e1/DONE
exit $LASTEXITCODE
