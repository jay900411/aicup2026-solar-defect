# run_py.ps1 - generic detached runner for a python script in the repo on the 5090 (use via wmi_start.ps1). ASCII only.
# Usage: powershell -File run_py.ps1 -Script <relative path under code\> -ArgList 'arg1;arg2;...' -Tag <name>  (tokens separated by ; to avoid quoting)
param([string]$Script, [string]$ArgList = "", [string]$Tag = "job")
$ErrorActionPreference = 'Continue'
$ArgList = $ArgList.Trim("'")  # the value must be passed in single quotes so PowerShell does not read a leading - as a parameter name
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$env:SP_ROOT = $Root
$Py = "$Root\envs\py311\python.exe"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) script=$Script args=$ArgList"
$argv = @("-X", "utf8", "$Root\code\$Script")
if ($ArgList -ne "") { $argv += ($ArgList -split ";") }
& $Py @argv 2>&1 | ForEach-Object { "$_" }
Write-Output "[exit] $LASTEXITCODE $(Get-Date -Format s)"
"DONE exit=$LASTEXITCODE" | Out-File -FilePath "$Root\logs\$Tag.DONE" -Encoding ascii
