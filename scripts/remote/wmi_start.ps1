# wmi_start.ps1 - start a .ps1 detached from the SSH session via WMI (survives disconnect); stdout+stderr go to -Log.
# Usage: powershell -File wmi_start.ps1 -Script <ps1> -Log <log> [-ScriptArgs "-Data x -Name y"]
param([string]$Script, [string]$Log, [string]$ScriptArgs = "")
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$cmd ="cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$Script`" $ScriptArgs > `"$Log`" 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Root }
[Console]::Out.WriteLine('wmi create ' + $r.ReturnValue + ' pid ' + $r.ProcessId)
