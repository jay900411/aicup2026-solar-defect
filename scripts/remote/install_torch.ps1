# install_torch.ps1 - install PyTorch (CUDA 12.8 wheels, needed for RTX 5090 sm_120) into envs\py311. ASCII only. Run detached via wmi_start.ps1.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Py = "$Root\envs\py311\python.exe"
$env:PIP_CACHE_DIR = "$Root\cache\pip"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'
Write-Output "[start] $(Get-Date -Format s)"
& $Py -m pip install --no-warn-script-location torch torchvision --index-url https://download.pytorch.org/whl/cu128 2>&1 | ForEach-Object { "$_" }
Write-Output "[pip exit] $LASTEXITCODE $(Get-Date -Format s)"
& $Py -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available());print('device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none');print('capability',torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'none');x=torch.ones(2,2,device='cuda') if torch.cuda.is_available() else None;print('matmul ok',(x@x).sum().item() if x is not None else 'skipped')" 2>&1 | ForEach-Object { "$_" }
Write-Output "[done] $(Get-Date -Format s)"
