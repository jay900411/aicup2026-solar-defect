# setup_baseline_env.ps1 - create a separate Python 3.12 env (conda-forge only) for the official baseline and install its requirements. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Conda = $env:SP_CONDA; if (-not $Conda) { $Conda = Join-Path (Split-Path -Parent (Split-Path -Parent $Root)) 'miniconda3\Scripts\conda.exe' }
$Env312 = "$Root\envs\py312"
$Base = "$Root\baseline\aicup_tutorial\aicup_pv_baseline"
$env:PIP_CACHE_DIR = "$Root\cache\pip"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'
Write-Output "[start] $(Get-Date -Format s)"
if (-not (Test-Path "$Env312\python.exe")) {
  & $Conda create -y -q --prefix $Env312 --override-channels -c conda-forge python=3.12 pip 2>&1 | ForEach-Object { "$_" }
}
& "$Env312\python.exe" -m pip install -q --no-warn-script-location torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | ForEach-Object { "$_" }
& "$Env312\python.exe" -m pip install -q --no-warn-script-location -r "$Base\requirements.txt" 2>&1 | ForEach-Object { "$_" }
& "$Env312\python.exe" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" 2>&1 | ForEach-Object { "$_" }
Write-Output "[done] $(Get-Date -Format s)"
