# gcv_noctx.ps1 - cross-flight (group holdout) benchmark with module-only input (no context), 80x128 rect crops.
# Same settings as gcv_v1 (12 epochs) except --no-context. EO folds A,C,B then IR folds A,B,C. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag gcv_noctx_eo -Script "tools\gcv_cls.py" -ArgList "'--root;$Root;--tag;gcv_noctx;--epochs;12;--folds;A,C,B;--mods;EO;--no-context'"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag gcv_noctx_ir -Script "tools\gcv_cls.py" -ArgList "'--root;$Root;--tag;gcv_noctx;--epochs;12;--folds;A,B,C;--mods;IR;--no-context'"
