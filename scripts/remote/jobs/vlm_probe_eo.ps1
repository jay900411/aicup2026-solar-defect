# vlm_probe_eo.ps1 - Qwen3-VL-8B probes on EO crack (training data, cross-flight folds): frozen features + logreg, and zero-shot yes/no. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$env:HF_HOME = "$Root\cache\hf"; $env:HF_HUB_OFFLINE = '1'
$O = "$Root\runs\vlm_probe\EO"
foreach ($m in 'feat', 'zeroshot', 'eval-feat', 'eval-zs') {
  $bs = if ($m -eq 'zeroshot') { '8' } else { '16' }
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag "vlm_probe_eo_$m" -Script "tools\vlm_probe.py" -ArgList "'--root;$Root;--mod;EO;--mode;$m;--out;$O;--bs;$bs'"
}
