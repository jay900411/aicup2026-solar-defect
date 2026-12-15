# vlm_zs_full_test.ps1 - Qwen3-VL-8B zero-shot: (1) all EO training rows (threshold table), (2) all EO test modules (det boxes of v3a, identical to v1b/v5), (3) IR probes on training (sample zero-shot + frozen features) for hotspots. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$env:HF_HOME = "$Root\cache\hf"; $env:HF_HUB_OFFLINE = '1'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag vlm_zs_eo_full -Script "tools\vlm_probe.py" -ArgList "'--root;$Root;--mod;EO;--mode;zeroshot;--n-normal;1000000;--out;$Root\runs\vlm_probe\EO_full;--bs;16'"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag vlm_thr_eo -Script "tools\vlm_thr.py" -ArgList "'--dir;$Root\runs\vlm_probe\EO_full;--mod;EO'"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag vlm_zs_eo_test -Script "tools\vlm_probe.py" -ArgList "'--root;$Root;--mod;EO;--mode;zs-test;--det;$Root\runs\submit\v3a\det_eo.json;--out;$Root\runs\vlm_probe\EO_test;--bs;16'"
foreach ($m in 'zeroshot', 'eval-zs', 'feat', 'eval-feat') {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag "vlm_probe_ir_$m" -Script "tools\vlm_probe.py" -ArgList "'--root;$Root;--mod;IR;--mode;$m;--out;$Root\runs\vlm_probe\IR;--bs;16'"
}
