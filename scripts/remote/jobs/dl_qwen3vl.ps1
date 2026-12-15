# dl_qwen3vl.ps1 - download Qwen/Qwen3-VL-8B-Instruct (Apache-2.0, ~17.5 GB) into the data-disk HF cache. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$env:HF_HOME = "$Root\cache\hf"; $env:HF_HUB_OFFLINE = '0'; $env:HF_HUB_ENABLE_HF_TRANSFER = '0'
& "$Root\envs\py311\python.exe" -X utf8 -c "from huggingface_hub import snapshot_download; p = snapshot_download('Qwen/Qwen3-VL-8B-Instruct'); print('[dl] done', p)"
"DONE exit=$LASTEXITCODE" | Set-Content "$Root\logs\dl_qwen3vl.DONE"
