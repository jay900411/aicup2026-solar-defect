# AI CUP solar test 2 VLM full fit = official native gray (untouched) + hotspot GAN h7 pseudo-colour synthetic pairs with the post-hoc uniform faint frame fix (h7dme170: dark marks faded to one faint outline, palette colour difference 170 = reviewed sample 2 (chosen for training); v-e leaves inside marks that would not get lighter as h7; board-edge lines untouched; everything else byte-identical to h7); score pseudo-colour frames in raw colour. Launched only after training is explicitly approved. ASCII only. Rerun of v15 (v15 finished the fit but was stopped at the start of scoring because another program took GPU memory).
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SP_ROOT = $Root
$env:TEMP = "$Root\cache\tmp"; $env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Root
& "$Root\envs\py311\python.exe" -I -B -u -X utf8 "$PSScriptRoot\code\tools\vlm_aug_job.py" --run --base "$PSScriptRoot\inputs\v49b.json" --name aicup_solar_test2_colourgan_v16 --arm colourgan --synth runs/synth_keep/aicup_synth/vlm2f_g1 --refined runs/synth_keep/aicup_synth/hot_gan_colour/h7dme170/refined
exit $LASTEXITCODE
