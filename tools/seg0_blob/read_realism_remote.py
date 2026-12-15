import pathlib, sys
A = pathlib.Path(sys.executable).parents[2] / 'runs' / 'synth_keep' / 'aicup_synth'
print((A / 'v3_realism.json').read_text(encoding='utf-8') if (A / 'v3_realism.json').exists() else 'missing')
