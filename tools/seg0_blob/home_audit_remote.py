# 經 stdin 送到 5090（只讀）：帳號家目錄（C:）的頂層項目與大小——規定 C: 只放 .ssh、.conda；看本專案在 C: 上還有什麼。
# 另外算 aicup_synth 裡「權重與結果」（arm*、vlm*、小資料夾）和「訓練切片」（merged*、simhe*）各多大，以及 D: 剩餘。
import json, os, shutil, pathlib
H = pathlib.Path.home()


def size(p):
    if p.is_file():
        return p.stat().st_size
    t = 0
    for root, dirs, files in os.walk(p):
        for f in files:
            try:
                t += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return t


top = []
for p in sorted(H.iterdir()):
    try:
        top.append([p.name, round(size(p) / 1e9, 3), p.is_dir()])
    except Exception as e:  # noqa: BLE001
        top.append([p.name, None, repr(e)[:60]])
A = H / 'aicup_synth'
parts = {'weights_results': 0, 'crops': 0, 'loose': 0}
if A.exists():
    for p in A.iterdir():
        n = size(p)
        if p.is_file():
            parts['loose'] += n
        elif p.name.startswith(('merged', 'simhe')):
            parts['crops'] += n
        else:
            parts['weights_results'] += n
keep = sorted([str(p.relative_to(H / 'aicup_keep')).replace('\\', '/'), round(p.stat().st_size / 1e6, 1)] for p in (H / 'aicup_keep').rglob('*') if p.is_file())[:30] if (H / 'aicup_keep').exists() else []
print(json.dumps({'home_top': sorted(top, key=lambda x: -(x[1] or 0))[:25], 'aicup_synth_parts_gb': {k: round(v / 1e9, 2) for k, v in parts.items()},
                  'aicup_keep_files': keep, 'free_gb': {d: round(shutil.disk_usage(d).free / 1e9, 2) for d in ('C:\\', 'D:\\')}}, ensure_ascii=False))
