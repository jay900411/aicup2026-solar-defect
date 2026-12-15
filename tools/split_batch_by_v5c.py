# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（唯讀，只寫一個新批次檔）。前面加一行
#   BATCH = 'runs/research_20261113/completion_batch.json'; OUT = 'runs/research_20261113/completion_batch_driver.json'
# tools/ir_batch_driver.py 只接受「在 v5c 是正常模組」的加入位置（它用 v5c 的組裝程式產生熱點物件與成因句）。
# 這裡把加入位置依 v5c 的標籤分兩路：v5c 是 solar_panel 的寫進新批次檔交給驅動程式；v5c 本來就是 hotspot 的
# （後來被 B 拿掉，例如 rm105），直接輸出 v5c 的物件（同一套組裝程式產生的熱點與成因句）。其他標籤（crack）一律拒絕。
import hashlib, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
BATCH = ROOT/globals()['BATCH']; OUT = ROOT/globals()['OUT']
V5C = ROOT/'runs/submit/v5c/submission.json'
if hashlib.md5(V5C.read_bytes()).hexdigest() != 'a979faa6136919ce1daebede5cd9d4fa':
    raise SystemExit('v5c is not the recorded submission')
v5c = json.loads(V5C.read_text(encoding='utf-8'))
batch = json.loads(BATCH.read_text(encoding='utf-8'))
if batch.get('remove'):
    raise SystemExit('this splitter only handles additions')
to_driver, from_v5c = [], {}
for k, i in batch['add']:
    lab = v5c[k][int(i)]['label']
    if lab == 'solar_panel':
        to_driver.append([k, int(i)])
    elif lab == 'hotspot':
        o = v5c[k][int(i)]
        if set(o) != {'label', 'points', 'reason'} or not str(o['reason']).strip():
            raise SystemExit(f'v5c object {k}:{i} is not a clean hotspot with a reason')
        from_v5c.setdefault(k, {})[str(int(i))] = o
    else:
        raise SystemExit(f'{k}:{i} is {lab} in v5c')
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
OUT.write_text(json.dumps({'add': to_driver, 'remove': []}), encoding='utf-8')
sys.stdout.buffer.write(json.dumps({'to_driver': len(to_driver), 'from_v5c_count': sum(len(v) for v in from_v5c.values()),
                                    'from_v5c': from_v5c}, ensure_ascii=False).encode('utf-8'))
