"""在一份已核對的底版上加入一組異常物件（由遠端組裝程式產生、含成因句），產生新增量測檔。

用法：
  python3 -I tools/compose_additions.py --base <底版 submission.json> --base-md5 <MD5> \
      --objects <JSON：{positions: [[影像鍵, 編號], ...], objects: {影像鍵: {編號: 物件}}}> --label hotspot|crack \
      --kit-dir <官方評分套件> --out <輸出 submission.json>
核對：底版 MD5 正確；每個位置原本是 solar_panel；新物件的標籤是 --label、框和底版相同、成因句不空白；
     輸出和底版的差異剛好是這些位置；官方檢查通過；不覆寫既有檔案。
"""
import argparse
import collections
import hashlib
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.v11_plan import compose, diff_positions  # noqa: E402


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=pathlib.Path, required=True)
    ap.add_argument('--base-md5', required=True)
    ap.add_argument('--objects', type=pathlib.Path, required=True)
    ap.add_argument('--label', choices=('hotspot', 'crack'), required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    blob = a.base.read_bytes()
    require(hashlib.md5(blob).hexdigest() == a.base_md5, 'base MD5 is not the expected one')
    base = json.loads(blob.decode('utf-8'))
    doc = json.loads(a.objects.read_text(encoding='utf-8'))
    pos = {(k, int(i)) for k, i in doc['positions']}
    over = {}
    for k, i in pos:
        require(k in base and 0 <= i < len(base[k]), f'{k}:{i} does not exist in the base')
        require(base[k][i]['label'] == 'solar_panel', f'{k}:{i} is already {base[k][i]["label"]}')
        obj = doc['objects'][k][str(i)]
        require(obj['label'] == a.label and set(obj) == {'label', 'points', 'reason'} and str(obj['reason']).strip(),
                f'{k}:{i}: the new object is not a clean {a.label} with a reason')
        over[(k, i)] = obj
    new = compose(base, over)  # compose 會擋下框不同的物件
    require(diff_positions(base, new) == pos, 'changes are not exactly the given positions')
    require(not a.out.exists(), f'refusing to overwrite {a.out}')
    a.out.parent.mkdir(parents=True, exist_ok=False)
    staged = a.out.with_suffix('.staged.json')
    staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(a.kit_dir/'make_submission.py'), '--check', str(staged),
                          '--test-images', str(a.kit_dir/'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); a.out.parent.rmdir()
        raise SystemExit('official check failed\n' + chk.stdout + chk.stderr)
    staged.rename(a.out)
    data = a.out.read_bytes()
    labels = collections.Counter(o['label'] for objs in new.values() for o in objs)
    print(json.dumps({'out': str(a.out), 'added': len(pos), 'hotspot': labels['hotspot'], 'crack': labels['crack'],
                      'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
