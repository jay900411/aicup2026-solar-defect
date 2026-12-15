"""在一份已核對的底版上，把指定位置的熱點改回正常（solar_panel、拿掉成因句），產生拿掉量測檔。

用法：
  python3 -I tools/compose_removals.py --base <底版 submission.json> --base-md5 <MD5> \
      --positions <JSON：[[影像鍵, 編號], ...]> --kit-dir <官方評分套件> --out <輸出 submission.json>
核對：底版 MD5 正確；每個位置原本是 hotspot；輸出和底版的差異剛好是這些位置的標籤改成 solar_panel、成因句拿掉，框完全相同；
     其他影像、其他物件、順序都不變；熱點少 n、正常多 n、裂縫不變；官方檢查通過；不覆寫既有檔案。印出摘要（各標籤數、MD5）。
"""
import argparse
import collections
import hashlib
import json
import pathlib
import subprocess
import sys


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def relabel(base, positions):
    """回傳新的提交內容：positions 裡的物件改成 solar_panel、只保留 label 與 points。"""
    want = collections.defaultdict(set)
    for k, i in positions:
        want[k].add(i)
    new = {}
    for k, objs in base.items():
        out = []
        for i, o in enumerate(objs):
            if i in want.get(k, ()):
                out.append({'label': 'solar_panel', 'points': o['points']})
            else:
                out.append(o)
        new[k] = out
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=pathlib.Path, required=True)
    ap.add_argument('--base-md5', required=True)
    ap.add_argument('--positions', type=pathlib.Path, required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    blob = a.base.read_bytes()
    require(hashlib.md5(blob).hexdigest() == a.base_md5, 'base MD5 is not the expected one')
    base = json.loads(blob.decode('utf-8'))
    pos = [(k, int(i)) for k, i in json.loads(a.positions.read_text(encoding='utf-8'))]
    require(pos and len(set(pos)) == len(pos), 'positions must be a non-empty list without duplicates')
    for k, i in pos:
        require(k in base and 0 <= i < len(base[k]), f'position out of range: {k} {i}')
        require(base[k][i]['label'] == 'hotspot', f'not a hotspot in the base: {k} {i}')
    new = relabel(base, pos)
    ps = set(pos)
    require(set(new) == set(base), 'image keys changed')
    for k in base:
        require(len(new[k]) == len(base[k]), f'{k}: object count changed')
        for i, (o, n) in enumerate(zip(base[k], new[k])):
            if (k, i) in ps:
                require(n == {'label': 'solar_panel', 'points': o['points']}, f'{k} {i}: relabel is not exact')
            else:
                require(n == o, f'{k} {i}: an untouched object changed')
    lb = collections.Counter(o['label'] for objs in base.values() for o in objs)
    ln = collections.Counter(o['label'] for objs in new.values() for o in objs)
    require(lb['hotspot'] - ln['hotspot'] == len(pos) and ln['solar_panel'] - lb['solar_panel'] == len(pos), 'label counts do not match')
    require(lb['crack'] == ln['crack'], 'crack count changed')
    require(a.out.exists() is False and a.out.parent.exists() is False, f'refusing to overwrite {a.out.parent}')
    a.out.parent.mkdir(parents=True)
    staged = a.out.with_suffix('.staged.json')
    staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(a.kit_dir/'make_submission.py'), '--check', str(staged),
                          '--test-images', str(a.kit_dir/'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); a.out.parent.rmdir()
        raise SystemExit('official check failed\n' + chk.stdout + chk.stderr)
    staged.rename(a.out)
    data = a.out.read_bytes()
    print(json.dumps({'out': str(a.out), 'removed': len(pos), 'solar_panel': ln['solar_panel'], 'hotspot': ln['hotspot'], 'crack': ln['crack'],
                      'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
