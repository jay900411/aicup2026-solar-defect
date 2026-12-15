"""從一份已核對的底版拿掉一組模組（改回正常模組 solar_panel，框不動），產生移除量測檔。

用法：
  python3 -I tools/compose_removal.py --base <底版 submission.json> --base-md5 <MD5> \
      --positions <JSON 檔> --key <JSON 內的清單名稱> --expect-label crack|hotspot \
      --kit-dir <官方評分套件> --out <輸出 submission.json> [--only-gray <含 colored 旗標的 JSON>]
positions 檔的格式：{清單名稱: [[影像鍵, 物件編號], ...]}。
核對：底版 MD5 正確；每個位置原本都是 expect-label；輸出和底版的差異剛好是這些位置，而且只改成 solar_panel、去掉成因句、框不動；
     給了 --only-gray 就要求每個位置都在灰階 IR 影像；官方檢查通過；不覆寫既有檔案。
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
    ap.add_argument('--positions', type=pathlib.Path, required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--expect-label', choices=('crack', 'hotspot'), required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--only-gray', type=pathlib.Path)
    a = ap.parse_args()
    blob = a.base.read_bytes()
    require(hashlib.md5(blob).hexdigest() == a.base_md5, 'base MD5 is not the expected one')
    base = json.loads(blob.decode('utf-8'))
    pos = {(k, int(i)) for k, i in json.loads(a.positions.read_text(encoding='utf-8'))[a.key]}
    require(pos, 'no positions')
    colored = json.loads(a.only_gray.read_text(encoding='utf-8'))['colored'] if a.only_gray else None
    for k, i in pos:
        require(k in base and 0 <= i < len(base[k]), f'{k}:{i} does not exist in the base')
        require(base[k][i]['label'] == a.expect_label, f'{k}:{i} is {base[k][i]["label"]}, expected {a.expect_label}')
        if colored is not None:
            require(k.startswith('test/IR/') and not colored[k], f'{k} is not a gray IR image')
    new = compose(base, {(k, i): {'label': 'solar_panel', 'points': base[k][i]['points']} for k, i in pos})
    require(diff_positions(base, new) == pos, 'changes are not exactly the given positions')
    require(a.out.exists() is False, f'refusing to overwrite {a.out}')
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
    print(json.dumps({'out': str(a.out), 'removed': len(pos), 'hotspot': labels['hotspot'], 'crack': labels['crack'],
                      'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
