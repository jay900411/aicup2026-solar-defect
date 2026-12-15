"""量測公開／私有切分比例用的檔案（11/17）：在底版的指定影格裡，每張隨機拿掉同一比例 r 的正常框（solar_panel）。

用法：
  python3 -I tools/compose_drop_normals.py --base <底版 submission.json> --base-md5 <MD5> --frames <JSON：影像鍵清單> \
      --r 0.22 --seed 0 --kit-dir <官方評分套件> --out <輸出 submission.json>
核對：底版 MD5 正確；指定影格都在底版裡；輸出和底版的差異剛好是被拿掉的那些正常框（其他影格、其他物件、順序、成因句完全相同）；
     熱點與裂縫數量不變；官方檢查通過；不覆寫既有檔案。印出摘要（拿掉數、各標籤數、MD5）。
"""
import argparse
import collections
import hashlib
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.probe import drop_normals  # noqa: E402


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=pathlib.Path, required=True)
    ap.add_argument('--base-md5', required=True)
    ap.add_argument('--frames', type=pathlib.Path, required=True)
    ap.add_argument('--r', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    blob = a.base.read_bytes()
    require(hashlib.md5(blob).hexdigest() == a.base_md5, 'base MD5 is not the expected one')
    base = json.loads(blob.decode('utf-8'))
    frames = json.loads(a.frames.read_text(encoding='utf-8'))
    require(isinstance(frames, list) and frames, 'frames must be a non-empty JSON list')
    require(all(isinstance(k, str) and k.startswith('test/IR/') and k in base for k in frames), 'every frame must be an IR key of the base')
    new, removed = drop_normals(base, frames, a.r, seed=a.seed)
    gone = collections.defaultdict(set)
    for k, i in removed:
        gone[k].add(i)
    require(set(new) == set(base), 'image keys changed')
    for k in base:
        want = [o for i, o in enumerate(base[k]) if i not in gone.get(k, set())]
        require(new[k] == want, f'{k}: output is not the base minus the removed normals')
    require(all(base[k][i]['label'] == 'solar_panel' for k, i in removed), 'a removed object is not solar_panel')
    lb = collections.Counter(o['label'] for objs in base.values() for o in objs)
    ln = collections.Counter(o['label'] for objs in new.values() for o in objs)
    require(lb['hotspot'] == ln['hotspot'] and lb['crack'] == ln['crack'], 'anomaly counts changed')
    require(lb['solar_panel'] - ln['solar_panel'] == len(removed), 'solar_panel count does not match the removals')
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
    print(json.dumps({'out': str(a.out), 'frames': len(set(frames)), 'removed': len(removed), 'r': a.r, 'seed': a.seed,
                      'solar_panel': ln['solar_panel'], 'hotspot': ln['hotspot'], 'crack': ln['crack'],
                      'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
