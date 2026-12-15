"""把一份已核對底版的模組框換成新幾何（只改 points，標籤、成因句等其他欄位一律不動），產生新提交檔。

用法：
  python3 -I tools/compose_geometry.py --base <底版 submission.json> --base-md5 <MD5> \
      --geometry <IR.json> [<EO.json> ...] --parts <parts.json> --apply seg0,gray,EO,pseudocolor_other \
      --kit-dir <官方評分套件> --out <輸出 submission.json>
geometry 檔（tools/geometry_v13.py 產生）：{影像鍵: {'old': [每個物件的四點], 'new': [每個物件的新四點]}}。
parts 檔：{影像鍵: 'seg0' | 'pseudocolor_other' | 'gray' | 'EO'}，--apply 指定要換哪幾部分。
核對：底版 MD5 正確；每張影像的物件數和 old 相同、每個物件的現有框和 old 逐點相差 ≤0.051（提交檔的座標存到小數第一位，
     偵測檔是完整精度，四捨五入的差最多 0.05；這個容差遠小於模組尺寸，足以證明位置對得上）；新框同樣存到小數第一位；
     新框必須是 4 個有限點、凸、面積比 old 在 [0.7, 1.4]、角點移動不超過 old 短邊的 45%，否則該物件保留原框（計數回報）；
     輸出和底版只差在 points；官方檢查通過；不覆寫既有檔案。
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import subprocess
import sys


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def area(q):
    return abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))) / 2


def convex(q):
    s = []
    for j in range(4):
        a, b, c = q[j], q[(j + 1) % 4], q[(j + 2) % 4]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in s) or all(v < 0 for v in s)


def short_side(q):
    return min(math.dist(q[i], q[(i + 1) % 4]) for i in range(4))


def align(q_new, q_old):
    """新框的角點順序可能和舊框差一個循環位移或方向（新框沿用偵測器原始框的順序），
    取讓「最大角點移動」最小的那個順序；回傳 (重排後的新框, 最大角點移動)。"""
    best = None
    for r in (False, True):
        seq = list(reversed(q_new)) if r else list(q_new)
        for s in range(4):
            cand = seq[s:] + seq[:s]
            mv = max(math.dist(p, o) for p, o in zip(cand, q_old))
            if best is None or mv < best[1]:
                best = (cand, mv)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=pathlib.Path, required=True)
    ap.add_argument('--base-md5', required=True)
    ap.add_argument('--geometry', type=pathlib.Path, nargs='+', required=True)
    ap.add_argument('--parts', type=pathlib.Path, required=True)
    ap.add_argument('--apply', required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    blob = a.base.read_bytes()
    require(hashlib.md5(blob).hexdigest() == a.base_md5, 'base MD5 is not the expected one')
    base = json.loads(blob.decode('utf-8'))
    parts = json.loads(a.parts.read_text(encoding='utf-8'))
    apply = set(a.apply.split(','))
    require(apply <= {'seg0', 'pseudocolor_other', 'gray', 'EO'}, f'unknown part in --apply: {apply}')
    new = {k: [dict(o) for o in objs] for k, objs in base.items()}
    stats = collections.defaultdict(collections.Counter)
    for gpath in a.geometry:
        geo = json.loads(gpath.read_text(encoding='utf-8'))
        for k, d in geo.items():
            require(k in base, f'{k} not in base')
            require(k in parts, f'{k} has no part label')
            old, nq = d['old'], d['new']
            require(len(base[k]) == len(old) == len(nq), f'{k}: object count differs ({len(base[k])}, {len(old)}, {len(nq)})')
            for i, (o, q_old) in enumerate(zip(base[k], old)):
                require(len(o['points']) == len(q_old) and all(abs(x - y) <= 0.051 for p, r in zip(o['points'], q_old) for x, y in zip(p, r)),
                        f'{k}:{i} current points do not match the geometry file')
            if parts[k] not in apply:
                stats[parts[k]]['skipped_images'] += 1
                continue
            for i, (q_old, q_new) in enumerate(zip(old, nq)):
                ok = len(q_old) == 4 and len(q_new) == 4 and all(math.isfinite(v) for p in q_new for v in p)
                if ok:
                    q_new, move = align(q_new, q_old)
                    ok = convex(q_new) and 0.7 <= area(q_new) / max(area(q_old), 1e-9) <= 1.4 and move <= 0.45 * short_side(q_old)
                if not ok:
                    stats[parts[k]]['kept_old_failed_check'] += 1
                    continue
                new[k][i]['points'] = [[round(float(x), 1), round(float(y), 1)] for x, y in q_new]
                stats[parts[k]]['replaced'] += 1
    for k in base:
        require(len(new[k]) == len(base[k]), f'{k}: object count changed')
        for o0, o1 in zip(base[k], new[k]):
            require({kk: v for kk, v in o0.items() if kk != 'points'} == {kk: v for kk, v in o1.items() if kk != 'points'},
                    f'{k}: a field other than points changed')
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
    print(json.dumps({'out': str(a.out), 'applied': sorted(apply), 'stats': {p: dict(c) for p, c in stats.items()},
                      'hotspot': labels['hotspot'], 'crack': labels['crack'], 'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
