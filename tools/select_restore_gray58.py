"""v30a_restore_gray58 的選取（2026-11-25）：在 v25 上要補回哪 58 個灰階熱點，寫成 tools/compose_additions.py 的物件清單。

規則（submissions.md 2026-11-25 03:56 登記）：
  1. v11_drop93gray 相對 v11_drop10crack 拿掉的灰階 IR 熱點（93 個，兩檔同清單、逐物件比）。
  2. 扣掉 v19_reshoot35 相對 v17_geoEO 加回的 35 個（公開實測 h≈0）。v11 物件用多邊形 IoU（須 ≥0.5）對到 v17。
  3. 其餘 58 個對到 v25：v17 與 v25 同清單的影格直接同編號，否則再用 IoU；在 v25 必須是 solar_panel。
  4. 新物件：label hotspot、框用 v25 的、成因句用 v11_drop10crack 同物件的原句。
灰階影格＝docs/ops/test_segments.json 裡 colored＝0 的航段（每個航段要嘛全偽彩色、要嘛全灰階，已核對）。

用法：
  python3 -I tools/select_restore_gray58.py --upload-dir <各版 submission 所在資料夾> --out <物件清單 json>
重現 v30a：
  python3 -I tools/compose_additions.py --base <v25 submission.json> --base-md5 300658af95cf1bae189b9925c3625e5e \
      --objects docs/ops/v30a_restore_gray58_objects.json --label hotspot --kit-dir <官方評分套件> --out <輸出>
  （MD5 應為 c20f43360c6ff2ef4e5cfd97c37ad7e0）
"""
import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from spkit.coverage_guard import iou  # noqa: E402

V25_MD5 = '300658af95cf1bae189b9925c3625e5e'


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def best(objs, pts):
    sc = [(iou(pts, o['points']), i) for i, o in enumerate(objs)]
    return max(sc) if sc else (0.0, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upload-dir', type=pathlib.Path, required=True)
    ap.add_argument('--segments', type=pathlib.Path, default=ROOT/'docs/ops/test_segments.json')
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    L = lambda v: json.loads((a.upload_dir/v/'submission.json').read_text(encoding='utf-8'))  # noqa: E731
    blob = (a.upload_dir/'v25_eoms_glob_crack1/submission.json').read_bytes()
    require(hashlib.md5(blob).hexdigest() == V25_MD5, 'v25 MD5 mismatch')
    v25 = json.loads(blob.decode('utf-8'))
    v11b, v11d, v17, v19 = L('v11_drop10crack'), L('v11_drop93gray'), L('v17_geoEO'), L('v19_reshoot35')
    segs = json.loads(a.segments.read_text(encoding='utf-8'))
    gray_frames = set()
    for s in segs:
        fr = s['frames'] if isinstance(s['frames'], list) else json.loads(s['frames'].replace("'", '"'))
        require(s.get('colored', 0) in (0, len(fr)), f'segment {s["seg"]} is mixed')
        if s.get('colored', 0) == 0:
            gray_frames.update(map(str, fr))
    gray = [k for k in v11b if '/IR/' in k and pathlib.PurePosixPath(k).stem in gray_frames]
    rm93 = [(k, j) for k in gray for j, (o, p) in enumerate(zip(v11b[k], v11d[k])) if o['label'] == 'hotspot' and p['label'] != 'hotspot']
    require(len(rm93) == 93, f'expected 93 removed gray hotspots, got {len(rm93)}')
    require(all(v11b[k][j]['points'] == v11d[k][j]['points'] for k, j in rm93), 'v11 files are not aligned')
    add35 = {(k, j) for k in gray for j, (o, p) in enumerate(zip(v17[k], v19[k])) if p['label'] == 'hotspot' and o['label'] != 'hotspot'}
    require(len(add35) == 35, f'expected 35 v19 additions, got {len(add35)}')
    map17 = {}
    for k, j in rm93:
        s, i = best(v17[k], v11b[k][j]['points'])
        require(s >= 0.5, f'{k}:{j} has no v17 match (IoU {s:.2f})')
        map17[(k, j)] = i
    rest = [kj for kj in rm93 if (kj[0], map17[kj]) not in add35]
    require(len(rest) == 58, f'expected 58, got {len(rest)}')
    positions, objects = [], {}
    for k, j in rest:
        i17 = map17[(k, j)]
        if [o['points'] for o in v17[k]] == [o['points'] for o in v25[k]]:
            i = i17
        else:
            s, i = best(v25[k], v17[k][i17]['points'])
            require(s >= 0.5, f'{k}:{j} has no v25 match (IoU {s:.2f})')
        require(v25[k][i]['label'] == 'solar_panel', f'{k}:{i} is {v25[k][i]["label"]} in v25')
        positions.append([k, i])
        objects.setdefault(k, {})[str(i)] = {'label': 'hotspot', 'points': v25[k][i]['points'], 'reason': v11b[k][j]['reason']}
    positions.sort()
    doc = {'note': 'v30a_restore_gray58：v25 補回 11/11 v11_drop93gray 拿掉、且不在 v19_reshoot35 那 35 個裡的 58 個灰階熱點'
                   '（框用 v25 的，成因句用 v11 當時的原句）。用 tools/compose_additions.py --label hotspot 套在 v25 上重現。',
           'positions': positions, 'objects': {k: objects[k] for k in sorted(objects)}}
    require(not a.out.exists(), f'refusing to overwrite {a.out}')
    a.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'out': str(a.out), 'positions': len(positions)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
