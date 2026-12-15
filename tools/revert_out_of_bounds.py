"""新框超出影像範圍的物件退回原框（11/13 AIdea 拒收 v13_geoB 後加上）。

背景：v13_geoB 通過官方套件的格式檢查，卻被 AIdea 以「上傳檔案不合規則」拒收。它和上次成功上傳的 v12B_fullopt 唯一的
實質差別，是逐邊貼齊把少數貼著影像邊緣的框推到影像外約 13 像素（EO y=−13.5、IR y=525.0）；v12B 只有不超過 1.5 像素的
越界（偵測器原本就有）。官方套件只檢查 |座標| ≤ 1e6，平台顯然有更嚴的檢查。

做法：新檔中任何一點超出 [0, 寬]×[0, 高] 的物件，points 換回同位置原框（old 檔，必須是平台接受過的框）；標籤、成因句不動。
核對：兩檔 MD5 正確、影像與物件一一對應且標籤／成因句相同；輸出中所有越界的點都和原框完全相同（只剩平台接受過的越界）；
     輸出和新檔只差在被退回的物件的 points；官方檢查通過；不覆寫既有檔案。
用法：python3 -I tools/revert_out_of_bounds.py --new <新框 submission.json> --new-md5 <MD5> --old <原框 submission.json> --old-md5 <MD5> \
        --sizes <{"sizes": {影像鍵: [寬, 高]}}> --kit-dir <官方套件> --out <輸出 submission.json>
"""
import argparse, collections, hashlib, json, pathlib, subprocess, sys


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def load(p, md5):
    b = p.read_bytes()
    require(hashlib.md5(b).hexdigest() == md5, f'{p}: MD5 is not the expected one')
    return json.loads(b.decode('utf-8'))


def outside(pts, w, h):
    return any(x < 0 or y < 0 or x > w or y > h for x, y in pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', type=pathlib.Path, required=True); ap.add_argument('--new-md5', required=True)
    ap.add_argument('--old', type=pathlib.Path, required=True); ap.add_argument('--old-md5', required=True)
    ap.add_argument('--sizes', type=pathlib.Path, required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True); ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    new, old = load(a.new, a.new_md5), load(a.old, a.old_md5)
    sizes = json.loads(a.sizes.read_text(encoding='utf-8'))['sizes']
    require(set(new) == set(old) and set(new) <= set(sizes), 'image keys differ or sizes are missing')
    out, reverted, by_mod = {}, [], collections.Counter()
    for k in new:
        require(len(new[k]) == len(old[k]), f'{k}: object counts differ')
        w, h = sizes[k]; rows = []
        for i, (n, o) in enumerate(zip(new[k], old[k])):
            require(n['label'] == o['label'] and n.get('reason') == o.get('reason'), f'{k}:{i}: label or reason differs')
            if outside(n['points'], w, h) and n['points'] != o['points']:  # 和原框相同的越界是原框本來就有的，平台接受過
                rows.append(dict(n, points=o['points'])); reverted.append((k, i)); by_mod['EO' if '/EO/' in k else 'IR'] += 1
            else:
                rows.append(n)
        out[k] = rows
    # 只剩原框本來就有的越界（平台接受過）
    left = [(k, i) for k in out for i, o in enumerate(out[k]) if outside(o['points'], *sizes[k])]
    require(all(out[k][i]['points'] == old[k][i]['points'] for k, i in left), 'an out-of-image box is not identical to the old box')
    over = max((max(max(-x, -y, x - sizes[k][0], y - sizes[k][1]) for x, y in out[k][i]['points']) for k, i in left), default=0.0)
    changed = {(k, i) for k in out for i, (x, y) in enumerate(zip(new[k], out[k])) if x != y}
    require(changed == set(reverted), 'changes are not exactly the reverted objects')
    require(not a.out.exists(), f'refusing to overwrite {a.out}')
    a.out.parent.mkdir(parents=True, exist_ok=False)
    staged = a.out.with_suffix('.staged.json')
    staged.write_bytes(json.dumps(out, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(a.kit_dir/'make_submission.py'), '--check', str(staged),
                          '--test-images', str(a.kit_dir/'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); a.out.parent.rmdir()
        raise SystemExit('official check failed\n' + chk.stdout + chk.stderr)
    staged.rename(a.out)
    blob = a.out.read_bytes()
    print(json.dumps({'out': str(a.out), 'reverted': len(reverted), 'reverted_by_modality': dict(by_mod),
                      'reverted_positions': [[k, i] for k, i in reverted],
                      'remaining_out_of_image_objects': len(left), 'remaining_max_overshoot_px': round(over, 2),
                      'hotspot': sum(o['label'] == 'hotspot' for v in out.values() for o in v),
                      'bytes': len(blob), 'md5': hashlib.md5(blob).hexdigest()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
