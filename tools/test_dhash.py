# 用法：經 stdin 在 5090 執行（CPU、只讀測試影像像素做雜湊，不看內容、不讀標註）：替測試集 EO／IR 每張影像算 64 位元 dHash，
# 含 7 種翻轉／旋轉變體，存到 runs/research_20261113/test_dhash.json，供外部資料下載後做「是否和測試影像重複」的自動比對。
# dHash 先縮到 9×8 灰階，對非等比縮放（例如匯出時拉成 640×640）與 JPEG 重壓都不敏感。
import json, pathlib, sys
import numpy as np
import cv2
R = pathlib.Path(sys.executable).parents[2]
OUT = R/'runs/research_20261113/test_dhash.json'
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
roots = [p for p in R.joinpath('data').rglob('test') if p.is_dir() and (p/'IR'/'image').exists()]
assert len(roots) == 1, roots
test_root = roots[0]


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def variants(g):
    return {'id': g, 'fh': cv2.flip(g, 1), 'fv': cv2.flip(g, 0), 'r180': cv2.rotate(g, cv2.ROTATE_180),
            'r90': cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE), 'r270': cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE),
            'tr': cv2.transpose(g), 'atr': cv2.flip(cv2.transpose(g), -1)}


out = {}
for mod in ('IR', 'EO'):
    for p in sorted((test_root/mod/'image').glob('*.jpg')):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        out[f'test/{mod}/image/{p.name}'] = {'wh': [int(im.shape[1]), int(im.shape[0])], 'h': {k: format(dhash(v), '016x') for k, v in variants(g).items()}}
OUT.write_text(json.dumps(out), encoding='utf-8')
hs = [v['h']['id'] for v in out.values()]
print('TEST_HASH', json.dumps({'images': len(out), 'IR': sum(k.startswith('test/IR') for k in out), 'EO': sum(k.startswith('test/EO') for k in out),
                               'distinct_id_hashes': len(set(hs)), 'out': str(OUT.relative_to(R))}))
