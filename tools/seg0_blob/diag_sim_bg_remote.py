# 經 stdin 送到 5090（只讀，除錯用的診斷，不用於目視判斷）：指定的模擬列，找出它畫在哪一張訓練影格的哪一片模組，
# 拿同一片模組「沒畫任何東西」的段 0 尺度切片（data/derived/crops_rect_simhe_s61，原始標註）並排比，看亮塊是不是背景原本就有。
import base64, csv, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
IDS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [82975, 68999]
S = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'merged4x_s61'
rows = list(csv.DictReader(open(S / 'manifest_IR.csv', encoding='utf-8')))
arr = np.load(S / 'crops_IR.npy', mmap_mode='r')
R = ROOT / 'data/derived/crops_rect_simhe_s61'
real = {}
for r in csv.DictReader(open(R / 'manifest_IR.csv', encoding='utf-8')):
    real[(pathlib.Path(r['key']).stem, int(r['obj']))] = (int(r['idx']), r['label'], r['group'])
rarr = np.load(R / 'crops_IR.npy', mmap_mode='r')
out = {}; tiles = []
for i in IDS:
    k = rows[i]['key']; _, st, j, kind = k.split('/')
    hit = real.get((st, 2 * int(j)))
    out[str(i)] = {'key': k, 'real_row': hit}
    a = cv2.resize(np.asarray(arr[i, 0]), (160, 256), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(np.asarray(rarr[hit[0], 0]), (160, 256), interpolation=cv2.INTER_CUBIC) if hit else np.zeros_like(a)
    tiles.append(np.concatenate([a, np.full((256, 6), 255, np.uint8), b, np.full((256, 16), 0, np.uint8)], 1))
ok, buf = cv2.imencode('.png', np.concatenate(tiles, 1))
out['png'] = base64.b64encode(buf.tobytes()).decode()
print(json.dumps(out, ensure_ascii=False))
