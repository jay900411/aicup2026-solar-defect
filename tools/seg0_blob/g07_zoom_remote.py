# 經 stdin 送到 5090（只讀訓練集）：G07 全部 EO 影格的總覽圖（檔名編號不是拍攝順序、48 張對不上只是沒測到）。
# 每張縮小，畫官方標註：裂縫框紅色粗線、正常框淡綠細線；左上角寫檔名。用來數「暗弧裂縫板出現在畫面裡」的有幾張、被標的有幾張。
import base64, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
tr = ROOT / 'data/train/9_16_train_set/train'
ge = load_train_gt(str(tr), modalities=('EO',))
grp = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
ks = [k for k in ge if stem(k) in ('train_0007', 'train_0479', 'train_0495', 'train_0681', 'train_0904', 'train_0561', 'train_0710', 'train_0811')]
ks = sorted(ks, key=lambda k: ['train_0007', 'train_0479', 'train_0495', 'train_0681', 'train_0904', 'train_0561', 'train_0710', 'train_0811'].index(stem(k)))
TW = 640; tiles = []
for k in ks:
    im = cv2.imread(str(tr / 'EO' / 'image' / pathlib.Path(k).name), cv2.IMREAD_COLOR)
    s = TW / im.shape[1]; th = int(round(im.shape[0] * s))
    sm = cv2.resize(im, (TW, th), interpolation=cv2.INTER_AREA)
    for o in ge[k]:
        P = np.round(np.asarray(o['points'], np.float32) * s).astype(np.int32)
        if o['label'] == 'crack':
            cv2.polylines(sm, [P], True, (0, 0, 255), 2)
        else:
            cv2.polylines(sm, [P], True, (120, 200, 120), 1)
    nc = sum(o['label'] == 'crack' for o in ge[k])
    cv2.rectangle(sm, (0, 0), (TW, 18), (0, 0, 0), -1)
    cv2.putText(sm, f"{stem(k)}{'  CRACK' if nc else ''}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255) if nc else (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(sm)
th = max(t.shape[0] for t in tiles); C = 2; R = (len(tiles) + C - 1) // C
canvas = np.full((R * (th + 4), C * (TW + 4), 3), 255, np.uint8)
for i, t in enumerate(tiles):
    r, c = divmod(i, C); canvas[r * (th + 4):r * (th + 4) + t.shape[0], c * (TW + 4):c * (TW + 4) + TW] = t
ok, buf = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(json.dumps({'n': len(ks), 'crack_frames': [stem(k) for k in ks if any(o['label'] == 'crack' for o in ge[k])], 'jpg': base64.b64encode(buf.tobytes()).decode()}))
