# 經 stdin 送到 5090（只讀）：目視「模擬像不像」用的兩區對照圖（中文標題、每張只有兩區，診斷不放）。
# 上區＝真實：段 0 測試影像的部署切片（runs/submit/v5c/crops_ir，模型實際看到的灰階）。
# 下區＝模擬：這次臂 4x 訓練用的段 0 尺度切片（merged4x_s61 裡新種子批次 b1–b3 的列，已加 σ1.3 模糊），每型隨機抽（固定種子）。
# P＝{'sheets': [{'name':..., 'sections': [{'title':..., 'bg':[B,G,R], 'rows': [{'label':..., 'keys':[...]} 或 {'label':..., 'kinds':[[kind, n], ...]}]}]}], 'seed': int}
import base64, csv, json, pathlib, random, re, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
P = json.loads(r"""__P__""")
H, W = 128, 80; CW, CH = W / 6.0, H / 10.0; z = 2
man0 = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man0[(pathlib.Path(r['key']).stem, int(r['obj']))] = int(r['idx'])
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
S = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'merged4x_s61'
arrs = np.load(S / 'crops_IR.npy', mmap_mode='r')
by_kind = {}
for r in csv.DictReader(open(S / 'manifest_IR.csv', encoding='utf-8')):
    if r['group'] == 'EXT' and re.match(r'synthb[123]/', r['key']):
        by_kind.setdefault(re.sub(r'\d+', '#', r['key'].split('/')[-1]), []).append(int(r['idx']))
rng = random.Random(P['seed'])
FONT = None
try:
    from PIL import Image, ImageDraw, ImageFont
    for fp in (r'C:\Windows\Fonts\msjh.ttc', r'C:\Windows\Fonts\mingliu.ttc', r'C:\Windows\Fonts\msyh.ttc'):
        try:
            FONT = (ImageFont.truetype(fp, 22), ImageFont.truetype(fp, 18)); break
        except Exception:
            continue
except Exception:
    pass


def tile(g, txt):
    t = cv2.cvtColor(cv2.resize(np.asarray(g), (W * z, H * z), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    for j in range(1, 6):
        cv2.line(t, (int(j * CW * z), 0), (int(j * CW * z), H * z - 1), (0, 140, 255), 1)
    for j in range(1, 10):
        cv2.line(t, (0, int(j * CH * z)), (W * z - 1, int(j * CH * z)), (0, 140, 255), 1)
    cv2.rectangle(t, (0, 0), (t.shape[1], 12), (0, 0, 0), -1)
    cv2.putText(t, txt, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def header(text, width, bg, big):
    h = 36 if big else 28
    img = np.zeros((h, width, 3), np.uint8); img[:] = bg
    if FONT is None:
        cv2.putText(img, text.encode('ascii', 'replace').decode(), (6, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 5 if big else 3), text, font=FONT[0 if big else 1], fill=(255, 255, 255)); return np.asarray(im)


out = {'kinds_available': {k: len(v) for k, v in by_kind.items()}}
for sh in P['sheets']:
    Wl = 6 * (W * z + 4)
    blocks = []
    picked = {}
    for sec in sh['sections']:
        blocks.append(header(sec['title'], Wl, tuple(sec['bg']), True))
        for row in sec['rows']:
            blocks.append(header(row['label'], Wl, (40, 40, 40), False))
            ts = []
            if 'keys' in row:
                for k in row['keys']:
                    s, o = k.split('|'); ts.append(tile(arr0[man0[(s, int(o))], 0], k))
            else:
                for kind, n in row['kinds']:
                    ids = rng.sample(by_kind[kind], n)
                    picked.setdefault(kind, []).extend(ids)
                    ts += [tile(arrs[i, 0], f'sim {i}') for i in ids]
            line = []
            for t in ts:
                line += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
            line = np.concatenate(line, 1)
            blocks.append(np.pad(line, ((0, 0), (0, Wl - line.shape[1]), (0, 0))))
        blocks.append(np.full((14, Wl, 3), 90, np.uint8))
    ok, buf = cv2.imencode('.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    out[sh['name']] = {'jpg': base64.b64encode(buf.tobytes()).decode(), 'picked_sim_idx': picked}
print(json.dumps(out, ensure_ascii=False))
