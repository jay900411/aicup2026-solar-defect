# 在 5090 上執行（GPU 推論，不訓練，11/28 登記）：VLM 依方塊型、長條型兩種熱點定義重問，方塊題（SQ）與長條題（ST）分開、各兩種語序，z＝logit(是)−logit(否) 原樣存。
# 所有輸入同一種處理：80×128 灰階切片 → 同一張色表轉回彩色（≥250 用相機實測的白、≤8 黑）→ 放大到 280×448；不畫框、畫面只有這一片模組。
#   A. 段 0 全部 v25 旗標（部署切片）。
#   B. 正對照：段 0 沒旗標模組 300 片，各做 orig／framed／core／blob（灰階上畫；一半畫在內部、一半貼右緣欄）＋ raw（原始彩色直接拉正、不經色表來回）。
#   C. 訓練集官方標籤：段 0 尺度模擬切片（crops_rect_simhe_s61，obj 偶數列）——G01／G02／G03／G04 官方熱點、G03／G10 有亮斑的正常、各航次一般正常。
# 用法：python vlm_ud2.py dry|full。結果寫到暫存資料夾 aicup_synth/vlm_ud2/result_<mode>.json（full 已存在就拒絕）。
import base64, collections, csv, json, os, pathlib, random, sys, tempfile, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'vlmhn-5bd76ec'
os.environ.update(HF_HOME=str(ROOT / 'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT / 'cache/torch'))
sys.path.insert(1, str(REL / 'src'))
import numpy as np, cv2, torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from spkit.data.ironbow import IronbowLUT
MODE = sys.argv[1] if len(sys.argv) > 1 else 'dry'
assert MODE in ('dry', 'full')
OUT = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth' / 'vlm_ud2'; OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / f'result_{MODE}.json'
if MODE == 'full' and RES.exists():
    raise SystemExit('exists: ' + str(RES))
MODEL = 'Qwen/Qwen3-VL-8B-Instruct'; REV = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
HEAD = '這是無人機拍攝的一片太陽能模組的偽彩色熱影像（已拉正，畫面只有這一片模組）：白色與黃色最熱，橘色與紅色次之，紫色與黑色最冷。模組由一格格方形電池片組成。'
Q = {'sqA': HEAD + '請判斷：這片模組裡，有沒有「一格或相連兩三格的電池片」呈方塊狀亮起來、明顯比同一片模組的其他地方亮？這種亮塊可能在模組內部，也可能貼著邊緣，旁邊有時有黑色的邊。圓形的亮斑、短邊正中央的小亮點、整片均勻偏亮都不算。只回答「是」或「否」。',
     'sqB': HEAD + '圓形的亮斑、短邊正中央的小亮點、整片均勻偏亮都不是熱點。真正的熱點是「一格或相連兩三格的電池片」呈方塊狀亮起來，明顯比同一片模組的其他地方亮，可能在模組內部，也可能貼著邊緣，旁邊有時有黑色的邊。這片模組裡有這種熱點嗎？只回答「是」或「否」。',
     'stA': HEAD + '請判斷：這片模組裡，有沒有一條「長條狀的亮帶」：沿著模組的長邊方向、長度超過長邊的一半、寬度大約兩格電池片，明顯比同一片模組的其他地方亮（亮帶裡可能有白色斑塊）？只回答「是」或「否」。',
     'stB': HEAD + '有一種熱點是「長條狀的亮帶」：沿著模組的長邊方向、長度超過長邊的一半、寬度大約兩格電池片，明顯比同一片模組的其他地方亮，亮帶裡可能有白色斑塊。這片模組裡有這種長條亮帶嗎？只回答「是」或「否」。'}
QN = ['sqA', 'stA'] if MODE == 'dry' else ['sqA', 'sqB', 'stA', 'stB']
FLAGS = json.loads(r"""__FLAG__"""); SEG0 = set(json.loads(r"""__SEG0__"""))
H, W = 128, 80; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
DST = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
t0 = time.time()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


free, total = torch.cuda.mem_get_info()
log('gpu free GB', round(free / 1e9, 1), 'of', round(total / 1e9, 1))
if free < 20e9:
    raise SystemExit('GPU 可用顯存不足 20 GB，不開跑')
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json')); lut.mode = 'nearest'
pal = np.asarray(lut.palette, np.float32)
pal_gray = lut.to_gray(np.rint(pal).clip(0, 255).astype(np.uint8)[None, :, :])[0].astype(np.float32)
G2C = np.zeros((256, 3), np.uint8)
for v in range(256):
    G2C[v] = np.rint(pal[int(np.argmin(np.abs(pal_gray - v)))]).clip(0, 255)
G2C[250:] = (245, 252, 245); G2C[:9] = 0


def color(gray):  # 80×128 灰階 → 280×448 彩色（BGR）
    return cv2.resize(G2C[np.asarray(gray).astype(np.uint8)], (280, 448), interpolation=cv2.INTER_CUBIC)


# ---- A／B：段 0 部署切片 ----
rows0 = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
man0 = {f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}": int(r['idx']) for r in rows0}
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
det = json.loads((ROOT / 'runs/submit/v5c/det_ir.json').read_text(encoding='utf-8'))['pred']
kk_of = {pathlib.Path(k).stem: k for k in det}
fset = set(FLAGS)
unf = sorted(k for k in man0 if k not in fset)
rng = random.Random(61); pick = sorted(rng.sample(unf, 300))


def collapse(x):
    x = np.clip(x, 9, 254)
    return np.where(x >= 238, 254, np.where(x >= 226, 224, x))


def layers(r, edge):
    s = r.uniform(11, 17); cy = r.uniform(10 + s / 2, H - 10 - s / 2)
    cx = (W - s / 2 - r.uniform(0.0, 3.0)) if edge else r.uniform(8 + s / 2, W - 16 - s / 2)
    x0, x1, y0, y1 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2
    sg = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))  # noqa: E731
    core = sg((xx - x0) / 0.6) * sg((x1 - xx) / 0.6) * sg((yy - y0) / 0.6) * sg((y1 - yy) / 0.6)
    a = r.uniform(70, 120); fr = np.zeros((H, W), np.float32)
    sides = [0, 1, 3] if edge else [0, 1, 2, 3]
    for sd in r.sample(sides, r.choice([1, 2, 2, 3])):
        t = r.uniform(2.0, 3.5); h = 0.5 * s * r.uniform(0.8, 1.05); dep_ = r.uniform(0.7, 1.0)
        rc = lambda u: np.where(np.abs(u) < h, 0.5 * (1 + np.cos(np.pi * u / h)), 0.0)  # noqa: E731
        if sd == 0:
            b = sg((xx - (x0 - t)) / 0.4) * sg((x0 - xx) / 0.4) * rc(yy - cy)
        elif sd == 2:
            b = sg((xx - x1) / 0.4) * sg(((x1 + t) - xx) / 0.4) * rc(yy - cy)
        elif sd == 1:
            b = sg((yy - (y0 - t)) / 0.4) * sg((y0 - yy) / 0.4) * rc(xx - cx)
        else:
            b = sg((yy - y1) / 0.4) * sg(((y1 + t) - yy) / 0.4) * rc(xx - cx)
        fr = np.maximum(fr, b * dep_)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.42 * s) ** 2))
    return a * core, r.uniform(70, 130) * fr, a * 1.15 * blob


def orderings(points):
    p = np.asarray(points, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0); p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return [np.roll(q, -s, axis=0).astype(np.float32) for q in (p, p[::-1]) for s in range(4)]


_fc = {}


def raw_crop(key, dep):  # 原始彩色直接拉正；頂點順序取和部署切片相關最高者
    s, o = key.split('|'); kk = kk_of[s]
    if kk not in _fc:
        _fc.clear(); _fc[kk] = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / kk), cv2.IMREAD_COLOR)
    img = _fc[kk]; best = None
    for q in orderings(det[kk][int(o)]['points']):
        c = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, DST), (W, H), flags=cv2.INTER_LINEAR)
        r_ = float(np.corrcoef(lut.to_gray(c).astype(np.float32).ravel(), dep.astype(np.float32).ravel())[0, 1])
        if best is None or r_ > best[0]:
            best = (r_, c)
    return cv2.resize(best[1], (280, 448), interpolation=cv2.INTER_CUBIC), best[0]


items = []  # (tag, bgr 280×448)
prem_meta = []
npick = 2 if MODE == 'dry' else len(pick)
for n, key in enumerate(pick[:npick]):
    dep = np.asarray(arr0[man0[key], 0]); g = dep.astype(np.float32); black = dep <= 8
    edge = (n % 2 == 1)
    Lc, Lf, Lb = layers(rng, edge)
    ver = {'orig': g, 'framed': collapse(g + Lc) - Lf, 'core': collapse(g + Lc), 'blob': collapse(g + Lb)}
    for v, x in ver.items():
        x = np.clip(np.rint(x), 9, 254).astype(np.uint8); x[black] = dep[black]
        items.append((f'P|{n}|{v}', color(x)))
    rc_, corr = raw_crop(key, dep)
    items.append((f'P|{n}|raw', rc_)); prem_meta.append({'key': key, 'edge': edge, 'raw_corr': round(corr, 3)})
flag_keys = FLAGS[:6] if MODE == 'dry' else FLAGS
for key in flag_keys:
    items.append((f'F|{key}', color(arr0[man0[key], 0])))
# ---- C：訓練集（段 0 尺度模擬切片） ----
DT = ROOT / 'data/derived/crops_rect_simhe_s61'
rowsT = [r for r in csv.DictReader(open(DT / 'manifest_IR.csv', encoding='utf-8')) if int(r['obj']) % 2 == 0 and r['label'] in ('hotspot', 'solar_panel')]
arrT = np.load(DT / 'crops_IR.npy', mmap_mode='r')
S1 = json.loads((REL / 'v3b_stage1_out.json').read_text(encoding='utf-8'))
spot = {(r[2], int(r[3])) for r in S1['train'] if r[1] == 'normal' and r[5] >= 0}
grp = collections.defaultdict(list)
for r in rowsT:
    g_ = r['group']
    if r['label'] == 'hotspot':
        grp[f'{g_}_hot'].append(r)
    elif (r['key'], int(r['obj']) // 2) in spot:
        grp[f'{g_}_spot'].append(r)
    else:
        grp[f'{g_}_norm'].append(r)
rt = random.Random(62); train_meta = {}
WANT = [('G01_hot', 999), ('G02_hot', 60), ('G03_hot', 999), ('G04_hot', 60), ('G03_spot', 60), ('G10_spot', 60), ('G02_spot', 40),
        ('G01_norm', 40), ('G02_norm', 40), ('G03_norm', 40), ('G04_norm', 40), ('G10_norm', 40)]
for name, cap in WANT:
    rs = grp.get(name, [])
    if name == 'G02_hot':  # 每張影格最多一列
        byf = {}
        for r in rs:
            byf.setdefault(r['frame'], r)
        rs = list(byf.values())
    rs = sorted(rs, key=lambda r: int(r['idx']))
    if len(rs) > cap:
        rs = [rs[i] for i in sorted(rt.sample(range(len(rs)), cap))]
    if MODE == 'dry':
        rs = rs[:1]
    train_meta[name] = {'rows': len(rs), 'frames': len({r['frame'] for r in rs}), 'pool': len(grp.get(name, []))}
    for r in rs:
        items.append((f"T|{name}|{r['idx']}", color(arrT[int(r['idx']), 0])))
log('items', len(items), 'train', json.dumps(train_meta), round(time.time() - t0), 's')
proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
tok = proc.tokenizer; tok.padding_side = 'left'
YES = tok.encode('是', add_special_tokens=False); NO = tok.encode('否', add_special_tokens=False)
assert len(YES) == 1 and len(NO) == 1
YES, NO = YES[0], NO[0]
log('model loaded', round(time.time() - t0), 's')
# bf16 的輸出 logit 只有 0.125～0.25 的解析度；改抓 lm_head 的輸入（最後一個位置的隱狀態），用 float32 重算 是−否，避免同分。
_h = {}
head = getattr(model, 'lm_head', None)
if head is not None:
    head.register_forward_pre_hook(lambda m, inp: _h.__setitem__('x', inp[0].detach()))
    WD = (head.weight[YES].float() - head.weight[NO].float())
    BD = float(head.bias[YES] - head.bias[NO]) if getattr(head, 'bias', None) is not None else 0.0
log('float32 z', head is not None)
res = collections.defaultdict(dict); dry = {}; maxdiff = 0.0
for qn in QN:
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': Q[qn]}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    for b in range(0, len(items), 16):
        batch = items[b:b + 16]
        ims = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for _, im in batch]
        enc = proc(text=[text] * len(batch), images=ims, return_tensors='pt', padding=True)
        if b == 0:
            dry[qn] = {'template_text': text, 'pixel_values_shape': list(enc['pixel_values'].shape), 'grid': (enc['image_grid_thw'][0].tolist() if 'image_grid_thw' in enc else None),
                       'input_len': int(enc['input_ids'].shape[1])}
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.inference_mode():
            lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        lp = torch.log_softmax(lg, -1)
        z16 = (lg[:, YES] - lg[:, NO])
        if head is not None and 'x' in _h:
            z32 = _h['x'][:, -1, :].float() @ WD + BD
            maxdiff = max(maxdiff, float((z32 - z16).abs().max()))
        else:
            z32 = z16
        for j, (tag, _) in enumerate(batch):
            res[tag][qn] = [round(float(z32[j]), 5), round(float(lp[j, YES].exp() + lp[j, NO].exp()), 4)]
        if (b // 16) % 25 == 0:
            log(qn, 'scored', b + len(batch), '/', len(items), round(time.time() - t0), 's')
log('max |z32 - z16|', round(maxdiff, 4))
out = {'mode': MODE, 'q': Q, 'qn': QN, 'dry': dry, 'z32_vs_z16_maxdiff': round(maxdiff, 4), 'prem_meta': prem_meta, 'train_meta': train_meta, 'scores': res, 'seconds': round(time.time() - t0)}
if MODE == 'dry':
    tiles = [np.concatenate([im, np.full((448, 4, 3), 255, np.uint8)], 1) for _, im in items[:24]]
    rowsimg = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles) - len(tiles) % 8, 8)]
    ok, buf = cv2.imencode('.jpg', np.concatenate(rowsimg, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    out['sheet'] = base64.b64encode(buf.tobytes()).decode(); out['sheet_tags'] = [t for t, _ in items[:24]]
RES.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
log('done', round(time.time() - t0), 's ->', RES.name)
if MODE == 'dry':
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
