"""可見光（EO）裂縫 VLM：留出比較與部署打分（12/03 晚：裂縫也用合成圖擴充、給 VLM 訓練）。
由 tools/vlm_train_ir_aug.py 改出（同模型、同 LoRA 目標、同 BCE on z＝logit[是]−logit[否]、同排程與逐輪結清尾批），差別：
- 可見光彩色影格、官方類別 crack 對 solar_panel；只有「直接問」（不附範例圖：真裂縫只在 G04，範例須來自別的航次，這一折湊不出）。
  問法描述三種外觀（白斑／破裂碎點／大片圓弧暗區）——這些外觀是看過全部訓練標註（含留出的 G01、G07）寫的，對每一臂同樣有利，判讀時記明。
- --zero-shot：不訓練，直接用原模型打分（可部署的零樣本候選）。
- --synth：合成裂縫第四版（crack_synth_eo.py）；--refined：GAN 精修後的小塊（crack_gan_eo.py 的 refined/），只把「精修後−精修前」疊回原圖。
  來源影格在留出折的合成列不用。每輪以固定種子抽 synth_frac×真裂縫數「對」（同影格一正一負），權重 1。
- 留出：--fold 3（split_gray4：G01、G07、G10、G12）全部模組打分；另對測試集 v49b 的 57 個裂縫框＋固定抽樣 3,000 個可見光正常框打分（部署影像上的正對照）。
- --test-eo：另對 v49b 全部可見光框打分（部署用；可配 --fold 0＝全部訓練、沒有留出）。
只寫 runs/research_20261203/crack_vlm_folds/<新子目錄>/result.json（不覆寫、不存 adapter）。只讀訓練標註與測試影像，不讀任何測試標註。
"""
import argparse
import collections
import functools
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crack_synth_eo as cs  # noqa: E402
from vlm_train_ir_aug import MODEL, REV, TARGETS, crop  # noqa: E402
sys.path.pop(0)

CRACK_PROMPT = ('這是一張無人機拍攝的太陽能板陣列可見光影像的局部。綠框框住的是一片太陽能模組。'
                '請判斷綠框內這片模組上是否有裂縫或損傷，例如白色斑點、破裂的紋路與碎點，或大片的圓弧形暗區。'
                '只回答「是」或「否」。')
OUT_DIR = 'runs/research_20261203/crack_vlm_folds'
BOXES_SHA = '2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e'   # v49b
N_TEST_NORMAL = 3000


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def out_error(root, out):
    want = (pathlib.Path(root)/OUT_DIR).resolve()
    return None if want in pathlib.Path(out).resolve().parents else f'結果須另存在 {OUT_DIR} 的新子目錄'


def test_control_keys(boxes, seed=20261203):
    """部署影像上的正對照：v49b 全部可見光裂縫框＋固定抽樣 N 個可見光正常框（鍵＝影格|框編號）。"""
    eo = sorted(k for k in boxes if '/EO/' in k)
    cracks = [f'{k}|{i}' for k in eo for i, o in enumerate(boxes[k]) if o['label'] == 'crack']
    normals = [f'{k}|{i}' for k in eo for i, o in enumerate(boxes[k]) if o['label'] != 'crack']
    return cracks, sorted(random.Random(seed).sample(normals, min(N_TEST_NORMAL, len(normals))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', help='結果的新資料夾；--check-batch 不寫結果，不帶此項')
    ap.add_argument('--zero-shot', action='store_true'); ap.add_argument('--check-batch', action='store_true')
    ap.add_argument('--synth', default=''); ap.add_argument('--refined', default=''); ap.add_argument('--synth-frac', type=float, default=.5)
    ap.add_argument('--survival-gate', default='', help='精修器的 metrics.json：畫痕存活中位數 < --survival-min 的型別改用未精修小塊（被抹掉的不當裂縫教）')
    ap.add_argument('--survival-min', type=float, default=.5)
    ap.add_argument('--exclude-pairs', default='', help='JSON（含 "pairs" 清單）：這些合成對整對（正＋負）不用——12/04：沒有真實的白天暗弧，白天亮板子上的合成暗弧要踢掉')
    ap.add_argument('--survival-v2', default='', help='裂縫 GAN 第二版的 survival_v2.json：逐張決定（存活才用精修），貼回用第二版 final_frame（整張套光線＋細部修改）')
    ap.add_argument('--code', required=True); ap.add_argument('--split-json', required=True); ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--boxes', required=True, help='v49b submission.json（測試框；核對指紋）')
    ap.add_argument('--test-eo', action='store_true', help='另對 v49b 全部可見光框打分（部署用）')
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--neg-per-pos', type=float, default=4.0)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch-infer', type=int, default=16)
    ap.add_argument('--eval-limit', type=int, default=0)
    a = ap.parse_args()
    if a.refined and not a.synth: ap.error('--refined 需要 --synth')
    if a.survival_v2 and (not a.refined or a.survival_gate): ap.error('--survival-v2 需要 --refined，且不能和舊的 --survival-gate 同用')
    if a.zero_shot and a.synth: ap.error('零樣本不訓練，不收 --synth')
    if a.fold not in (0, 1, 2, 3, 4) or (a.fold == 0 and not a.test_eo): ap.error('--fold 0（全部訓練）只用在部署打分（--test-eo）')
    if a.check_batch:
        if a.out: ap.error('--check-batch 不收 --out')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''; cv2.setNumThreads(1); out = None
    else:
        if not a.out: ap.error('需指定 --out')
        out = (ROOT/a.out).resolve(); err = out_error(ROOT, out)
        if err: ap.error(err)
        if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
    braw = pathlib.Path(a.boxes).read_bytes()
    if hashlib.sha256(braw).hexdigest() != BOXES_SHA: raise SystemExit('測試框檔指紋不是 v49b')
    boxes = json.loads(braw)
    sys.path.insert(1, str(pathlib.Path(a.code)))
    random.seed(a.seed); np.random.seed(a.seed)
    from spkit.data.labelme import load_train_gt
    from spkit.vlm_hardneg import epoch_samples
    train_root = ROOT/'data/train/9_16_train_set/train'; test_root = ROOT/'data/test/9_30_test_set'
    split = {str(k): int(v) for k, v in load(a.split_json).items()}
    gt = load_train_gt(str(train_root), modalities=('EO',))
    missing = sorted(k for k in gt if pathlib.Path(k).stem not in split)
    if missing: raise SystemExit(f'{len(missing)} EO training frames missing from the split, e.g. {missing[:3]}')
    is_train = lambda k: a.fold == 0 or split[pathlib.Path(k).stem] != a.fold  # noqa: E731
    items = {f'{k}|{j}': (k, j, o['label'] == 'crack') for k in sorted(gt) for j, o in enumerate(gt[k])
             if len(o['points']) >= 2 and o['label'] in ('crack', 'solar_panel')}
    pos = sorted(i for i, (k, j, c) in items.items() if c and is_train(k))
    pool = sorted(i for i, (k, j, c) in items.items() if not c and is_train(k))
    held = sorted(i for i, (k, j, c) in items.items() if not is_train(k))
    if a.eval_limit: held = held[:a.eval_limit]
    if not pos and not a.zero_shot: raise SystemExit('no training positives')
    n_neg = int(round(a.neg_per_pos * len(pos)))
    t_crack, t_norm = test_control_keys(boxes)
    test_all = [f'{k}|{i}' for k in sorted(boxes) if '/EO/' in k for i in range(len(boxes[k]))] if a.test_eo else []
    synth = {}; refined = pathlib.Path(a.refined) if a.refined else None
    if a.synth:
        sd = pathlib.Path(a.synth); sman = load(sd/'manifest.json')
        if sman.get('patch_wh') != [cs.PW, cs.PH]: raise SystemExit('合成小塊尺寸不符')
        for r0 in sman['rows']:
            if is_train(r0['source']): synth[f'{r0["source"]}|{100000 + int(r0["row"])}'] = r0
        if a.exclude_pairs:
            ex_ = {int(p_) for p_ in load(a.exclude_pairs)['pairs']}; n0_ = len(synth)
            synth = {k: r0 for k, r0 in synth.items() if int(r0['pair']) not in ex_}
            print('[exclude-pairs]', json.dumps({'file': a.exclude_pairs, 'pairs': len(ex_), 'rows_before': n0_, 'rows_after': len(synth)}), flush=True)
        if not synth: raise SystemExit('no usable synthetic rows')
        if refined is not None and not all((refined/pathlib.Path(r0['patch']).name).is_file() for r0 in synth.values()):
            raise SystemExit('精修小塊不完整')
    refined_kinds = set()
    if refined is not None:
        refined_kinds = {r0['kind'] for r0 in synth.values()}
        if a.survival_gate:
            surv = load(a.survival_gate)['survival_by_kind']
            if not refined_kinds <= set(surv): raise SystemExit('存活報告沒涵蓋全部型別')
            refined_kinds = {k for k in refined_kinds if surv[k]['median'] >= a.survival_min}
            print('[survival]', json.dumps({k: round(surv[k]['median'], 3) for k in sorted(surv)}), 'refined kinds', sorted(refined_kinds), flush=True)
    surv2 = tfs2 = None; nbs2 = {}
    if a.survival_v2:
        import crack_gan_eo_v2 as v2
        tfp = refined/'transforms.json' if (refined/'transforms.json').is_file() else refined.parent/'transforms.json'   # e3c 以前只寫在上一層
        surv2 = load(a.survival_v2); tfs2 = load(tfp)
        nbp = refined/'neighbours.json'
        if nbp.is_file():
            nbs2 = load(nbp)
            miss = [e['name'] for v in nbs2.values() for e in v if e['name'] not in tfs2 or not (refined/e['name']).is_file()]
            if miss: raise SystemExit(f'鄰居精修不完整：{len(miss)} 個（例 {miss[:3]}）')
        print('[survival] v2 transforms', tfp.as_posix().split('/')[-2:], 'neighbours', json.dumps({'pairs': len(nbs2), 'modules': sum(len(v) for v in nbs2.values())}), flush=True)
        need_names = {pathlib.Path(r0['patch']).name for r0 in synth.values()}
        if not need_names <= set(tfs2): raise SystemExit('transforms.json 沒涵蓋全部合成列')
        if not {pathlib.Path(r0['patch']).name for r0 in synth.values() if r0['label'] == 'crack'} <= set(surv2): raise SystemExit('survival_v2.json 沒涵蓋全部正例')
        refined_kinds = set()
        pc = collections.Counter((surv2[pathlib.Path(r0['patch']).name]['kind'], surv2[pathlib.Path(r0['patch']).name]['pass']) for r0 in synth.values() if r0['label'] == 'crack')
        print('[survival-v2]', json.dumps({f'{k}|{"pass" if ok else "fail"}': n for (k, ok), n in sorted(pc.items())}), flush=True)
    s_pair = collections.defaultdict(list)
    for k, r0 in synth.items(): s_pair[r0['pair']].append(k)
    pairs_ok = sorted(p for p, ks in s_pair.items() if len(ks) == 2)
    n_syn = int(round(a.synth_frac * len(pos))) if synth else 0
    setup = {'fold': a.fold, 'train_pos': len(pos), 'neg_pool': len(pool), 'n_neg_per_epoch': n_neg, 'held': len(held),
             'held_crack': sum(1 for i in held if items[i][2]),
             'held_flights': sorted({split[pathlib.Path(items[i][0]).stem] for i in held}),
             'train_pos_frames': len({items[i][0] for i in pos}), 'test_control': [len(t_crack), len(t_norm)], 'test_all': len(test_all),
             'zero_shot': a.zero_shot, 'synth': {'dir': a.synth or None, 'refined': a.refined or None, 'refined_kinds': sorted(refined_kinds),
                                                  'survival_gate': a.survival_gate or None, 'survival_v2': a.survival_v2 or None, 'exclude_pairs': a.exclude_pairs or None, 'rows_usable': len(synth),
                                                  'pairs_usable': len(pairs_ok), 'pairs_per_epoch': n_syn,
                                                  'kinds': dict(collections.Counter(r0['kind'] for r0 in synth.values() if r0['label'] == 'crack'))}}

    def label_of(iid): return int(synth[iid]['label'] == 'crack') if iid in synth else int(items[iid][2])
    def frame_of(iid): return synth[iid]['source'] if iid in synth else items[iid][0]

    def epoch_batches(ep):
        r = random.Random(a.seed * 1000 + ep)
        samp = epoch_samples(pos, pool, set(), n_neg, 'ctrl', 1.0, r)
        if n_syn:
            rs = random.Random(f'synth|{a.seed}|{ep}')
            for p in rs.sample(pairs_ok, min(n_syn, len(pairs_ok))): samp += [(k, label_of(k), 1.0) for k in sorted(s_pair[p])]
        by_frame = collections.defaultdict(list)
        for iid, y, w in samp: by_frame[iid.rsplit('|', 1)[0]].append((iid, y, w))
        fr = sorted(by_frame); r.shuffle(fr); seq = []
        for k in fr: xs = by_frame[k]; r.shuffle(xs); seq += xs
        return [seq[s:s + a.micro] for s in range(0, len(seq), a.micro)]

    schedules = [] if a.zero_shot else [epoch_batches(e) for e in range(a.epochs)]
    per_epoch = [len(m) for m in schedules]; total = sum(math.ceil(n / a.accum) for n in per_epoch)
    sh = hashlib.sha256()
    for ep, batches in enumerate(schedules):
        flip = random.Random(a.seed * 7919 + ep)
        for mb in batches:
            if any(not is_train(frame_of(k)) or label_of(k) != y for k, y, _ in mb): raise ValueError('排程含留出資料或錯誤標籤')
            sh.update(json.dumps([ep, [(k, y, w, flip.random() < .5) for k, y, w in mb]], separators=(',', ':')).encode() + b'\n')
    setup.update(epoch_microbatches=per_epoch, planned_steps=total, target_plan_sha256=sh.hexdigest(), prompt=CRACK_PROMPT)
    print('[setup]', json.dumps(setup, ensure_ascii=False), flush=True)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor
    if a.check_batch: torch.set_num_threads(1)
    else: torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True); proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1: raise SystemExit('yes/no must each be a single token')

    @functools.lru_cache(maxsize=64)
    def train_frame(key):
        im = cv2.imread(str(train_root/'EO'/'image'/pathlib.Path(key).name), cv2.IMREAD_COLOR)
        if im is None: raise FileNotFoundError(key)
        return im

    @functools.lru_cache(maxsize=32)
    def test_frame(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None: raise FileNotFoundError(key)
        return im

    def item_crop(iid):
        k, j = iid.rsplit('|', 1); return crop(train_frame(k), cs.quad_of(gt[k][int(j)], np, cv2))

    def test_crop(tk):
        k, i = tk.rsplit('|', 1); return crop(test_frame(k), np.asarray(boxes[k][int(i)]['points'], np.float32))

    @functools.lru_cache(maxsize=16)
    def synth_frame(pair):
        rows = [synth[k] for k in sorted(s_pair[pair])]; src = rows[0]['source']; sd = pathlib.Path(a.synth)
        def window_of(r): return cv2.imread(str(sd/r['window_png']), cv2.IMREAD_COLOR)
        def delta_of(r):
            orig = cv2.imread(str(sd/r['patch']), cv2.IMREAD_COLOR); ref = cv2.imread(str(refined/pathlib.Path(r['patch']).name), cv2.IMREAD_COLOR)
            return ref.astype(np.int16) - orig.astype(np.int16)
        if surv2 is not None:   # 第二版：正例那張存活才整對用精修（整張套光線＋細部修改），否則整對用手繪原樣
            p0 = next(r for r in rows if r['label'] == 'crack'); ok = surv2[pathlib.Path(p0['patch']).name]['pass']
            ref_of = (lambda r: cv2.imread(str(refined/pathlib.Path(r['patch']).name), cv2.IMREAD_COLOR)) if ok else (lambda r: None)
            tf_of = (lambda r: tfs2[pathlib.Path(r['patch']).name]) if ok else (lambda r: None)
            def nb_img(name):
                im = cv2.imread(str(refined/name), cv2.IMREAD_COLOR)
                if im is None: raise FileNotFoundError(name)
                return im
            ex = [(np.asarray(e['quad'], np.float32), nb_img(e['name']), tfs2[e['name']]) for e in nbs2.get(str(int(pair)), [])] if ok else []
            return v2.final_frame(train_frame(src), rows, window_of, ref_of, tf_of, cs, np, cv2, extra=ex)
        use_ref = refined is not None and rows[0]['kind'] in refined_kinds   # 存活不過的型別用未精修
        return cs.compose_pair(train_frame(src), rows, window_of, delta_of if use_ref else None, np, cv2)

    def synth_crop(iid):
        r0 = synth[iid]; return crop(synth_frame(r0['pair']), np.asarray(r0['quad'], np.float32))

    def train_queries(mb, flip):
        keys, ims, ys, ws = [], [], [], []
        for iid, y, w in mb:
            if y not in (0, 1) or y != label_of(iid) or not is_train(frame_of(iid)): raise ValueError('訓練目標和標註不符')
            im = synth_crop(iid) if iid in synth else item_crop(iid)
            keys.append(iid); ims.append(im[:, ::-1].copy() if flip.random() < 0.5 else im); ys.append(float(y)); ws.append(float(w))
        return keys, ims, ys, ws

    def cpu_inputs(ims_bgr, keys):
        if not keys or len(ims_bgr) != len(keys): raise ValueError('每個待判鍵必須精確對應一張輸入圖')
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': CRACK_PROMPT}]}] for _ in keys]
        images = [Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in ims_bgr]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        batch = proc(text=texts, images=images, return_tensors='pt', padding=True)
        if batch['input_ids'].shape[0] != len(keys) or len(batch['image_grid_thw']) != len(keys) or not batch['attention_mask'][:, -1].all():
            raise ValueError('處理後的題數、圖數或末 token 位置不符')
        return batch

    def zscore(model, ims_bgr, keys):
        batch = cpu_inputs(ims_bgr, keys)
        lg = model(**{k: v.cuda() for k, v in batch.items()}, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        if lg.shape[0] != len(keys): raise ValueError('每題應恰有一個輸出')
        return lg[:, yes[0]] - lg[:, no[0]]

    def score(model, crops_fn, keys, adapter=True, tag=''):
        model.eval(); zs = []; t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(keys), a.batch_infer):
                sub = keys[s:s + a.batch_infer]; ims = [crops_fn(x) for x in sub]
                if adapter: vals = zscore(model, ims, sub).cpu()
                else:
                    with model.disable_adapter(): vals = zscore(model, ims, sub).cpu()
                if not torch.isfinite(vals).all(): raise ValueError('推論分數不是有限數')
                zs += vals.tolist()
                if tag and (s // a.batch_infer) % 250 == 0: print(f'[score {tag}] {s + len(ims)}/{len(keys)} {time.time() - t0:.0f}s', flush=True)
        return [float(v) for v in zs]

    if a.check_batch:
        tk, ti, ty, tw = train_queries([(pos[0], 1, 1.), (pool[0], 0, 1.)], random.Random(1))
        if ty != [1., 0.] or not np.array_equal(ti[0], item_crop(tk[0])[:, ::-1]) or not np.array_equal(ti[1], item_crop(tk[1])):
            raise ValueError('訓練題目、翻轉或損失目標錯位')
        checks = [('train', tk, ti), ('test', t_crack[:2], [test_crop(k) for k in t_crack[:2]])]
        if held: checks.insert(1, ('held', held[:2], [item_crop(i) for i in held[:2]]))
        if test_all: checks.append(('test_all', test_all[:2], [test_crop(k) for k in test_all[:2]]))
        if synth:
            sk = [next(k for k in sorted(synth) if synth[k]['label'] == 'crack'), next(k for k in sorted(synth) if synth[k]['label'] != 'crack')]
            sims = [synth_crop(k) for k in sk]
            if sims[0].shape != (448, 448, 3) or np.array_equal(sims[0], sims[1]): raise ValueError('合成列裁切不符')
            if surv2 is not None:  # 第二版：每一型各抽一張存活、一張沒存活：存活的貼回結果必須和手繪版不同，沒存活的必須完全相同
                sd = pathlib.Path(a.synth)
                for kind in sorted({r0['kind'] for r0 in synth.values() if r0['label'] == 'crack'}):
                    for want in (True, False):
                        kk = next((k for k in sorted(synth) if synth[k]['label'] == 'crack' and synth[k]['kind'] == kind
                                   and surv2[pathlib.Path(synth[k]['patch']).name]['pass'] == want), None)
                        if kk is None: print('[synth-check-v2]', kind, 'no', 'pass' if want else 'fail', 'example', flush=True); continue
                        r0 = synth[kk]
                        raw = crop(cs.compose_pair(train_frame(r0['source']), [synth[k] for k in sorted(s_pair[r0['pair']])],
                                                   lambda r: cv2.imread(str(sd/r['window_png']), cv2.IMREAD_COLOR), None, np, cv2), np.asarray(r0['quad'], np.float32))
                        if np.array_equal(raw, synth_crop(kk)) == want: raise ValueError(f'第二版逐張存活與貼回不一致：{kind} pass={want}')
                        print('[synth-check-v2]', kind, 'pass -> refined' if want else 'fail -> hand-painted', flush=True)
            elif refined is not None:  # 每一型各抽一對：存活過的型別精修版必須和未精修版不同；退回未精修的型別必須相同
                sd = pathlib.Path(a.synth)
                for kind in sorted({r0['kind'] for r0 in synth.values()}):
                    kk = next(k for k in sorted(synth) if synth[k]['label'] == 'crack' and synth[k]['kind'] == kind); r0 = synth[kk]
                    raw = crop(cs.compose_pair(train_frame(r0['source']), [synth[k] for k in sorted(s_pair[r0['pair']])],
                                               lambda r: cv2.imread(str(sd/r['window_png']), cv2.IMREAD_COLOR), None, np, cv2), np.asarray(r0['quad'], np.float32))
                    same = np.array_equal(raw, synth_crop(kk))
                    if same == (kind in refined_kinds): raise ValueError(f'精修改動量與存活門檻不一致：{kind}')
                    print('[synth-check]', kind, 'refined' if kind in refined_kinds else 'unrefined (survival gate)', flush=True)
            checks.append(('synth', sk, sims)); print('[synth-check]', json.dumps({k: [synth[k]['label'], synth[k]['kind'], synth[k]['flight']] for k in sk}), flush=True)
        for phase, keys, ims in checks:
            together = cpu_inputs(ims, keys); pi = 0
            for row, iid in enumerate(keys):
                one = cpu_inputs([ims[row]], [iid])
                if not torch.equal(together['input_ids'][row][together['attention_mask'][row].bool()], one['input_ids'][0][one['attention_mask'][0].bool()]):
                    raise ValueError('批次與單題文字 token 不同')
                n = len(one['pixel_values'])
                expected = proc.image_processor(images=[Image.fromarray(cv2.cvtColor(ims[row], cv2.COLOR_BGR2RGB))], return_tensors='pt')['pixel_values']
                if not torch.equal(together['pixel_values'][pi:pi + n], one['pixel_values']) or not torch.equal(one['pixel_values'], expected):
                    raise ValueError('批次與逐題的視覺張量不同')
                pi += n
            if pi != len(together['pixel_values']) or torch.cuda.is_initialized(): raise ValueError('未完整消耗批次影像，或非 CPU 檢查')
            print(f'[batch-check] fold={a.fold} phase={phase} rows={len(keys)} singles_match=True cuda=False', flush=True)
        return

    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3VLForConditionalGeneration
    base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=TARGETS, bias='none'))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n for n, _ in trainable): raise SystemExit('unexpected trainable parameters')
    torch.cuda.reset_peak_memory_stats(); step = 0; t0 = time.time(); losses = []; logs = []
    if not a.zero_shot:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
        warm = max(1, int(total * 0.05))
        opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.1, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))))
        model.train()
        for ep, mbs in enumerate(schedules):
            flip = random.Random(a.seed * 7919 + ep)
            for s in range(0, len(mbs), a.accum):
                opt.zero_grad(set_to_none=True); group = mbs[s:s + a.accum]
                for mb in group:
                    keys, ims, labels, weights = train_queries(mb, flip)
                    y = torch.tensor(labels, device='cuda'); wt = torch.tensor(weights, device='cuda')
                    with torch.autocast('cuda', dtype=torch.bfloat16): z = zscore(model, ims, keys)
                    loss = (F.binary_cross_entropy_with_logits(z, y, reduction='none') * wt).mean()
                    if not torch.isfinite(loss): raise SystemExit('nonfinite loss')
                    (loss / len(group)).backward(); losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0); opt.step(); sched.step(); step += 1
                if step == 1 or step % 20 == 0 or step == total:
                    msg = (f'[ep {ep} step {step}/{total}] loss={np.mean(losses[-a.accum * 20:]):.4f} lr={sched.get_last_lr()[0]:.2e} '
                           f'{time.time() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB')
                    print(msg, flush=True); logs.append(msg)
        if step != total: raise RuntimeError(f'更新次數不符：實際 {step}，預定 {total}')
    train_s = time.time() - t0; t1 = time.time(); use_ad = not a.zero_shot
    z_held = score(model, item_crop, held, adapter=use_ad, tag='held') if held else []
    z_tc = score(model, test_crop, t_crack, adapter=use_ad, tag='test_crack'); z_tn = score(model, test_crop, t_norm, adapter=use_ad, tag='test_normal')
    z_all = score(model, test_crop, test_all, adapter=use_ad, tag='test_all') if test_all else []
    out.mkdir(parents=True)
    res = {'args': vars(a), 'setup': setup, 'targets': TARGETS, 'model': MODEL, 'revision': REV, 'prompt': CRACK_PROMPT,
           'train_seconds': round(train_s), 'eval_seconds': round(time.time() - t1), 'steps': step, 'logs': logs,
           'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
           'held': [[i, int(items[i][2]), z] for i, z in zip(held, z_held)],
           'test_control': {'crack': dict(zip(t_crack, z_tc)), 'normal': dict(zip(t_norm, z_tn))},
           'free_gb_after': round(shutil.disk_usage(str(ROOT)).free / 1e9, 3)}
    if test_all: res['test_all'] = dict(zip(test_all, z_all))
    (out/'result.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'[done] steps={step} train={train_s:.0f}s held={len(held)} test_all={len(test_all)}', flush=True)


if __name__ == '__main__':
    main()
