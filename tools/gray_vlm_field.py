"""帶官方範例 VLM 的獨立場測。score 與 build 分程序執行；不登入、不上傳。

需要原配方的離線環境、已通過 replay 的全資料 LoRA 及完整專案原始碼（tools/、src/）。
--base 只能是鎖定的 v39a；--run 同時指定訓練收據及獨立場測輸出名稱。沒有改門檻、
改影格、匯入分數或手填成因的參數。私有結果留在 SP_ROOT 下，不寫入 repo。
"""
import argparse
import copy
import csv
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gray_vlm_fullfit as full
sys.path.pop(0)
c = full.c
REPO = HERE.parent
BASE = 'd7a8432c31f1443514da6c185ab651d0349f236560790a3e116b02c914fad4d7'
KIT = 'data/evaluation_kit/author-kit_1012'
CHECKER = 'bc0aac69d017b2deedfd139257f63cef78c76336150b7b87c22063f4e5ea39ea'
LIST = 'c8d0e64818e8afdc36b2f19c485c76b6d99bc262720a351790690d0dffb07001'
TEST = 'data/test/9_30_test_set'
CNN = ('runs/cls/ir_rect_noctx_all/ep12.pt', '6cb842063b09fca67f0ef7cdfca195d782a3d643d3c0e6b513924f17ba003bb9')
SENT = ('data/derived/canonical_sentences.json', '6723667f8f022d3b20bb44d9749c09e0046ceab3b07776455067d1a470de27ad')
POLICY = 'examples-field-v1:raw-yes-strictly-greater-than-no'
IR = re.compile(r'test/IR/image/test_[0-9]+\.jpg')
FRAME = re.compile(r'test/(IR|EO)/image/(test_[0-9]+\.jpg)')
SRC = ('tools/gray_vlm_field.py', 'tools/gray_vlm_fullfit.py', 'tools/gray_vlm_fullfit_core.py',
       'src/spkit/data/ironbow.py', 'src/spkit/data/crops.py', 'src/spkit/train_cls.py',
       'src/spkit/assemble.py', 'src/spkit/text/reason_rules.py')


def geometry(base):
    """只交座標給熱點判斷。影格配對靠完整名稱，不依影像／物件碰巧同序。"""
    c.need(all(FRAME.fullmatch(k) for k in base), 'unexpected image key in base')
    result = {k: [o['points'] for o in objs] for k, objs in base.items() if IR.fullmatch(k)}
    c.need(result and set(base) == set(result) | {k.replace('/IR/', '/EO/') for k in result}, 'unpaired modalities')
    for qs in result.values():
        for q in qs:
            c.need(len(q) >= 3 and all(len(p) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in p) for p in q), 'invalid IR polygon')
    return result


def question(key, idx, bank, packet):
    """未知題沒有訓練航次；不把它註冊成假訓練題。只抽真正訓練示範。"""
    c.need(IR.fullmatch(key) and type(idx) is int and idx >= 0, 'not an IR test object')
    rng = random.Random(f'gray-label-v1|{c.SEED}|full|field|{key}|{idx}')
    group = rng.choice(sorted(bank.pools)); entities = bank.pools[group]
    hot, normals = rng.choice(entities[rng.choice(sorted(entities))]); pair = [hot, rng.choice(normals)]
    c.need(pair[0][0] == pair[1][0] and re.fullmatch(r'train/IR/image/train_[0-9]+\.jpg', hot[0]) and
           bank.groups.get(Path(hot[0]).stem) == group and [bank.labels[r] for r in pair] == [c.HOT, c.NORMAL], 'invalid official field references')
    if rng.randrange(2): pair.reverse()
    return c.render_examples((key, idx), pair, bank.labels, packet)


def decisions(geo, inventory, scores):
    c.need(set(geo) == set(inventory), 'incomplete frame inventory')
    for k, q in geo.items():
        f = inventory[k]
        c.need(type(f['gray']) is bool and f['count'] == len(q) and f['geometry_sha256'] == c.sha(c.canonical(q))
               and re.fullmatch('[a-f0-9]{64}', f['image_sha256']), 'wrong frame identity or geometry')
    gray = {k for k in geo if inventory[k]['gray']}; c.need(set(scores) == gray, 'wrong scored frame set')
    result = {}
    for k in sorted(gray):
        seen = set()
        for row in scores[k]:
            i = row['obj']; y, n = row['yes'], row['no']
            c.need(type(i) is int and 0 <= i < len(geo[k]) and i not in seen and
                   row['points_sha256'] == c.sha(c.canonical(geo[k][i])), 'duplicate or wrong scored box')
            c.need(all(type(v) in (int, float) and math.isfinite(v) for v in (y,n)), 'nonfinite or missing logit')
            seen.add(i); result[k,i] = y > n
        c.need(seen == set(range(len(geo[k]))), 'missing scored box')
    c.need(result, 'no gray boxes scored'); return result


def change_sets(base, chosen):
    added, removed, kept = set(), set(), set()
    for (k, i), yes in chosen.items():
        c.need(IR.fullmatch(k) and k in base and type(i) is int and 0 <= i < len(base[k]) and type(yes) is bool, 'invalid model decision')
        old = base[k][i]['label']; c.need(old in (c.NORMAL, c.HOT), 'unexpected prior IR class')
        if yes and old == c.NORMAL: added.add((k, i))
        if not yes and old == c.HOT: removed.add((k, i))
        if yes and old == c.HOT: kept.add((k, i))
    return added, removed, kept


def audit(base, candidate, chosen, reasons):
    added, removed, kept = change_sets(base, chosen)
    c.need(set(reasons) == added and all(isinstance(s, str) and s.strip() and len(s) <= 500 for s in reasons.values()), 'wrong new reason set')
    c.need(set(base) == set(candidate), 'changed image membership'); changed = set()
    for k, rows in base.items():
        c.need(len(candidate[k]) == len(rows), 'changed box count')
        for i, (old, new) in enumerate(zip(rows, candidate[k], strict=True)):
            pos = (k, i)
            if new != old: changed.add(pos)
            if pos in added:
                c.need(new == {'label': c.HOT, 'points': old['points'], 'reason': reasons[pos]}, 'wrong addition')
            elif pos in removed:
                c.need(new == {'label': c.NORMAL, 'points': old['points']}, 'wrong removal')
            else: c.need(new == old, 'changed unaffected geometry, class or reason')
    c.need(changed == added | removed, 'wrong difference set')
    return dict(scored=len(chosen), added=len(added), removed=len(removed), retained_hot=len(kept))


def compose(base, chosen, reasons):
    added, removed, _ = change_sets(base, chosen)
    c.need(set(reasons) == added, 'missing or extra new reason'); out = copy.deepcopy(base)
    for k, i in added: out[k][i].update(label=c.HOT, reason=reasons[k,i])
    for k, i in removed: out[k][i] = {'label': c.NORMAL, 'points': base[k][i]['points']}
    return out, audit(base, out, chosen, reasons)


def checkpoint(run):
    p = c.local(run, 'replay.json'); c.need(p.is_file(), 'independent replay receipt required before field scoring')
    fit, h = full.read_fit(run); raw = p.read_bytes(); r = json.loads(raw)
    c.need(r['format'] == full.FORMAT and r['fit_sha256'] == h and r['adapter_files'] == fit['adapter_files']
           and r['reloaded_weights'] == fit['fitted_weights'], 'wrong replay/fit pairing')
    c.check_replay(fit['training_probe'], r['training_probe'])
    return fit, h, c.sha(raw)


def baseline(root, path):
    raw = path.read_bytes(); c.need(c.sha(raw) == BASE, 'not v39a'); base = json.loads(raw)
    raw_list = c.pinned(root, KIT+'/test_images.csv', LIST)
    keys = [r['filename'] for r in csv.DictReader(io.StringIO(raw_list.decode('utf-8-sig')))]
    c.need(len(keys) == len(set(keys)) == len(base) == 1392 and set(keys) == set(base), 'wrong official member set')
    return base


def inventory(root, geo):
    import cv2
    import numpy as np
    from spkit.data.ironbow import is_colored
    d = c.local(root, TEST+'/test/IR/image')
    c.need({p.name for p in d.iterdir() if p.suffix.lower() == '.jpg'} == {Path(k).name for k in geo}, 'IR files differ from official member set')
    inv = {}
    for k, qs in sorted(geo.items()):
        raw = c.local(root, f'{TEST}/{k}').read_bytes(); color = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        c.need(color is not None, 'unreadable field image: ' + k)
        inv[k] = dict(gray=not is_colored(color), count=len(qs), image_sha256=c.sha(raw), geometry_sha256=c.sha(c.canonical(qs)))
    return inv


def header(root, run, base, fit_sha, replay_sha):
    geo = geometry(base); sources = {s: c.file_sha(c.local(REPO, s)) for s in SRC}
    return geo, dict(policy=POLICY, run=run, base_sha256=BASE, list_sha256=LIST, fit_sha256=fit_sha,
                     replay_sha256=replay_sha, sources=sources, inventory=inventory(root, geo))


def score(root, train_run, out, name, base_path):
    fit, fit_sha, rep_sha = checkpoint(train_run)
    base = baseline(root, base_path); rt = full.Inputs(full.prepare(root))
    model = full.replay(train_run, rt, fit, fit_sha); model.eval()
    geo, hdr = header(root, name, base, fit_sha, rep_sha); del base
    inv = hdr['inventory']; scores = {k: [] for k in sorted(geo) if inv[k]['gray']}
    queries = [(k, i) for k in scores for i in range(len(geo[k]))]; c.need(queries, 'no gray query boxes')
    out.mkdir(parents=True, exist_ok=False); full.write_new(out/'scope.json', hdr)
    @lru_cache(maxsize=2)
    def frame(k):
        raw = c.pinned(root, f'{TEST}/{k}', inv[k]['image_sha256']); g = rt.cv.imdecode(rt.np.frombuffer(raw, rt.np.uint8), rt.cv.IMREAD_GRAYSCALE)
        c.need(g is not None, 'unreadable gray target'); return rt.cv.cvtColor(g, rt.cv.COLOR_GRAY2BGR)
    with rt.t.inference_mode():
        for start in range(0, len(queries), 4):
            keys = queries[start:start+4]; images = []; texts = []; orders = []
            for k, i in keys:
                msg, order = question(k, i, rt.data.bank, rt.packet); orders.append(order)
                texts.append(rt.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                images.extend(rt.pil(rt.reference_image(r)) for r in order[:-1]); images.append(rt.pil(rt.tr.crop(frame(k), geo[k][i])))
            b = rt.proc(text=texts, images=images, return_tensors='pt', padding=True)
            c.need(b['input_ids'].shape[0] == len(keys) and b['attention_mask'][:, -1].all().item() and len(b['image_grid_thw']) == 3*len(keys), 'field batch shape mismatch')
            if start == 0:
                # 真正的首批：獨立從原圖重裁每格，以逐題處理器比對最終詞元、圖網格及像素。
                offset = 0
                for j, (k, i) in enumerate(keys):
                    target = rt.cv.imread(str(c.local(root, f'{TEST}/{k}')), rt.cv.IMREAD_GRAYSCALE)
                    q = rt.tr.crop(rt.cv.cvtColor(target, rt.cv.COLOR_GRAY2BGR), geo[k][i])
                    single = rt.proc(text=[texts[j]], images=[*(rt.pil(rt.crop(r)) for r in orders[j][:-1]), rt.pil(q)], return_tensors='pt', padding=True)
                    pixels = single['pixel_values']; n = len(pixels)
                    c.need(orders[j][-1] == (k,i) and rt.t.equal(b['input_ids'][j][b['attention_mask'][j].bool()], single['input_ids'][0][single['attention_mask'][0].bool()]) and
                           rt.t.equal(b['image_grid_thw'][3*j:3*j+3], single['image_grid_thw']) and rt.t.equal(b['pixel_values'][offset:offset+n], pixels), 'field model-boundary audit failed')
                    offset += n
                c.need(offset == len(b['pixel_values']), 'unaccounted field pixels')
            values = rt.logits(model,b).cpu().tolist()
            for (k,i), (y,n), order in zip(keys, values, orders, strict=True):
                c.need(math.isfinite(y) and math.isfinite(n), 'nonfinite field score')
                scores[k].append(dict(obj=i, points_sha256=c.sha(c.canonical(geo[k][i])), yes=y, no=n, refs=order[:-1]))
            if start % 1000 == 0: print(f'[field] {start+len(keys)}/{len(queries)}', flush=True)
    picked = decisions(geo, inv, scores); c.need(len(picked) == len(queries), 'incomplete predictions')
    scope_sha = c.file_sha(out/'scope.json'); full.write_new(out/'scores.json', dict(scope_sha256=scope_sha, scores=scores))
    full.write_new(out/'score-receipt.json', dict(scope_sha256=scope_sha, scores_sha256=c.file_sha(out/'scores.json'), rows=len(picked)))


def new_reasons(root, base, geo, inv, added, dest):
    if not added: return {}
    import numpy as np
    import torch
    from spkit.assemble import HOT_NO_CRACK, HOT_WITH_CRACK
    from spkit.data.crops import build_crops, ordered_quad
    from spkit.text.reason_rules import ALL_CATS
    from spkit.train_cls import CropDS, Net, load_manifest
    sentences = json.loads(c.pinned(root, *SENT))
    ck = torch.load(io.BytesIO(c.pinned(root, *CNN)), map_location='cpu', weights_only=True)
    c.need(ck['epoch'] == 12 and ck['no_context'] and ck['in_chans'] == 1 and ck.get('norm', 'none') == 'none'
           and not ck.get('color',False) and tuple(ck.get('crop_hw',(128,80))) == (128,80), 'mismatched IR reason classifier')
    # 只有這個已核對無影格正規化的單模組分類器，可以只對新增框建切片。其特徵仍取原完整影格。
    d = dest/'reason-crops'; d.mkdir(); by_frame = {}
    for k,i in sorted(added): by_frame.setdefault(k,[]).append(i)
    items = []; expected = []
    for k, ids in by_frame.items():
        path = c.local(root, f'{TEST}/{k}'); c.need(inv[k]['gray'] and c.file_sha(path) == inv[k]['image_sha256'], 'wrong gray reason image')
        count = sum(o['label']=='crack' for o in base[k.replace('/IR/','/EO/')]); qs = [geo[k][i] for i in ids]
        items.append(dict(key=k, image_path=str(path), quads=qs, frame=Path(k).stem, eo_crack_count=count))
        expected.extend((k, i, j, count) for j, i in enumerate(ids))
    rows = load_manifest(build_crops(items, str(d), 'IR', crop_w=80, crop_h=128)); arr = np.load(d/'crops_IR.npy', mmap_mode='r')
    c.need(arr.shape == (len(expected),2,128,80) and len(rows) == len(expected), 'reason crop row count/shape mismatch')
    for idx, (row, (k,i,j,count)) in enumerate(zip(rows, expected, strict=True)):
        quad = ';'.join(f'{x:.1f},{y:.1f}' for x,y in ordered_quad(geo[k][i]))
        c.need((row['key'],int(row['obj']),int(row['idx']),int(row['eo_crack_count']),row['quad']) == (k,j,idx,count,quad), 'reason crop ID/geometry mismatch')
    model = Net(ck['arch'], 1, pretrained=False); model.load_state_dict(ck['model'], strict=True); model.cuda().eval()
    data = CropDS(arr, rows, 'IR', False, no_context=True, norm='none', no_feat=ck.get('no_feat', False))
    cats = []; p_rows = []
    with torch.inference_mode():
        for x, features, _, _ in torch.utils.data.DataLoader(data, batch_size=4, shuffle=False, num_workers=0):
            with torch.autocast('cuda', dtype=torch.bfloat16): _, logits = model(x.cuda(), features.cuda())
            p_rows.extend(torch.softmax(logits.float(), dim=1).cpu().tolist())
    reasons = {}
    for (k,i,_,count), p in zip(expected,p_rows,strict=True):
        c.need(len(p) == len(ALL_CATS) and all(math.isfinite(v) for v in p), 'invalid reason head')
        # 與 classify_crops 輸出及 assemble 的成因選取順序一致；不使用此 CNN 的瑕疵判斷。
        cat = max(HOT_WITH_CRACK if count else HOT_NO_CRACK, key=lambda name: round(p[ALL_CATS.index(name)],5))
        reasons[k,i] = sentences[cat]; cats.append(dict(key=k,obj=i,points_sha256=c.sha(c.canonical(geo[k][i])),category=cat))
    full.write_new(dest/'reason-receipt.json', dict(weights_sha256=CNN[1], sentences_sha256=SENT[1], rows=cats))
    return reasons


def build(root, train_run, out, name, base_path):
    _, fit_sha, rep_sha = checkpoint(train_run)
    base = baseline(root, base_path); geo, hdr = header(root, name, base, fit_sha, rep_sha)
    scope = c.local(out,'scope.json'); sign = json.loads(c.local(out,'score-receipt.json').read_bytes()); h = c.file_sha(scope)
    c.need(h == sign['scope_sha256'] and hdr == json.loads(scope.read_bytes()), 'scoring input/route/source changed')
    payload = json.loads(c.pinned(out,'scores.json',sign['scores_sha256'])); c.need(payload['scope_sha256'] == h, 'unrelated scores')
    chosen = decisions(geo, hdr['inventory'], payload['scores']); c.need(len(chosen) == sign['rows'], 'score receipt mismatch')
    added, removed, _ = change_sets(base,chosen); c.need(added or removed, 'no different predictions; no new submission')
    checker = c.local(root,KIT+'/make_submission.py'); c.need(c.file_sha(checker) == CHECKER, 'wrong official checker')
    dest = c.local(out,'delivery'); dest.mkdir(exist_ok=False)
    reasons = new_reasons(root,base,geo,hdr['inventory'],added,dest); candidate, stats = compose(base,chosen,reasons)
    pending = dest/'candidate.pending.json'
    with pending.open('xb') as f:
        f.write(json.dumps(candidate, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    audit(base,json.loads(pending.read_bytes()),chosen,reasons)
    run = subprocess.run([sys.executable,'-I','-B','-X','utf8',str(checker),'--check',str(pending),'--test-images',str(c.local(root,KIT+'/test_images.csv'))],capture_output=True,text=True,encoding='utf-8')
    c.need(run.returncode == 0, 'official check failed: '+run.stdout+run.stderr)
    receipt = dict(stats, base_sha256=BASE, submission_sha256=c.file_sha(pending), scores_sha256=sign['scores_sha256'],
                   checker_sha256=CHECKER, image_list_sha256=LIST, official_stdout=run.stdout, official_stderr=run.stderr)
    full.write_new(dest/'delivery.json',receipt); pending.rename(dest/'submission.json')
    print('[candidate verified]',json.dumps(stats,ensure_ascii=False),receipt['submission_sha256'], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False); ap.add_argument('action',choices=('score','build'))
    ap.add_argument('--run',required=True); ap.add_argument('--base',type=Path,required=True); a = ap.parse_args()
    c.need(os.environ.get('SP_ROOT'), 'set SP_ROOT to the approved project data root'); root = Path(os.environ['SP_ROOT']).resolve()
    os.environ.update(HF_HOME=str(root/'cache/hf'), TORCH_HOME=str(root/'cache/torch'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    sys.path.insert(0,str(REPO/'src')); sys.path.insert(0,str(root/'envs/vlm_adapter_libs_0171'))
    train_run = c.run_path(root, a.run); out = c.local(root,'runs/research_20261203/gray_vlm_field/'+a.run)
    if a.action == 'score': c.need(not out.exists(), 'field run already exists; never overwrite')
    (score if a.action == 'score' else build)(root, train_run, out, a.run, a.base)


if __name__ == '__main__': main()
