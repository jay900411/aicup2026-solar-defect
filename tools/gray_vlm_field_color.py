"""全量灰階帶範例 VLM 判偽彩色 IR 影格（段 0 等）：先用既有 Ironbow 查表反查成灰階，再用同一題面、同一官方示範盲判全部框。

底版是 v49b（最終檔）；只新增「是 > 否」的熱點，既有預測逐位元不動。score 用 GPU，build 只跑小成因分類器。不登入、不上傳。
SP_ROOT 指向正式資料根目錄：
  python -I -B -u -X utf8 tools/gray_vlm_field_color.py score --run aicup_solar_gray_examples_v1 --base <v49b>
  python -I -B -u -X utf8 tools/gray_vlm_field_color.py build --run aicup_solar_gray_examples_v1 --base <v49b>
"""
import argparse
import csv
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gray_vlm_add_only as add
import gray_vlm_field as field
sys.path.pop(0)
c = field.c; full = field.full
BASE = '2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e'  # v49b
LUT = ('data/derived/ironbow_lut.json', 'b79119c258cd07478c7a76df2bd3c63ae7f70141b7e0e8b93b0e96ed96ebc765')
LUT_TABLE = ('data/derived/ironbow_lut_rgb2idx_v2.npy', '5e5b9f1059b402a17db56e260ad136aa4cc3e97f28b4d31805cf4f6e1c4f37d0')
POLICY = 'examples-field-color-v1:ironbow-to-gray;raw-yes-strictly-greater-than-no;add-only-on-v49b'
OUTROOT = 'runs/research_20261203/gray_vlm_color'
SRC = (*field.SRC, 'tools/gray_vlm_field_color.py', 'tools/gray_vlm_add_only.py')


def baseline(root, path):
    raw = path.read_bytes(); c.need(c.sha(raw) == BASE, 'not v49b'); base = json.loads(raw)
    raw_list = c.pinned(root, field.KIT+'/test_images.csv', field.LIST)
    keys = [r['filename'] for r in csv.DictReader(io.StringIO(raw_list.decode('utf-8-sig')))]
    c.need(len(keys) == len(set(keys)) == len(base) == 1392 and set(keys) == set(base), 'wrong official member set')
    return base


def load_lut(root):
    from spkit.data.ironbow import IronbowLUT
    c.pinned(root, *LUT); c.pinned(root, *LUT_TABLE)  # 已存在的快取表：載入不會重建或寫檔
    return IronbowLUT.load(str(c.local(root, LUT[0])), fast=True)


def to_gray_bgr(cv, np, lut, raw):
    from spkit.data.ironbow import is_colored
    img = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    c.need(img is not None and is_colored(img), 'not a pseudo-colour IR frame')
    return cv.cvtColor(lut.to_gray(img), cv.COLOR_GRAY2BGR)


def inventory(root, geo):
    import cv2
    import numpy as np
    from spkit.data.ironbow import is_colored
    inv = {}
    for k, qs in sorted(geo.items()):
        raw = c.local(root, f'{field.TEST}/{k}').read_bytes(); img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        c.need(img is not None, 'unreadable field image: ' + k)
        inv[k] = dict(colored=bool(is_colored(img)), count=len(qs), image_sha256=c.sha(raw), geometry_sha256=c.sha(c.canonical(qs)))
    return inv


def decisions(geo, inv, scores):
    """與灰階版同一套檢查，但對象是偽彩色影格。"""
    flipped = {k: dict(v, gray=v['colored']) for k, v in inv.items()}
    return field.decisions(geo, flipped, scores)


def header(root, run, base, fit_sha, replay_sha):
    geo = field.geometry(base)
    return geo, dict(policy=POLICY, run=run, base_sha256=BASE, list_sha256=field.LIST, lut_sha256=LUT[1], fit_sha256=fit_sha,
                     replay_sha256=replay_sha, sources={s: c.file_sha(c.local(field.REPO, s)) for s in SRC}, inventory=inventory(root, geo))


def score(root, train_run, out, name, base_path):
    fit, fit_sha, rep_sha = field.checkpoint(train_run)
    base = baseline(root, base_path); rt = full.Inputs(full.prepare(root)); lut = load_lut(root)
    model = full.replay(train_run, rt, fit, fit_sha); model.eval()
    geo, hdr = header(root, name, base, fit_sha, rep_sha); del base
    inv = hdr['inventory']; scores = {k: [] for k in sorted(geo) if inv[k]['colored']}
    queries = [(k, i) for k in scores for i in range(len(geo[k]))]; c.need(queries, 'no colour query boxes')
    out.mkdir(parents=True, exist_ok=False); full.write_new(out/'scope.json', hdr)
    @lru_cache(maxsize=2)
    def frame(k):
        return to_gray_bgr(rt.cv, rt.np, lut, c.pinned(root, f'{field.TEST}/{k}', inv[k]['image_sha256']))
    with rt.t.inference_mode():
        for start in range(0, len(queries), 4):
            keys = queries[start:start+4]; images = []; texts = []; orders = []
            for k, i in keys:
                msg, order = field.question(k, i, rt.data.bank, rt.packet); orders.append(order)
                texts.append(rt.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                images.extend(rt.pil(rt.reference_image(r)) for r in order[:-1]); images.append(rt.pil(rt.tr.crop(frame(k), geo[k][i])))
            b = rt.proc(text=texts, images=images, return_tensors='pt', padding=True)
            c.need(b['input_ids'].shape[0] == len(keys) and b['attention_mask'][:, -1].all().item() and len(b['image_grid_thw']) == 3*len(keys), 'field batch shape mismatch')
            if start == 0:
                offset = 0
                for j, (k, i) in enumerate(keys):  # 首批：獨立重讀原圖、重新反查與裁切，逐題比對最終張量
                    q = rt.tr.crop(to_gray_bgr(rt.cv, rt.np, lut, c.local(root, f'{field.TEST}/{k}').read_bytes()), geo[k][i])
                    single = rt.proc(text=[texts[j]], images=[*(rt.pil(rt.crop(r)) for r in orders[j][:-1]), rt.pil(q)], return_tensors='pt', padding=True)
                    pixels = single['pixel_values']; n = len(pixels)
                    c.need(orders[j][-1] == (k, i) and rt.t.equal(b['input_ids'][j][b['attention_mask'][j].bool()], single['input_ids'][0][single['attention_mask'][0].bool()]) and
                           rt.t.equal(b['image_grid_thw'][3*j:3*j+3], single['image_grid_thw']) and rt.t.equal(b['pixel_values'][offset:offset+n], pixels), 'field model-boundary audit failed')
                    offset += n
                c.need(offset == len(b['pixel_values']), 'unaccounted field pixels')
            values = rt.logits(model, b).cpu().tolist()
            for (k, i), (y, n), order in zip(keys, values, orders, strict=True):
                c.need(math.isfinite(y) and math.isfinite(n), 'nonfinite field score')
                scores[k].append(dict(obj=i, points_sha256=c.sha(c.canonical(geo[k][i])), yes=y, no=n, refs=order[:-1]))
            if start % 1000 == 0: print(f'[field-color] {start+len(keys)}/{len(queries)}', flush=True)
    picked = decisions(geo, inv, scores); c.need(len(picked) == len(queries), 'incomplete predictions')
    scope_sha = c.file_sha(out/'scope.json'); full.write_new(out/'scores.json', dict(scope_sha256=scope_sha, scores=scores))
    full.write_new(out/'score-receipt.json', dict(scope_sha256=scope_sha, scores_sha256=c.file_sha(out/'scores.json'), rows=len(picked)))
    print('[field-color done] colour boxes', len(picked), 'yes', sum(picked.values()), flush=True)


def new_reasons(root, base, geo, inv, added, dest):
    """與灰階版相同的 B 成因頭；偽彩色切片照 v5c 做法用同一查表反查。"""
    import numpy as np
    import torch
    from spkit.assemble import HOT_NO_CRACK, HOT_WITH_CRACK
    from spkit.data.crops import build_crops, ordered_quad
    from spkit.text.reason_rules import ALL_CATS
    from spkit.train_cls import CropDS, Net, load_manifest
    sentences = json.loads(c.pinned(root, *field.SENT))
    ck = torch.load(io.BytesIO(c.pinned(root, *field.CNN)), map_location='cpu', weights_only=True)
    c.need(ck['epoch'] == 12 and ck['no_context'] and ck['in_chans'] == 1 and ck.get('norm', 'none') == 'none'
           and not ck.get('color', False) and tuple(ck.get('crop_hw', (128, 80))) == (128, 80), 'mismatched IR reason classifier')
    d = dest/'reason-crops'; d.mkdir(); by_frame = {}
    for k, i in sorted(added): by_frame.setdefault(k, []).append(i)
    items = []; expected = []
    for k, ids in by_frame.items():
        path = c.local(root, f'{field.TEST}/{k}'); c.need(inv[k]['colored'] and c.file_sha(path) == inv[k]['image_sha256'], 'wrong colour reason image')
        count = sum(o['label'] == 'crack' for o in base[k.replace('/IR/', '/EO/')]); qs = [geo[k][i] for i in ids]
        items.append(dict(key=k, image_path=str(path), quads=qs, frame=Path(k).stem, eo_crack_count=count))
        expected.extend((k, i, j, count) for j, i in enumerate(ids))
    rows = load_manifest(build_crops(items, str(d), 'IR', load_lut(root), crop_w=80, crop_h=128)); arr = np.load(d/'crops_IR.npy', mmap_mode='r')
    c.need(arr.shape == (len(expected), 2, 128, 80) and len(rows) == len(expected), 'reason crop row count/shape mismatch')
    for idx, (row, (k, i, j, count)) in enumerate(zip(rows, expected, strict=True)):
        quad = ';'.join(f'{x:.1f},{y:.1f}' for x, y in ordered_quad(geo[k][i]))
        c.need((row['key'], int(row['obj']), int(row['idx']), int(row['eo_crack_count']), row['quad']) == (k, j, idx, count, quad), 'reason crop ID/geometry mismatch')
    model = Net(ck['arch'], 1, pretrained=False); model.load_state_dict(ck['model'], strict=True); model.cuda().eval()
    data = CropDS(arr, rows, 'IR', False, no_context=True, norm='none', no_feat=ck.get('no_feat', False)); p_rows = []
    with torch.inference_mode():
        for x, features, _, _ in torch.utils.data.DataLoader(data, batch_size=4, shuffle=False, num_workers=0):
            with torch.autocast('cuda', dtype=torch.bfloat16): _, logits = model(x.cuda(), features.cuda())
            p_rows.extend(torch.softmax(logits.float(), dim=1).cpu().tolist())
    reasons = {}; cats = []
    for (k, i, _, count), p in zip(expected, p_rows, strict=True):
        c.need(len(p) == len(ALL_CATS) and all(math.isfinite(v) for v in p), 'invalid reason head')
        cat = max(HOT_WITH_CRACK if count else HOT_NO_CRACK, key=lambda name: round(p[ALL_CATS.index(name)], 5))
        reasons[k, i] = sentences[cat]; cats.append(dict(key=k, obj=i, points_sha256=c.sha(c.canonical(geo[k][i])), category=cat))
    full.write_new(dest/'reason-receipt.json', dict(weights_sha256=field.CNN[1], sentences_sha256=field.SENT[1], lut_sha256=LUT[1], rows=cats))
    return reasons


def build(root, train_run, out, name, base_path):
    _, fit_sha, rep_sha = field.checkpoint(train_run)
    base = baseline(root, base_path); sign, scope, scores = add.signed_scores(out)
    c.need(scope['policy'] == POLICY and scope['run'] == name and scope['base_sha256'] == BASE and scope['lut_sha256'] == LUT[1] and
           scope['list_sha256'] == field.LIST and scope['fit_sha256'] == fit_sha and scope['replay_sha256'] == rep_sha, 'scope does not match')
    geo = field.geometry(base); inv = scope['inventory']; chosen = decisions(geo, inv, scores); c.need(len(chosen) == sign['rows'], 'row count differs')
    forced, added, extra = add.add_only(base, chosen)
    if not added: raise SystemExit('NO_ADDITIONS: no colour v49b-normal module got yes; no new submission')
    checker = c.local(root, field.KIT+'/make_submission.py'); c.need(c.file_sha(checker) == field.CHECKER, 'wrong official checker')
    dest = c.local(out, 'delivery_add_only'); dest.mkdir(exist_ok=False)
    reasons = new_reasons(root, base, geo, inv, added, dest)
    candidate, stats = field.compose(base, forced, reasons); add.strict_audit(base, candidate, added, reasons)
    pending = dest/'candidate.pending.json'
    with pending.open('xb') as f:
        f.write(json.dumps(candidate, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    add.strict_audit(base, json.loads(pending.read_bytes()), added, reasons)
    run = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', str(checker), '--check', str(pending), '--test-images',
                          str(c.local(root, field.KIT+'/test_images.csv'))], capture_output=True, text=True, encoding='utf-8')
    c.need(run.returncode == 0, 'official check failed: '+run.stdout+run.stderr)
    receipt = dict(stats, **extra, rule=POLICY, colour_frames=sum(v['colored'] for v in inv.values()), colour_boxes=len(chosen),
                   added_by_frame={k: sorted(i for kk, i in added if kk == k) for k in sorted({k for k, _ in added})},
                   base_sha256=BASE, submission_sha256=c.file_sha(pending), scores_sha256=sign['scores_sha256'], scope_sha256=sign['scope_sha256'],
                   checker_sha256=field.CHECKER, image_list_sha256=field.LIST, official_stdout=run.stdout, official_stderr=run.stderr)
    full.write_new(dest/'delivery.json', receipt); pending.rename(dest/'submission.json')
    print('[colour add-only candidate verified]', json.dumps({k: receipt[k] for k in ('added', 'colour_boxes', 'model_yes_on_v39a_hot',
          'model_no_on_v39a_hot', 'submission_sha256')}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False); ap.add_argument('action', choices=('score', 'build'))
    ap.add_argument('--run', required=True); ap.add_argument('--base', type=Path, required=True); a = ap.parse_args()
    c.need(os.environ.get('SP_ROOT'), 'set SP_ROOT to the approved project data root'); root = Path(os.environ['SP_ROOT']).resolve()
    os.environ.update(HF_HOME=str(root/'cache/hf'), TORCH_HOME=str(root/'cache/torch'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    sys.path.insert(0, str(field.REPO/'src')); sys.path.insert(0, str(root/'envs/vlm_adapter_libs_0171'))
    train_run = c.run_path(root, a.run); out = c.local(root, OUTROOT+'/'+a.run)
    if a.action == 'score': c.need(not out.exists(), 'colour run already exists; never overwrite')
    (score if a.action == 'score' else build)(root, train_run, out, a.run, a.base)


if __name__ == '__main__': main()
