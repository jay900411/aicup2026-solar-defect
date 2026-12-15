"""VLM 第二版（12/03 晚）：全量帶範例配方，訓練時一半的待判圖自動做成段 0 式偽彩色，判測試偽彩色影格時直接給原彩色圖。

- 訓練：每個 epoch、每個待判題以固定種子決定（機率 0.5）是否改用段 0 式渲染：整張訓練灰階圖縮到板子邊長中位 42～52 px（段 0 實測約 47）、
  高斯模糊 σ 0～0.9 px、render_he_pseudocolor（每張等化→Ironbow 色盤→色度 1/4→JPEG q95 4:4:4），保持彩色；
  框往中心內縮 0～4%（段 0 部署框比訓練標註框緊）。示範圖維持官方灰階原圖（訓練與部署一致）。其他（資料、排程、LoRA、步數 585）同 v49b 那版。
- 判圖：同一個程序訓練完、存 adapter 後，直接判全部偽彩色影格的框；偽彩色影格以原彩色裁切，不轉灰階。
- build：只新增「是 > 否」、底版 v49b；成因走 B 成因頭（與 v49b／v50a 同）。不登入、不上傳。
SP_ROOT 指向正式資料根目錄：
  python -I -B -u -X utf8 tools/vlm_aug_fit_score.py run --run aicup_solar_seg0aug_v1 --base <v49b>
  python -I -B -u -X utf8 tools/vlm_aug_fit_score.py build --run aicup_solar_seg0aug_v1 --base <v49b>
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gray_vlm_add_only as add
import gray_vlm_field as field
import gray_vlm_field_color as color
import gray_vlm_fullfit as full
import hot_gan_colour as hgc
import hot_gan_colour_v2 as hgc2
_V2 = {}


def colourgan_frame(g, rows, lut, np, cv):
    """測試 2 合成影格：精修資料夾的上一層有 transforms.json → 第二版（整張套學出的曲線、通過檢查的模組疊局部修改、官方色盤上色）；否則第一版。"""
    par = Path(CFG['refined']).parent
    if (par/'transforms.json').is_file():
        if not _V2: _V2['t'] = json.loads((par/'transforms.json').read_bytes()); _V2['s'] = json.loads((par/'survival_hot.json').read_bytes())
        return hgc2.gan_frame_v2(g, rows, CFG['refined'], _V2['t'], _V2['s'], lut, np, cv)
    return hgc.gan_frame(g, rows, CFG['refined'], lut, np, cv)
sys.path.pop(0)
c = full.c
P_AUG, T_RANGE, SIGMA_MAX, INSET_MAX = .5, (42., 52.), .9, .04
BATCH = 8
POLICY = 'seg0aug-colour-v1:train-query-p0.5-seg0-pseudocolour;colour-frames-raw-colour;raw-yes-strictly-greater-than-no;add-only-on-v49b'
OUTROOT = 'runs/research_20261203/vlm_seg0aug'
SRC = (*color.SRC, 'tools/vlm_aug_fit_score.py', 'tools/hot_gan_colour.py', 'tools/hot_gan_colour_v2.py')
CFG = dict(arm='colour', synth=None)   # 預設＝12/03 晚第一版（偽彩色、無合成）；--arm gray／--synth 另起新版本
SYN_FRAC = .5


def policy():
    if CFG['arm'] == 'colour' and not CFG['synth']: return POLICY
    frames = 'colour-frames-raw-colour' if CFG['arm'] == 'colour' else 'colour-frames-ironbow-to-gray'
    if CFG['arm'] == 'colourgan':   # 測試 2：官方原灰階不動＋GAN 彩色合成對；判圖保持原彩色
        return ('gan-colour-synth2f-v1:train-native-gray-no-render;synthetic-2f-g1-gan-colour-c1-pairs-0.5x;'
                'colour-frames-raw-colour;raw-yes-strictly-greater-than-no;add-only-on-v49b')
    if CFG['arm'] == 'none':   # 測試 1：官方原灰階（同 v49b）＋GAN 合成對（灰階），不做任何程式偽彩色渲染
        return (f"plain-gray{'-synth2f' if CFG['synth'] else ''}-v1:train-native-gray-no-render"
                f"{';synthetic-2f-g1-pairs-0.5x-gray' if CFG['synth'] else ''};{frames};raw-yes-strictly-greater-than-no;add-only-on-v49b")
    return (f"seg0aug-{CFG['arm']}{'-synth2f' if CFG['synth'] else ''}-v1:train-query-p0.5-seg0-{CFG['arm']}"
            f"{';synthetic-2f-g1-pairs-0.5x' if CFG['synth'] else ''};{frames};raw-yes-strictly-greater-than-no;add-only-on-v49b")


def aug_params(seed, phase, obj):
    """固定種子；與答案無關。回傳 None＝這題用原灰階（--arm none 一律 None）。"""
    if CFG['arm'] in ('none', 'colourgan'): return None
    r = random.Random(f'seg0aug|{seed}|{phase}|{obj[0]}|{obj[1]}')
    if r.random() >= P_AUG: return None
    return dict(T=r.uniform(*T_RANGE), sigma=r.uniform(0., SIGMA_MAX), inset=r.uniform(0., INSET_MAX))


def render_seg0(gray, objs, idx, prm, lut, render, crop, cv, np, colour=True):
    """整張灰階訓練圖 → 段 0 尺度的偽彩色（colour＝保持彩色；否則查表轉回灰階）→ 依內縮後的框裁切畫綠框。"""
    sides = [math.sqrt(max(1., abs(cv.contourArea(np.asarray(o['points'], np.float32))))) for o in objs if len(o['points']) >= 3]
    c.need(sides and gray.ndim == 2, 'bad frame for seg0 rendering')
    s = min(1., prm['T'] / float(np.median(sides)))
    g1 = cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA) if s < 1. else gray
    if prm['sigma'] > .05: g1 = cv.GaussianBlur(g1, (0, 0), prm['sigma'])
    col = render(g1, lut.palette, 95, 4)
    if not colour: col = cv.cvtColor(lut.to_gray(col), cv.COLOR_GRAY2BGR)
    q = np.asarray(objs[idx]['points'], np.float32) * s; m = q.mean(0); q = m + (q - m) * (1. - prm['inset'])
    return crop(col, q, ctx=2., size=448)


class AugInputs(full.Inputs):
    def __init__(self, corpus, lut, render, synth=None, **kw):
        super().__init__(corpus, **kw)
        self.lut, self.render, self.p_on, self._phase, self.used = lut, render, True, None, Counter()
        self.synth = synth or {}   # 鍵＝來源訓練圖｜100000＋列號 → 合成清單列
        self.frame_rows = {}
        for r0 in self.synth.values(): self.frame_rows.setdefault(r0['frame'], []).append(r0)

    @lru_cache(maxsize=16)
    def synth_frame(self, rel):
        g = self.cv.imread(str(Path(CFG['synth'])/rel), self.cv.IMREAD_GRAYSCALE); c.need(g is not None, 'missing synthetic frame '+rel)
        if CFG['arm'] == 'colourgan': return colourgan_frame(g, self.frame_rows[rel], self.lut, self.np, self.cv)
        return self.lut.colorize(g, jpeg_quality=95, sampling='444', chroma_down=4) if CFG['arm'] == 'colour' else self.cv.cvtColor(g, self.cv.COLOR_GRAY2BGR)

    def synth_image(self, iid, phase):
        r0 = self.synth[iid]; ins = random.Random(f'synthinset|{c.SEED}|{phase}|{iid}').uniform(0., INSET_MAX)
        q = self.np.asarray(r0['quad'], self.np.float32); m = q.mean(0); q = m + (q - m) * (1. - ins)
        return self.tr.crop(self.synth_frame(r0['frame']), q, ctx=2., size=448)

    def encode(self, requests, phase, audit=False):
        self._phase = phase
        try:
            if not any(iid in self.synth for iid, _ in requests): return super().encode(requests, phase, audit=audit)
            c.need(not audit, 'mixed synthetic batches are checked by audit_synth, not the base audit')
            keys, images = [], []
            for iid, flip in requests:
                if iid in self.synth:
                    im = self.synth_image(iid, phase); im = im[:, ::-1].copy() if flip else im; self.used['synth'] += 1
                else:
                    key, i = iid.rsplit('|', 1); im = self.query_image((key, int(i)), flip)
                keys.append(iid); images.append(im)
            msgs, flat, orders = self.mixed_packets(keys, images, phase)
            texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            batch = self.proc(text=texts, images=[self.pil(x) for x in flat], return_tensors='pt', padding=True)
            c.need(batch['input_ids'].shape[0] == len(keys) and len(batch['image_grid_thw']) == 3*len(keys)
                   and batch['attention_mask'][:, -1].all().item(), 'mixed batch shape mismatch')
            return batch, orders
        finally: self._phase = None

    def mixed_packets(self, keys, images, phase):
        """真實題走原本的 make_packet；合成題用同一套抽範例（避開來源航次）與同一題面。"""
        msgs, flat, orders = [], [], []
        for iid, im in zip(keys, images, strict=True):
            order = c.draw_order(iid, phase, self.data.bank)
            msg, order = (c.render_examples(order[-1], order[:-1], self.data.bank.labels, self.packet) if iid in self.synth
                          else c.make_packet(order[-1], order[:-1], self.data.bank, self.data.items, self.packet))
            c.need(self.data.bank.groups[Path(order[0][0]).stem] != self.data.bank.groups[Path(order[-1][0]).stem], 'reference from the query flight')
            msgs.append(msg); orders.append(order); flat.extend(self.reference_image(r) for r in order[:-1]); flat.append(im)
        return msgs, flat, orders

    def audit_synth(self, iids, phase):
        """合成題：組批結果和逐題獨立組題（重讀 PNG、重算上色與裁切）逐像素、逐 token 相同。"""
        batch, orders = self.encode([(k, False) for k in iids], phase); pi = 0
        for row, (iid, order) in enumerate(zip(iids, orders, strict=True)):
            r0 = self.synth[iid]; g = self.cv.imread(str(Path(CFG['synth'])/r0['frame']), self.cv.IMREAD_GRAYSCALE)
            img = (colourgan_frame(g, [x for x in self.synth.values() if x['frame'] == r0['frame']], self.lut, self.np, self.cv)
                   if CFG['arm'] == 'colourgan' else
                   self.lut.colorize(g, jpeg_quality=95, sampling='444', chroma_down=4) if CFG['arm'] == 'colour' else self.cv.cvtColor(g, self.cv.COLOR_GRAY2BGR))
            ins = random.Random(f'synthinset|{c.SEED}|{phase}|{iid}').uniform(0., INSET_MAX)
            q = self.np.asarray(r0['quad'], self.np.float32); m = q.mean(0); q = m + (q - m) * (1. - ins)
            msg, _, _ = self.mixed_packets([iid], [self.tr.crop(img, q, ctx=2., size=448)], phase)
            single = self.proc(text=[self.proc.apply_chat_template(msg[0], tokenize=False, add_generation_prompt=True)],
                               images=[*(self.pil(self.crop(r)) for r in order[:-1]), self.pil(self.tr.crop(img, q, ctx=2., size=448))], return_tensors='pt', padding=True)
            n = len(single['pixel_values'])
            c.need(self.t.equal(batch['input_ids'][row][batch['attention_mask'][row].bool()], single['input_ids'][0][single['attention_mask'][0].bool()])
                   and self.t.equal(batch['pixel_values'][pi:pi+n], single['pixel_values']), 'synthetic batch differs from the independent single query')
            pi += n
        c.need(pi == len(batch['pixel_values']), 'unconsumed synthetic pixels')
        return len(iids)

    def params(self, obj):
        phase = self._phase or ''
        return aug_params(c.SEED, phase, obj) if (self.p_on and phase.startswith('train:')) else None

    def query_image(self, obj, flip):
        prm = self.params(obj)
        if prm is None: im = self.crop(obj)
        else:
            self.used[self._phase] += 1
            gray = self.np.ascontiguousarray(self.frame(obj[0])[:, :, 0])
            im = render_seg0(gray, self.data.gt[obj[0]], obj[1], prm, self.lut, self.render, self.tr.crop, self.cv, self.np, CFG['arm'] == 'colour')
        return im[:, ::-1].copy() if flip else im

    def audit_aug(self, requests, phase):
        """擴增題：獨立重讀原圖、重算渲染，逐題比對模型邊界的像素（基礎稽核只認原灰階裁切）。"""
        batch, orders = self.encode(requests, phase)
        pi = 0; checked = 0
        for row, ((iid, flip), order) in enumerate(zip(requests, orders, strict=True)):
            key, i = iid.rsplit('|', 1); obj = (key, int(i)); c.need(tuple(order[-1]) == obj, 'query is not the last image')
            for j, ref in enumerate(order):
                grid = batch['image_grid_thw'][3*row + j]; n = int(grid.prod())
                if j == 2:
                    prm = aug_params(c.SEED, phase, obj)
                    gray = self.cv.imread(str(c.local(self.data.root, f'{c.TRAIN}/IR/image/{Path(key).name}')), self.cv.IMREAD_GRAYSCALE)
                    im = (render_seg0(gray, self.data.gt[key], obj[1], prm, self.lut, self.render, self.tr.crop, self.cv, self.np, CFG['arm'] == 'colour')
                          if prm is not None else self.tr.crop(self.cv.cvtColor(gray, self.cv.COLOR_GRAY2BGR), self.data.gt[key][obj[1]]['points']))
                    if prm is not None:
                        checked += 1
                        frac = float((im[..., 0] != im[..., 1]).mean())   # 綠框只占細線
                        c.need((frac > .2) == (CFG['arm'] == 'colour'), 'seg0 rendering colour mode differs from the arm')
                    im = im[:, ::-1].copy() if flip else im
                    single = self.proc.image_processor(images=[self.pil(im)], return_tensors='pt')
                    c.need(self.t.equal(single['image_grid_thw'][0], grid) and self.t.equal(single['pixel_values'], batch['pixel_values'][pi:pi+n]),
                           'augmented query pixels differ from the independent rendering')
                pi += n
        c.need(pi == len(batch['pixel_values']), 'unconsumed model pixels')
        return checked


def load_synth(root, rel, groups):
    """合成清單 → {鍵＝來源訓練圖｜100000＋列號: 列}；只收兩列成對的。"""
    man = json.loads((c.local(root, rel)/'manifest.json').read_bytes())['rows']; out = {}; pairs = {}
    for r0 in man:
        c.need(r0['source'].startswith('train/IR/image/') and Path(r0['source']).stem in groups, 'synthetic source is not an official training frame')
        k = f'{r0["source"]}|{100000 + int(r0["row"])}'; out[k] = r0; pairs.setdefault(r0['pair'], []).append(k)
    c.need(all(len(v) == 2 and {out[x]['label'] for x in v} == {c.HOT, c.NORMAL} for v in pairs.values()), 'synthetic rows are not hot/normal pairs')
    return out, {p: sorted(v) for p, v in pairs.items()}


def mixed_schedule(epochs, synth, pairs, n_pairs):
    """每輪：原本的真實排程不動，另以固定種子抽 n_pairs 對合成（同影格一正一負），整對插在隨機位置，再切成 4 題一批。"""
    out = []
    for ep, mbs in enumerate(epochs):
        seq = [row for mb in mbs for row in mb]; rng = random.Random(f'synthsched|{c.SEED}|{ep}')
        for p in rng.sample(sorted(pairs), n_pairs):
            at = rng.randrange(len(seq) + 1)
            seq[at:at] = [(k, int(synth[k]['label'] == c.HOT), 1., rng.random() < .5) for k in pairs[p]]
        out.append([seq[i:i+c.MICRO] for i in range(0, len(seq), c.MICRO)])
    return out


def train_mixed(rt, model, params, schedule):
    """同 gray_vlm_fullfit.train 的優化設定；差別只在排程含合成題，所以每輪題數與更新數另記，不套全真實排程的固定收據。"""
    import hashlib
    torch = rt.t; total = sum(math.ceil(len(mbs)/c.ACCUM) for mbs in schedule); warm = max(1, int(total*.05))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
    weights = list(params.values()); opt = torch.optim.AdamW(weights, lr=full.LR, weight_decay=full.DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warm if s < warm else max(.1, .5*(1+math.cos(math.pi*(s-warm)/max(total-warm, 1)))))
    model.train(); actual = []; step = 0
    for ep, mbs in enumerate(schedule):
        updates = 0; digest = hashlib.sha256(); counts = Counter()
        for s in range(0, len(mbs), c.ACCUM):
            group = mbs[s:s+c.ACCUM]; opt.zero_grad(set_to_none=True)
            for mb in group:
                requests = [(k, flip) for k, _, _, flip in mb]; labels = [y for _, y, _, _ in mb]; wts = [w for _, _, w, _ in mb]
                batch, orders = rt.encode(requests, f'train:{ep}'); c.observed_rows(requests, orders, labels, wts)
                y = torch.tensor(labels, dtype=torch.float32, device='cuda'); wt = torch.tensor(wts, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pair = rt.logits(model, batch); z = pair[:, 0] - pair[:, 1]
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none') * wt).mean()
                c.need(torch.isfinite(loss).item(), 'nonfinite training loss'); (loss/len(group)).backward()
                digest.update(c.canonical([ep, mb]) + b'\n')
                for k, yy, _, _ in mb: counts[('synth' if k in rt.synth else 'real', yy)] += 1
            if step == 0: c.need(all(p.grad is not None for p in weights), 'first update missing a target LoRA gradient')
            torch.nn.utils.clip_grad_norm_(weights, full.CLIP, error_if_nonfinite=True); opt.step(); sched.step(); step += 1; updates += 1
            if step == 1 or step % 20 == 0 or step == total: print(f'[fit] step={step}/{total}', flush=True)
        actual.append(dict(epoch=ep, microbatches=len(mbs), updates=updates, rows={f'{a}_{b}': n for (a, b), n in sorted(counts.items())},
                           target_sha256=digest.hexdigest()))
    counters = {int(opt.state[p]['step'].item()) for p in weights}
    c.need(step == total and counters == {step}, 'AdamW step counters differ'); opt.zero_grad(set_to_none=True)
    return actual, step


def fit_in_process(out, rt):
    """同 gray_vlm_fullfit.fit，但回傳訓練好的模型供同一程序判圖；先以原灰階跑正式稽核，再稽核擴增題（與合成題）。"""
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors import safe_open
    d = rt.data; first = [(k, flip) for k, _, _, flip in d.epochs[0][0]]
    rt.p_on = False; rt.encode(first, 'train:0', audit=True); rt.p_on = True
    aug_rows = [(k, flip) for mb in d.epochs[0][:40] for k, _, _, flip in mb if aug_params(c.SEED, 'train:0', tuple([k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1])])) is not None][:8]
    if CFG['arm'] in ('none', 'colourgan'): c.need(not aug_rows, 'this arm must not render any official query')
    else: c.need(len(aug_rows) == 8 and rt.audit_aug(aug_rows, 'train:0') == 8, 'augmented input audit did not cover eight rendered queries')
    schedule = None
    if rt.synth:
        _, pairs = load_synth(d.root, CFG['synth_rel'], d.bank.groups)
        n_pos = sum(1 for y in d.items.values() if y)
        schedule = mixed_schedule(d.epochs, rt.synth, pairs, int(round(SYN_FRAC*n_pos)))
        probe_syn = sorted(rt.synth)[:2] + sorted(rt.synth)[-2:]
        c.need(rt.audit_synth(probe_syn, 'train:0') == 4, 'synthetic input audit failed')
    rt.used.clear()
    probe_batch, probe = rt.probe_inputs()
    base, targets = rt.base(); base_config = c.sha(base.config.to_json_string(use_diff=False).encode())
    model = get_peft_model(base, LoraConfig(r=full.RANK, lora_alpha=full.ALPHA, lora_dropout=full.DROPOUT, target_modules=rt.tr.TARGETS, bias='none'), revision=rt.tr.REV)
    params = full.adapter_params(model, targets, train=True); before = full.weight_record(rt.t, params)
    if schedule is None:
        actual, steps = full.train(rt, model, params); after = full.weight_record(rt.t, params)
        full.check_updates(before, after, [ep['updates'] for ep in actual])
    else:
        actual, steps = train_mixed(rt, model, params, schedule); after = full.weight_record(rt.t, params)
        c.need(set(before) == set(after) and all(before[p]['sha256'] != after[p]['sha256'] for p in before if p.endswith('_B')), 'LoRA did not learn')
    adapter = c.local(out, 'adapter'); adapter.mkdir()
    model.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
    files = c.adapter_files(adapter)
    expected = set(get_peft_model_state_dict(model, save_embedding_layers=False))
    with safe_open(str(adapter/'adapter_model.safetensors'), framework='pt', device='cpu') as f:
        c.need(set(f.keys()) == expected, 'serialized tensors differ from the complete LoRA-only weight set')
    probe['active'] = rt.probe_logits(model, probe_batch)
    with model.disable_adapter(): probe['bare'] = rt.probe_logits(model, probe_batch)
    c.check_replay(probe, probe)
    used = dict(rt.used); total = sum(len(mb) for ep in (schedule or d.epochs) for mb in ep)
    doc = dict(d.record, runtime=rt.runtime, actual_epochs=actual, optimizer_steps=steps, base_config_sha256=base_config,
               initial_weights=before, fitted_weights=after, adapter_files=files, training_probe=probe,
               augmentation=dict(policy=policy(), arm=CFG['arm'], synth=CFG.get('synth_rel'), p=P_AUG, T=T_RANGE, sigma_max=SIGMA_MAX,
                                 inset_max=INSET_MAX, rendered_by_phase=used, rendered=sum(used.values()), training_queries=total))
    full.write_new(out/'fit.json', doc)
    print(f'[fit saved] steps={steps} rendered={sum(used.values())}/{total} fit_sha256=' + c.file_sha(out/'fit.json'), flush=True)
    return model, c.file_sha(out/'fit.json')


def score(root, train_out, out, name, base_path, lut, render):
    base = color.baseline(root, base_path); data = full.prepare(root)
    synth = load_synth(root, CFG['synth_rel'], data.bank.groups)[0] if CFG['synth'] else None
    rt = AugInputs(data, lut, render, synth=synth)
    train_out.mkdir(parents=True, exist_ok=False)
    model, fit_sha = fit_in_process(train_out, rt); model.eval()
    geo = field.geometry(base); inv = color.inventory(root, geo); del base
    hdr = dict(policy=policy(), run=name, base_sha256=color.BASE, list_sha256=field.LIST, lut_sha256=color.LUT[1], fit_sha256=fit_sha,
               replay_sha256='in-process-after-fit', sources={s: c.file_sha(c.local(field.REPO, s)) for s in SRC}, inventory=inv)
    scores = {k: [] for k in sorted(geo) if inv[k]['colored']}
    queries = [(k, i) for k in scores for i in range(len(geo[k]))]; c.need(queries, 'no colour query boxes')
    out.mkdir(parents=True, exist_ok=False); full.write_new(out/'scope.json', hdr)
    @lru_cache(maxsize=2)
    def frame(k):
        raw = c.pinned(root, f'{field.TEST}/{k}', inv[k]['image_sha256']); im = rt.cv.imdecode(rt.np.frombuffer(raw, rt.np.uint8), rt.cv.IMREAD_COLOR)
        c.need(im is not None and not (im[..., 0] == im[..., 1]).all(), 'not a colour frame')
        return im if CFG['arm'] in ('colour', 'colourgan') else rt.cv.cvtColor(lut.to_gray(im), rt.cv.COLOR_GRAY2BGR)   # 灰階臂：同 v50a 用查表轉灰階
    with rt.t.inference_mode():
        for start in range(0, len(queries), BATCH):
            keys = queries[start:start+BATCH]; images = []; texts = []; orders = []
            for k, i in keys:
                msg, order = field.question(k, i, rt.data.bank, rt.packet); orders.append(order)
                texts.append(rt.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                images.extend(rt.pil(rt.reference_image(r)) for r in order[:-1]); images.append(rt.pil(rt.tr.crop(frame(k), geo[k][i])))
            b = rt.proc(text=texts, images=images, return_tensors='pt', padding=True)
            c.need(b['input_ids'].shape[0] == len(keys) and b['attention_mask'][:, -1].all().item() and len(b['image_grid_thw']) == 3*len(keys), 'batch shape mismatch')
            if start == 0:
                offset = 0
                for j, (k, i) in enumerate(keys):  # 首批：獨立重讀原彩色圖重裁，逐題比對最終張量
                    im0 = rt.cv.imread(str(c.local(root, f'{field.TEST}/{k}')), rt.cv.IMREAD_COLOR)
                    im0 = im0 if CFG['arm'] in ('colour', 'colourgan') else rt.cv.cvtColor(lut.to_gray(im0), rt.cv.COLOR_GRAY2BGR)
                    q = rt.tr.crop(im0, geo[k][i])
                    single = rt.proc(text=[texts[j]], images=[*(rt.pil(rt.crop(r)) for r in orders[j][:-1]), rt.pil(q)], return_tensors='pt', padding=True)
                    pixels = single['pixel_values']; n = len(pixels)
                    c.need(rt.t.equal(b['input_ids'][j][b['attention_mask'][j].bool()], single['input_ids'][0][single['attention_mask'][0].bool()]) and
                           rt.t.equal(b['pixel_values'][offset:offset+n], pixels), 'model-boundary audit failed')
                    offset += n
                c.need(offset == len(b['pixel_values']), 'unaccounted pixels')
            values = rt.logits(model, b).cpu().tolist()
            for (k, i), (y, n), order in zip(keys, values, orders, strict=True):
                c.need(math.isfinite(y) and math.isfinite(n), 'nonfinite score')
                scores[k].append(dict(obj=i, points_sha256=c.sha(c.canonical(geo[k][i])), yes=y, no=n, refs=order[:-1]))
            if start % 2000 == 0: print(f'[score] {start+len(keys)}/{len(queries)}', flush=True)
    picked = color.decisions(geo, inv, scores); c.need(len(picked) == len(queries), 'incomplete predictions')
    scope_sha = c.file_sha(out/'scope.json'); full.write_new(out/'scores.json', dict(scope_sha256=scope_sha, scores=scores))
    full.write_new(out/'score-receipt.json', dict(scope_sha256=scope_sha, scores_sha256=c.file_sha(out/'scores.json'), rows=len(picked)))
    print('[score done] colour boxes', len(picked), 'yes', sum(picked.values()), flush=True)


def build(root, out, name, base_path):
    base = color.baseline(root, base_path); sign, scope, scores = add.signed_scores(out)
    c.need(scope['policy'] == policy() and scope['run'] == name and scope['base_sha256'] == color.BASE and scope['lut_sha256'] == color.LUT[1]
           and scope['list_sha256'] == field.LIST, 'scope does not match')
    geo = field.geometry(base); inv = scope['inventory']; chosen = color.decisions(geo, inv, scores); c.need(len(chosen) == sign['rows'], 'row count differs')
    forced, added, extra = add.add_only(base, chosen)
    if not added: raise SystemExit('NO_ADDITIONS')
    checker = c.local(root, field.KIT+'/make_submission.py'); c.need(c.file_sha(checker) == field.CHECKER, 'wrong official checker')
    dest = c.local(out, 'delivery_add_only'); dest.mkdir(exist_ok=False)
    reasons = color.new_reasons(root, base, geo, inv, added, dest)
    candidate, stats = field.compose(base, forced, reasons); add.strict_audit(base, candidate, added, reasons)
    pending = dest/'candidate.pending.json'
    with pending.open('xb') as f:
        f.write(json.dumps(candidate, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    add.strict_audit(base, json.loads(pending.read_bytes()), added, reasons)
    run = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', str(checker), '--check', str(pending), '--test-images',
                          str(c.local(root, field.KIT+'/test_images.csv'))], capture_output=True, text=True, encoding='utf-8')
    c.need(run.returncode == 0, 'official check failed: '+run.stdout+run.stderr)
    receipt = dict(stats, **extra, rule=policy(), colour_boxes=len(chosen), base_sha256=color.BASE, submission_sha256=c.file_sha(pending),
                   scores_sha256=sign['scores_sha256'], scope_sha256=sign['scope_sha256'], checker_sha256=field.CHECKER, official_stdout=run.stdout)
    full.write_new(dest/'delivery.json', receipt); pending.rename(dest/'submission.json')
    print('[candidate verified]', json.dumps({k: receipt[k] for k in ('added', 'colour_boxes', 'model_yes_on_v39a_hot', 'model_no_on_v39a_hot', 'submission_sha256')}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False); ap.add_argument('action', choices=('run', 'build', 'check'))
    ap.add_argument('--run', required=True); ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--arm', choices=('colour', 'gray', 'none', 'colourgan'), default='colour'); ap.add_argument('--synth', default='', help='合成清單資料夾（相對 SP_ROOT）')
    ap.add_argument('--refined', default='', help='colourgan：熱點彩色 GAN 的 refined/ 資料夾（相對 SP_ROOT；上一層 metrics.json 須 gate=pass）')
    a = ap.parse_args()
    c.need(os.environ.get('SP_ROOT'), 'set SP_ROOT'); root = Path(os.environ['SP_ROOT']).resolve()
    CFG.update(arm=a.arm, synth=str(c.local(root, a.synth)) if a.synth else None, synth_rel=a.synth or None, refined=str(c.local(root, a.refined)) if a.refined else None)
    if a.arm == 'colourgan':
        c.need(a.synth and a.refined, 'colourgan needs --synth and --refined')
        gate = json.loads((c.local(root, a.refined).parent/'metrics.json').read_bytes())
        c.need(gate.get('gate') == 'pass', f"colour GAN gate is {gate.get('gate')} (hot contrast ratio {gate.get('hot_contrast_ratio_median')}); not training test 2")
    os.environ.update(HF_HOME=str(root/'cache/hf'), TORCH_HOME=str(root/'cache/torch'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    sys.path.insert(0, str(field.REPO/'src')); sys.path.insert(0, str(root/'envs/vlm_adapter_libs_0171'))
    from spkit.data.ironbow import render_he_pseudocolor
    train_out = c.run_path(root, a.run); out = c.local(root, OUTROOT+'/'+a.run)
    if a.action == 'check':  # CPU：真實資料上的擴增渲染與組批稽核，不載模型、不建目錄
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        color.baseline(root, a.base); data = full.prepare(root)
        synth, pairs = load_synth(root, CFG['synth_rel'], data.bank.groups) if CFG['synth'] else (None, None)
        rt = AugInputs(data, color.load_lut(root), render_he_pseudocolor, synth=synth, inputs_only=True)
        first = [(k, flip) for k, _, _, flip in data.epochs[0][0]]
        rt.p_on = False; rt.encode(first, 'train:0', audit=True); rt.p_on = True
        rows = [(k, flip) for mb in data.epochs[0][:40] for k, _, _, flip in mb if aug_params(c.SEED, 'train:0', (k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))) is not None][:8]
        if CFG['arm'] in ('none', 'colourgan'): c.need(not rows, 'this arm must not render any official query'); n = 0
        else: n = rt.audit_aug(rows, 'train:0')
        info = {}
        if synth:
            sched = mixed_schedule(data.epochs, synth, pairs, int(round(SYN_FRAC*sum(1 for y in data.items.values() if y))))
            ns = rt.audit_synth(sorted(synth)[:2] + sorted(synth)[-2:], 'train:0')
            mixed = next(mb for mb in sched[0] if any(k in synth for k, _, _, _ in mb) and any(k not in synth for k, _, _, _ in mb))
            rt.encode([(k, f) for k, _, _, f in mixed], 'train:0')   # 真實與合成同批也能組
            info = dict(audited_synth=ns, synth_rows=len(synth), updates=[math.ceil(len(m)/c.ACCUM) for m in sched], rows_per_epoch=[sum(map(len, m)) for m in sched])
        planned = sum(aug_params(c.SEED, f'train:{ep}', (k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))) is not None for ep, mbs in enumerate(data.epochs) for mb in mbs for k, _, _, _ in mb)
        print('[CPU check ok; NOT trained]', json.dumps(dict(arm=CFG['arm'], policy=policy(), audited_rendered=n, planned_rendered=planned,
              queries=sum(len(mb) for e in data.epochs for mb in e), **info)), flush=True)
        return
    if a.action == 'run':
        c.need(not train_out.exists() and not out.exists(), 'run already exists; never overwrite')
        score(root, train_out, out, a.run, a.base, color.load_lut(root), render_he_pseudocolor)
    else:
        build(root, out, a.run, a.base)


if __name__ == '__main__': main()
