"""段 0 熱點的 VLM 自我訓練：Qwen3-VL-8B 加 LoRA（只訓練語言層 q_proj／v_proj，視覺凍結），4 折交叉訓練。

在 5090 上以檔案執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/vlm_selftrain_seg0_r1 [--max-steps 2 --held-limit 32] [--dry-run]
- 輸入與提示詞沿用零樣本打分（原色偽彩色、模組畫綠框、周圍兩倍範圍、448×448、色盤提示，回答「是／否」）。零樣本在偽彩色上 AUC 0.907。
- 偽標籤同小模型第二版：
    正樣本＝CNN≥0.05，或 CNN∈[0.001,0.05) 且 VLM≥0.562；
    困難負樣本＝VLM 不同意的 CNN 低分帶（公開量到 0.19）、VLM 第 401–800 名（0.09）；
    簡單負樣本＝CNN<0.001 且 VLM<0.3 且 relhot<0.5，每折隨機抽，數量是正樣本的 --easy-per-pos 倍。
- 分折：沿用 runs/selftrain_seg0_r2/summary.json 的 fold_of_frame（依構圖分的 4 折）。每折只用其他 3 折訓練，再對本折全部段 0 模組打分。
- 輸出（不覆寫）：<out>/oof_scores.json、fold{k}/（LoRA 權重）、summary.json。
只用測試影像與我們自己的預測，不讀任何標註。
"""
import argparse
import collections
import functools
import gc
import json
import math
import os
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
PC_PROMPT = ('這是一張無人機拍攝的太陽能板陣列偽彩色熱影像的局部：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。'
             '綠框框住的是一片太陽能模組。請判斷綠框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。')
VLM_ANCHOR = 0.562176525592804


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def crop(img, quad, color=(0, 255, 0), ctx=2.0, size=448):
    q = np.asarray(quad, np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = max(x1 - x0, y1 - y0, 8.0) * ctx
    X0, Y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); S = int(round(side))
    H, W = img.shape[:2]; pad = np.zeros((S, S, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, W), min(Y0 + S, H)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    out = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA if S > size else cv2.INTER_CUBIC)
    qq = ((q - [X0, Y0]) * (size / S)).round().astype(np.int32)
    cv2.polylines(out, [qq], True, color, 2)
    return out


def build_labels():
    from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band
    det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
    colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
    cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
    vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
    cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
    rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
    chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
    t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
    if abs(t - VLM_ANCHOR) > 1e-9:
        raise SystemExit(f'VLM anchor changed: {t}')
    low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
        chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
    dis = {(k, i) for k, i in low if vlm[k][i] < t}
    top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
           for cap in (400, 800)}
    hard = dis | (top[800] - top[400])
    summ = load(ROOT/'runs/selftrain_seg0_r2/summary.json'); fold_of = summ['fold_of_frame']
    labels = {}
    for k in fold_of:
        for i, o in enumerate(det[k]):
            c, v, r = cnn[k][i], vlm[k][i], rel[k][i]
            if c >= 0.05 or (0.001 <= c < 0.05 and v >= t):
                labels[(k, i)] = 'pos'
            elif (k, i) in hard:
                labels[(k, i)] = 'hard'
            elif c < 0.001 and v < 0.3 and r < 0.5:
                labels[(k, i)] = 'easy'
            else:
                labels[(k, i)] = None
    return det, fold_of, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/vlm_selftrain_seg0_r1')
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--easy-per-pos', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch-infer', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=0, help='煙霧測試：每折只訓練這麼多步')
    ap.add_argument('--held-limit', type=int, default=0, help='煙霧測試：每折只對這麼多片模組打分')
    ap.add_argument('--folds', default='0,1,2,3'); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out = ROOT/a.out
    det, fold_of, labels = build_labels()
    folds = [int(f) for f in a.folds.split(',')]
    plan = {}
    for f in folds:
        rng = random.Random(a.seed * 100 + f)
        tr = [ki for ki, lab in labels.items() if lab in ('pos', 'hard') and fold_of[ki[0]] != f]
        easy = sorted(ki for ki, lab in labels.items() if lab == 'easy' and fold_of[ki[0]] != f)
        n_pos = sum(labels[ki] == 'pos' for ki in tr)
        tr += rng.sample(easy, min(len(easy), int(round(a.easy_per_pos * n_pos))))
        rng.shuffle(tr)
        held = sorted(ki for ki in labels if fold_of[ki[0]] == f)
        plan[f] = (tr, held[:a.held_limit] if a.held_limit else held)
    print('[setup]', json.dumps({f: {'train': len(tr), 'pos': sum(labels[k] == 'pos' for k in tr), 'hard': sum(labels[k] == 'hard' for k in tr),
                                     'easy': sum(labels[k] == 'easy' for k in tr), 'held': len(h)} for f, (tr, h) in plan.items()}), flush=True)
    if a.dry_run:
        return
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.mkdir(parents=True)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit('yes/no must each be a single token')
    test_root = ROOT/'data/test/9_30_test_set'

    @functools.lru_cache(maxsize=64)
    def image(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        return im

    def encode(batch):
        ims = [Image.fromarray(cv2.cvtColor(crop(image(k), det[k][i]['points']), cv2.COLOR_BGR2RGB)) for k, i in batch]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PC_PROMPT}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return {k: v.cuda() for k, v in proc(text=texts, images=ims, return_tensors='pt', padding=True).items()}

    oof, logs = {}, []
    t_all = time.time()
    for f, (tr, held) in plan.items():
        base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16,
                                                               attn_implementation='sdpa').cuda()
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'], bias='none',
                                                task_type=TaskType.CAUSAL_LM))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any('lora_' not in n or '.language_model.' not in n for n, _ in trainable):
            raise SystemExit('unexpected trainable parameters; refuse to train base or vision weights')
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
        opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, weight_decay=0.01)
        total = a.epochs * math.ceil(len(tr) / a.accum)
        if a.max_steps:
            total = min(total, a.max_steps)
        warm = max(1, int(total * 0.05))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.1, (total - s) / max(total - warm, 1)))
        torch.cuda.reset_peak_memory_stats(); model.train(); step = 0; t0 = time.time(); run_loss = []
        for ep in range(a.epochs):
            for s in range(0, len(tr), a.accum):
                opt.zero_grad(set_to_none=True)
                for ki in tr[s:s + a.accum]:
                    target = torch.tensor([yes[0] if labels[ki] == 'pos' else no[0]], device='cuda')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(**encode([ki]), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                    loss = F.cross_entropy(logits, target)
                    if not torch.isfinite(loss):
                        raise SystemExit('nonfinite loss')
                    (loss / a.accum).backward(); run_loss.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0); opt.step(); sched.step(); step += 1
                if step == 1 or step % 20 == 0 or step == total:
                    msg = (f'[fold {f} step {step}/{total}] loss={np.mean(run_loss[-a.accum * 20:]):.4f} {time.time() - t0:.0f}s '
                           f'peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
                    print(msg, flush=True); logs.append(msg)
                if step >= total:
                    break
            if step >= total:
                break
        model.eval(); t1 = time.time()
        with torch.inference_mode():
            for s in range(0, len(held), a.batch_infer):
                b = held[s:s + a.batch_infer]
                logits = model(**encode(b), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                p = logits[:, [yes[0], no[0]]].softmax(-1)[:, 0].cpu().tolist()
                for (k, i), v in zip(b, p):
                    oof.setdefault(k, {})[i] = round(float(v), 5)
        msg = f'[fold {f} done] train={len(tr)} held={len(held)} train_s={t1 - t0:.0f} infer_s={time.time() - t1:.0f}'
        print(msg, flush=True); logs.append(msg)
        model.save_pretrained(out/f'fold{f}', save_embedding_layers=False)
        del model, base, opt, sched, trainable; gc.collect(); torch.cuda.empty_cache()
    (out/'oof_scores.json').write_text(json.dumps(oof, ensure_ascii=False), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'logs': logs, 'seconds': time.time() - t_all,
                                                'prompt': PC_PROMPT, 'model': MODEL, 'revision': REV}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('[done] scored', sum(len(v) for v in oof.values()), flush=True)


if __name__ == '__main__':
    main()
