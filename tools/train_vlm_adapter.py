#!/usr/bin/env python3
"""Qwen3-VL-8B 正式模型的 EO/IR 聯合 LoRA：整群保留、下一 token 監督。

固定基底及提示；只訓練語言 q_proj/v_proj 的 adapter，不使用測試資料。
先用 --max-steps 2 做同一模型的梯度／存取檢查，該輸出標為 smoke_only。
"""
import argparse
import collections
import datetime
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'src'))
from spkit.data.splits import FOLDS
from spkit.vlm_adapter_data import select_training_rows

MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fold', choices=('A','B','C','ALL'), required=True)
    ap.add_argument('--normal-per-group', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1701)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=0)
    a = ap.parse_args()
    if a.epochs < 1 or a.accum < 1 or a.max_steps < 0 or not 0 < a.lr < .01:
        raise ValueError('invalid training settings')
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HOME=str(a.root/'cache/hf'), TORCH_HOME=str(a.root/'cache/torch'), HF_HUB_OFFLINE='1',
                      TEMP=str(a.root/'cache/tmp'), TMP=str(a.root/'cache/tmp'))
    libs = a.root/'envs/vlm_adapter_libs_0171'
    if not (libs/'peft').is_dir(): raise RuntimeError('missing isolated PEFT installation')
    sys.path.insert(0, str(libs))
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import peft
    import accelerate
    import transformers
    from peft import LoraConfig, get_peft_model, PeftModel, TaskType
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import vlm_probe as vp

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(8)
    all_rows = []
    mining = {}
    for mod in ('EO','IR'):
        all_rows.extend(dict(r, mod=mod) for r in vp.load_rows(str(a.root), mod))
        d = a.root/'runs/vlm_probe'/('EO_full' if mod=='EO' else 'IR')
        rr = json.loads((d/'rows_zeroshot.json').read_text(encoding='utf-8'))
        pp = np.load(d/'zs.npy', allow_pickle=False)
        if pp.shape != (len(rr),) or not np.isfinite(pp).all(): raise ValueError('invalid mining score cache')
        for r,p in zip(rr,pp): mining[(r['key'], int(r['obj']))] = float(p)
    held = set() if a.fold=='ALL' else set(FOLDS[a.fold])
    rows = select_training_rows(all_rows, held, a.normal_per_group, a.seed, mining)
    if not rows or not any(r['label']!='solar_panel' for r in rows): raise ValueError('no training anomalies')
    if {r['group'] for r in rows} & held: raise RuntimeError('holdout leakage')
    row_bytes = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode('utf-8')
    (a.out/'training_rows.json').write_bytes(row_bytes)
    manifest = {
        'model':MODEL, 'revision':REVISION, 'fold':a.fold, 'held_out_groups':sorted(held),
        'training_groups':sorted({r['group'] for r in rows}), 'rows':len(rows),
        'counts':dict(collections.Counter(r['mod']+':'+r['label'] for r in rows)),
        'training_rows_sha256':hashlib.sha256(row_bytes).hexdigest(),
        'normal_per_group':a.normal_per_group, 'seed':a.seed, 'lr':a.lr, 'epochs':a.epochs, 'accum':a.accum,
        'smoke_only':bool(a.max_steps), 'versions':{'torch':torch.__version__,'transformers':transformers.__version__,
                                                'peft':peft.__version__,'accelerate':accelerate.__version__},
        'prompts':vp.PROMPT, 'ctx':2.0, 'size':448,
        'loss':'full-vocabulary cross entropy on next-token yes/no target',
        'lora':{'r':8,'alpha':16,'dropout':0.0,'target_modules':['q_proj','v_proj'],'vision_frozen':True},
    }
    def status(phase, **values):
        body = {'phase':phase,'time':datetime.datetime.now().isoformat(),**values}
        temporary=a.out/'status.pending.json'
        temporary.write_text(json.dumps(body,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        temporary.replace(a.out/'status.json')
    (a.out/'training_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    status('loading', rows=len(rows))
    print('[adapter-data]', json.dumps(manifest,ensure_ascii=False), flush=True)
    proc=AutoProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    proc.tokenizer.padding_side='left'
    yes=proc.tokenizer.encode('是',add_special_tokens=False); no=proc.tokenizer.encode('否',add_special_tokens=False)
    if len(yes)!=1 or len(no)!=1: raise ValueError('yes/no must each be a single token')
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                                       dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    base.config.use_cache=False
    lora=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,target_modules=['q_proj','v_proj'],bias='none',task_type=TaskType.CAUSAL_LM)
    model=get_peft_model(base,lora)
    model.peft_config['default'].revision=REVISION
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n or '.language_model.' not in n for n,p in trainable):
        raise RuntimeError('unexpected trainable parameters; refuse to train base/vision weights')
    frozen_probe=base.get_input_embeddings().weight[:2,:16].detach().clone()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    print('[adapter-parameters]',sum(p.numel() for _,p in trainable),'tensors',len(trainable),flush=True)
    optimizer=torch.optim.AdamW([p for _,p in trainable],lr=a.lr,weight_decay=.01)
    steps_per_epoch=math.ceil(len(rows)/a.accum)
    total_steps=a.epochs*steps_per_epoch
    if a.max_steps: total_steps=min(total_steps,a.max_steps)
    warmup=max(1,int(total_steps*.05))
    def schedule(step):
        if step < warmup: return (step+1)/warmup
        return max(.1,(total_steps-step)/max(total_steps-warmup,1))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)

    @functools.lru_cache(maxsize=32)
    def image(key):
        path=a.root/'data/train/9_16_train_set'/Path(key)
        im=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if im is None: raise FileNotFoundError(path)
        return im
    def encode(row):
        crop=vp.crop(image(row['key']),row['quad'],2.0,448)
        im=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':vp.PROMPT[row['mod']]}]}]
        text=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        enc=proc(text=[text],images=[im],return_tensors='pt')
        return {k:v.cuda() for k,v in enc.items()}
    step=0; elapsed=time.time(); max_grad=0.0; replay=None
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(a.epochs):
        order=list(range(len(rows))); random.Random(a.seed+epoch).shuffle(order)
        for start in range(0,len(order),a.accum):
            ids=order[start:start+a.accum]
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for index in ids:
                row=rows[index]; enc=encode(row)
                target=torch.tensor([yes[0] if row['label']!='solar_panel' else no[0]],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
                    loss=F.cross_entropy(logits,target)
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
                (loss/len(ids)).backward()
                losses.append(float(loss.detach()))
                replay=row
                del enc,logits,loss
            gradients=[p.grad for _,p in trainable if p.grad is not None]
            if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError('missing or nonfinite adapter gradients')
            norm=float(torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0))
            max_grad=max(max_grad,norm)
            optimizer.step(); scheduler.step(); step+=1
            if not torch.equal(base.get_input_embeddings().weight[:2,:16].detach(),frozen_probe):
                raise RuntimeError('frozen embedding weights unexpectedly changed')
            if step==1 or step%10==0 or step==total_steps:
                progress=dict(step=step,total_steps=total_steps,loss=sum(losses)/len(losses),grad_norm=norm,
                              seconds=round(time.time()-elapsed,1),peak_gb=torch.cuda.max_memory_allocated()/1e9)
                print('[adapter-step]',json.dumps(progress),flush=True); status('training',**progress)
            if step>=total_steps: break
        if step>=total_steps: break
    if max_grad<=0: raise RuntimeError('adapter training performed no update')
    if not any(float(p.detach().abs().max())>0 for n,p in trainable if 'lora_B' in n):
        raise RuntimeError('LoRA B matrices remained zero')
    final=a.out/'adapter'
    model.save_pretrained(final,save_embedding_layers=False)
    proc.save_pretrained(final)
    model.eval()
    enc=encode(replay)
    with torch.inference_mode():
        expected=model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,[yes[0],no[0]]].float().cpu()
    # 真正卸載 adapter，再從保存檔重載，確認不是只測記憶體中的模型。
    del model, base, optimizer, scheduler, trainable, gradients
    gc.collect(); torch.cuda.empty_cache()
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                                       dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    reloaded=PeftModel.from_pretrained(base,final,is_trainable=False).eval()
    with torch.inference_mode():
        actual=reloaded(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,[yes[0],no[0]]].float().cpu()
    if not torch.allclose(expected,actual,atol=.02,rtol=1e-3):
        raise RuntimeError(f'adapter reload mismatch: {expected.tolist()} vs {actual.tolist()}')
    manifest.update(completed_steps=step,training_seconds=time.time()-elapsed,peak_gb=torch.cuda.max_memory_allocated()/1e9,
                    reload_max_abs_diff=float((expected-actual).abs().max()),max_gradient_norm=max_grad)
    (a.out/'training_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    status('smoke_completed' if a.max_steps else 'completed',steps=step,adapter=str(final),reload_max_abs_diff=manifest['reload_max_abs_diff'])
    print('[adapter-complete]',json.dumps({k:manifest[k] for k in ('fold','smoke_only','completed_steps','training_seconds','peak_gb','reload_max_abs_diff')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
