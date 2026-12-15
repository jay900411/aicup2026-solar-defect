"""在全量官方訓練集上微調帶範例的灰階 VLM，以固定訓練題獨立重載驗身分。

在獲准使用、已備妥原配方的離線 Python 環境中設定 SP_ROOT；入口與 gray_vlm_fullfit_core.py 放同一目錄。
  python -I -B -u -X utf8 gray_vlm_fullfit.py check-inputs
  python -I -B -u -X utf8 gray_vlm_fullfit.py fit --run examples_v1
  python -I -B -u -X utf8 gray_vlm_fullfit.py replay --run examples_v1
第一行不使用 GPU；後兩行是受控工作要呼叫的子程序，不是共用主機排程器。
不可從命令列換資料、折、步數、模型或打分方式。fit.json 不是重載通過證明；replay.json 也不是準確率。
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))  # also works under -I
import gray_vlm_fullfit_core as c
sys.path.pop(0)

FORMAT = 'gray-vlm-examples-fullfit-v1'
RANK, ALPHA, DROPOUT, LR, DECAY, CLIP = 16, 32, .05, 1e-4, .01, 1.


def write_new(path, doc):
    with path.open('xb') as f:
        f.write(c.canonical(doc) + b'\n')


def import_verified(path, raw):
    """Execute the exact, already hash-checked bytes, not a similarly named import or cached .pyc."""
    name = '_gray_fullfit_locked_' + path.stem
    mod = ModuleType(name); mod.__file__ = str(path); sys.modules[name] = mod
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod


@dataclass
class Corpus:
    root: Path
    locked: SimpleNamespace
    gt: dict
    items: dict
    bank: object
    image_hashes: dict
    epochs: list
    plan: list
    record: dict


def prepare(root):
    os.environ.update(SP_ROOT=str(root), HF_HOME=str(root/'cache/hf'), TORCH_HOME=str(root/'cache/torch'),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    legacy = {f'{c.RELEASE}/{n}': raw for n, raw in c.verified_snapshot(root).items()}
    legacy.update({f'{c.SRC}/{n}': c.pinned(root, f'{c.SRC}/{n}', h) for n, h in c.SUPPORT.items()})
    meta = {n: c.pinned(root, n, h) for n, h in c.TRAIN_META.items()}
    locked = SimpleNamespace(**{Path(n).stem: import_verified(c.local(root, n), raw) for n, raw in legacy.items()})
    groups = locked.splits.load_groups(str(c.local(root, c.GROUPS)))
    c.need(c.file_sha(c.local(root, c.GROUPS)) == c.TRAIN_META[c.GROUPS], 'flight file changed while reading')
    entities = json.loads(meta[c.ENTITIES]); inventory = c.frame_inventory(root, groups)
    gt = locked.labelme.load_train_gt(str(c.local(root, c.TRAIN)), frames=sorted(groups), modalities=('IR',))
    for fr, h in inventory['label'].items():
        c.need(c.file_sha(c.local(root, f'{c.TRAIN}/IR/label/{fr}.json')) == h, 'label changed while reading: ' + fr)
    items = c.collect_items(gt, groups); counts = c.require_full(items, groups)
    bank = c.build_bank(gt, groups, entities, locked.gray_label_refs)
    refs = bank.counts()
    c.need(sum(x['hot_views'] for x in refs.values()) == 444 and sum(x['ids'] for x in refs.values()) == 57 and
           {g: x['pairs'] for g, x in refs.items()} == {'G01': 21, 'G02': 14598, 'G03': 278, 'G04': 511},
           'full reference bank does not reproduce the registered source inventory')
    epochs = c.make_schedule(items, locked.vlm_hardneg.epoch_samples)
    plan = [dict(c.epoch_receipt(ep, batches, items, math.ceil(len(batches)/c.ACCUM)),
                 image_order_sha256=c.planned_layout(ep, batches, bank)) for ep, batches in enumerate(epochs)]
    source = {**{n: c.sha(raw) for n, raw in legacy.items()}, f'{c.RELEASE}/bundle.json': c.BUNDLE,
              **{Path(p).name: c.file_sha(Path(p)) for p in (__file__, c.__file__)}}
    tr = locked.vlm_train_ir_gray
    recipe = dict(model=tr.MODEL, revision=tr.REV, target_modules=tr.TARGETS, rank=RANK, lora_alpha=ALPHA,
                  lora_dropout=DROPOUT, bias='none', dtype='bfloat16', attention='sdpa', use_cache=False,
                  gradient_checkpointing='nonreentrant', optimizer='AdamW', lr=LR, weight_decay=DECAY,
                  grad_clip=CLIP, schedule='5% warmup then cosine with floor 0.1', loss='BCE(logit[是]-logit[否])',
                  epochs=c.EPOCHS, neg_per_pos=c.RATIO, pos_balance='none', seed=c.SEED, micro=c.MICRO, accum=c.ACCUM,
                  target_flip_probability=.5, ref_flip=False, crop='native grayscale, 2x context, green outline',
                  crop_pixels=448, question=locked.gray_label_packet.QUESTION, reference_policy='gray-label-v1|0|full',
                  padding_side='left', replay_batch=4, replay_phase='probe', replay_flip=False, replay_autocast=False)
    record = dict(format=FORMAT, sources=source, recipe=recipe, official_inputs=c.TRAIN_META, counts=counts,
                  frames_sha256={part: c.sha(c.canonical(v)) for part, v in inventory.items()},
                  item_labels_sha256=c.sha(c.canonical(items)), reference_sources=refs, planned_epochs=plan)
    return Corpus(root, locked, gt, items, bank, inventory['image'], epochs, plan, record)


class Inputs:
    def __init__(self, corpus, *, inputs_only=False):
        self.inputs_only = inputs_only
        if inputs_only:
            c.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'input-only check requires CUDA to be hidden in this process')
        import torch
        import peft
        import transformers
        from PIL import Image
        self.data = corpus; self.t = torch; self.Image = Image
        self.tr = corpus.locked.vlm_train_ir_gray; self.packet = corpus.locked.gray_label_packet
        self.cv, self.np = self.tr.cv2, self.tr.np
        if inputs_only:
            c.need(not torch.cuda.is_initialized(), 'input-only check must stay on CPU')
            self.cv.setNumThreads(1); torch.set_num_threads(1)
        else:
            c.need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'registered CUDA/bf16 environment required')
        random.seed(c.SEED); self.np.random.seed(c.SEED); torch.manual_seed(c.SEED)
        if not inputs_only: torch.cuda.manual_seed_all(c.SEED)
        self.proc = transformers.AutoProcessor.from_pretrained(self.tr.MODEL, revision=self.tr.REV, local_files_only=True)
        self.proc.tokenizer.padding_side = 'left'
        yes, no = (self.proc.tokenizer.encode(s, add_special_tokens=False) for s in ('是', '否'))
        c.need(len(yes) == len(no) == 1 and yes != no, 'expected distinct, single-token yes/no')
        self.answer_ids = [yes[0], no[0]]
        self.runtime = dict(torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
                            cv2=self.cv.__version__, numpy=self.np.__version__, cuda=torch.version.cuda,
                            device='cpu-input-check' if inputs_only else torch.cuda.get_device_name(), answer_ids=self.answer_ids,
                            image_processor_sha256=c.sha(self.proc.image_processor.to_json_string().encode()),
                            chat_template_sha256=c.sha(c.canonical(self.proc.chat_template)))

    @lru_cache(maxsize=64)
    def frame(self, key):
        fr = Path(key).stem
        c.need(key in self.data.gt, 'unregistered training image')
        raw = c.pinned(self.data.root, f'{c.TRAIN}/IR/image/{fr}.jpg', self.data.image_hashes[fr])
        gray = self.cv.imdecode(self.np.frombuffer(raw, self.np.uint8), self.cv.IMREAD_GRAYSCALE)
        c.need(gray is not None, 'unreadable official training image: ' + fr)
        return self.cv.cvtColor(gray, self.cv.COLOR_GRAY2BGR)

    def crop(self, obj):
        key, i = obj
        return self.tr.crop(self.frame(key), self.data.gt[key][i]['points'], ctx=2., size=448)

    @lru_cache(maxsize=32)
    def reference_image(self, obj):
        return self.crop(obj)

    def query_image(self, obj, flip):
        im = self.crop(obj)
        return im[:, ::-1].copy() if flip else im

    def pil(self, im):
        return self.Image.fromarray(self.cv.cvtColor(im, self.cv.COLOR_BGR2RGB))

    def encode(self, requests, phase, audit=False):
        keys = []; images = []; flips = []
        for iid, flip in requests:
            c.need(iid in self.data.items and type(flip) is bool, 'bad training query or flip')
            key, i = iid.rsplit('|', 1); keys.append(iid); flips.append(flip)
            images.append(self.query_image((key, int(i)), flip))
        msgs, flat, orders = c.make_batch(keys, images, phase, self.data.bank, self.data.items, self.packet, self.reference_image)
        texts = [self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in msgs]
        batch = self.proc(text=texts, images=[self.pil(x) for x in flat], return_tensors='pt', padding=True)
        c.need(batch['input_ids'].shape[0] == len(keys) and len(batch['image_grid_thw']) == 3*len(keys)
               and batch['attention_mask'][:, -1].all().item(), 'model inputs do not contain three images per query and a final token')
        if audit: self.audit_batch(batch, keys, flips, orders, texts)
        return batch, orders

    def audit_batch(self, batch, keys, flips, orders, texts):
        """Audit the REAL tokens and per-object pixels against independent crops at the model boundary."""
        proc = self.proc; pad = '<|image_pad|>'; pad_id = proc.tokenizer.convert_tokens_to_ids(pad)
        merge = int(proc.image_processor.merge_size); pi = 0
        for row, (iid, flip, order, text) in enumerate(zip(keys, flips, orders, texts, strict=True)):
            c.need(iid == f'{order[-1][0]}|{order[-1][1]}', 'query is not the last image')
            ids = batch['input_ids'][row][batch['attention_mask'][row].bool()].tolist(); compact = []; runs = []
            for tok, it in groupby(ids):
                n = sum(1 for _ in it)
                if tok == pad_id: runs.append(n); compact.append(tok)
                else: compact.extend([tok]*n)
            decoded = proc.tokenizer.decode(compact, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            fields = decoded.split(pad)
            c.need(decoded == text and len(fields) == 4 and self.packet.QUESTION in fields[-1]
                   and '標註為「' not in fields[-1], 'final decoded text differs from the registered example format')
            slots = []
            for j, obj in enumerate(order):
                if j < 2:
                    label = self.packet.CLASS_NAME[self.data.bank.labels[obj]]
                    c.need(f'標註為「{label}」' in fields[j+1], 'reference labels out of order')
                # Independent registered path: imread and original crop, not our cache/decoder.
                key, idx = obj; path = c.local(self.data.root, f'{c.TRAIN}/IR/image/{Path(key).name}')
                gray = self.cv.imread(str(path), self.cv.IMREAD_GRAYSCALE)
                c.need(gray is not None, 'unreadable reference crop during input audit')
                crop = self.tr.crop(self.cv.cvtColor(gray, self.cv.COLOR_GRAY2BGR), self.data.gt[key][idx]['points'])
                image = self.pil(crop[:, ::-1].copy() if j == 2 and flip else crop)
                single = proc.image_processor(images=[image], return_tensors='pt')
                grid = batch['image_grid_thw'][3*row + j]; n = int(grid.prod()); slots.append(n//(merge*merge))
                c.need(self.t.equal(single['image_grid_thw'][0], grid) and
                       self.t.equal(single['pixel_values'], batch['pixel_values'][pi:pi+n]), 'wrong crop in model pixels')
                pi += n
            c.need(runs == slots, 'image tokens and image grids disagree')
        c.need(pi == len(batch['pixel_values']), 'unconsumed model pixels')

    def base(self):
        c.need(not self.inputs_only, 'input-only check cannot load model weights')
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(self.tr.MODEL, revision=self.tr.REV, local_files_only=True,
                                                                 dtype=self.t.bfloat16, attn_implementation='sdpa').cuda()
        # 載入時已指定 revision＋local_files_only；有些版本不填 _commit_hash，只拒絕明確不同的版本。
        c.need(getattr(model.config, '_commit_hash', None) in (None, self.tr.REV), 'wrong base model revision')
        model.config.use_cache = False
        targets = {n for n, _ in model.named_modules() if re.fullmatch(self.tr.TARGETS, n)}
        c.need(targets, 'pinned LoRA target expression matched no modules')
        return model, targets

    def logits(self, model, batch):
        out = model(**{k: v.cuda() for k, v in batch.items()}, use_cache=False, logits_to_keep=1)
        logits = out.logits[:, -1, :].float()[:, self.answer_ids]
        c.need(logits.shape == (len(batch['input_ids']), 2), 'expected one yes/no logit pair per query')
        return logits

    def probe_inputs(self):
        # Fixed by official IDs before the fit, never by model output. One batch on both sides of save/load.
        pos, neg = (sorted(k for k, y in self.data.items.items() if y == label) for label in (1, 0))
        keys = [pos[0], neg[0], pos[-1], neg[-1]]
        batch, orders = self.encode([(k, False) for k in keys], 'probe', audit=True)
        h = c.sha(c.canonical({k: tensor_hash(self.t, v) for k, v in batch.items()}))
        return batch, dict(keys=keys, orders=[[list(obj) for obj in o] for o in orders], inputs_sha256=h)

    def probe_logits(self, model, batch):
        model.eval()
        with self.t.inference_mode():
            return self.logits(model, batch).cpu().tolist()


def tensor_hash(torch, tensor):
    t = tensor.detach().cpu().contiguous()
    return [str(t.dtype), list(t.shape), c.sha(t.view(torch.uint8).numpy().tobytes())]


def adapter_params(model, targets, train):
    params = {}; covered = defaultdict(set)
    for n, p in model.named_parameters():
        match = re.fullmatch(r'base_model\.model\.(.+)\.lora_([AB])\.default\.weight', n)
        c.need(p.requires_grad == (train and bool(match)), 'unexpected trainable/frozen parameter: ' + n)
        if match:
            module, which = match.groups(); covered[which].add(module); params[n] = p
    c.need(covered['A'] == covered['B'] == targets, 'LoRA does not cover exactly the pinned base modules')
    return params


def weight_record(torch, params):
    by_part = defaultdict(dict); counts = defaultdict(int)
    for n, p in params.items():
        scope = 'vision' if '.visual.' in n else 'language' if '.language_model.' in n else None
        c.need(scope is not None, 'LoRA outside vision and language targets')
        which = scope + ('_B' if '.lora_B.' in n else '_A'); cpu = p.detach().cpu()
        c.need(torch.isfinite(cpu).all().item(), 'nonfinite LoRA tensor: ' + n)
        by_part[which][n] = tensor_hash(torch, cpu); counts[which] += p.numel()
    return {k: dict(tensors=len(v), params=counts[k], sha256=c.sha(c.canonical(v))) for k, v in by_part.items()}


def check_updates(before, after, steps):
    c.need(steps == [195]*3 and sum(steps) == 585, 'not three complete epochs or 585 executed updates')
    c.need(set(before) == set(after) == {'vision_A', 'vision_B', 'language_A', 'language_B'}, 'missing LoRA scopes')
    for part, v in before.items():
        c.need(after[part]['params'] == v['params'] > 0 and after[part]['tensors'] == v['tensors'] > 0, 'LoRA layout changed')
        if part.endswith('_B'):
            c.need(v['sha256'] != after[part]['sha256'], 'no learned LoRA B change: ' + part)


def check_config(cfg, model, revision, targets):
    expected = dict(peft_type='LORA', inference_mode=True, base_model_name_or_path=model, revision=revision,
                    target_modules=targets, bias='none', r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT)
    c.need(all(cfg.get(k) == v for k, v in expected.items()) and not cfg.get('modules_to_save'), 'not the pinned PEFT configuration')


def train(rt, model, params):
    torch = rt.t; data = rt.data; total = sum(p['updates'] for p in data.plan); warm = max(1, int(total*.05))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
    weights = list(params.values()); opt = torch.optim.AdamW(weights, lr=LR, weight_decay=DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warm if s < warm else
                                              max(.1, .5*(1+math.cos(math.pi*(s-warm)/max(total-warm, 1)))))
    model.train(); actual = []; step = 0
    for ep, mbs in enumerate(data.epochs):
        used = []; updates = 0; layouts = hashlib.sha256()
        for s in range(0, len(mbs), c.ACCUM):
            group = mbs[s:s+c.ACCUM]; opt.zero_grad(set_to_none=True)
            for mb in group:
                requests = [(k, flip) for k, _, _, flip in mb]
                labels = [y for _, y, _, _ in mb]; weights_mb = [w for _, _, w, _ in mb]
                batch, orders = rt.encode(requests, f'train:{ep}')
                observed = c.observed_rows(requests, orders, labels, weights_mb)
                y = torch.tensor(labels, dtype=torch.float32, device='cuda'); wt = torch.tensor(weights_mb, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pair = rt.logits(model, batch); z = pair[:, 0] - pair[:, 1]
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none') * wt).mean()
                c.need(torch.isfinite(loss).item(), 'nonfinite training loss'); (loss/len(group)).backward()
                used.append(observed); layouts.update(c.canonical(orders) + b'\n')
            if step == 0: c.need(all(p.grad is not None for p in weights), 'first update missing a target LoRA gradient')
            torch.nn.utils.clip_grad_norm_(weights, CLIP, error_if_nonfinite=True); opt.step(); sched.step()
            step += 1; updates += 1
            if step == 1 or step % 20 == 0 or step == total: print(f'[fit] step={step}/{total}', flush=True)
        receipt = dict(c.epoch_receipt(ep, used, data.items, updates), image_order_sha256=layouts.hexdigest())
        c.need(receipt == data.plan[ep], 'actual epoch differs from approved full schedule'); actual.append(receipt)
    # Independent of our Python loop counters: all vision/language parameters must have actually stepped.
    counters = {int(opt.state[p]['step'].item()) for p in weights}
    c.need(step == total == 585 and counters == {step}, 'AdamW step counters differ')
    opt.zero_grad(set_to_none=True)
    return actual, counters.pop()


def fit(out, rt):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors import safe_open
    d = rt.data
    # Dry-run the real training processor before the first update (including the target flip).
    rt.encode([(k, flip) for k, _, _, flip in d.epochs[0][0]], 'train:0', audit=True)
    probe_batch, probe = rt.probe_inputs()
    base, targets = rt.base(); base_config = c.sha(base.config.to_json_string(use_diff=False).encode())
    model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=rt.tr.TARGETS,
                                             bias='none'), revision=rt.tr.REV)
    cfg = model.peft_config['default']
    c.need((cfg.base_model_name_or_path, cfg.revision) == (rt.tr.MODEL, rt.tr.REV), 'PEFT base/revision differs before fit')
    params = adapter_params(model, targets, train=True); before = weight_record(rt.t, params)
    actual, steps = train(rt, model, params); after = weight_record(rt.t, params)
    check_updates(before, after, [ep['updates'] for ep in actual])
    # Checkpoint first: if the live inference probe is interrupted, do not lose the completed weights.
    adapter = c.local(out, 'adapter'); adapter.mkdir()
    model.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
    files = c.adapter_files(adapter)
    check_config(json.loads((adapter/'adapter_config.json').read_bytes()), rt.tr.MODEL, rt.tr.REV, rt.tr.TARGETS)
    expected = set(get_peft_model_state_dict(model, save_embedding_layers=False))
    with safe_open(str(adapter/'adapter_model.safetensors'), framework='pt', device='cpu') as f:
        c.need(set(f.keys()) == expected == {n.replace('.default.weight', '.weight') for n in params},
               'serialized tensors differ from the complete LoRA-only weight set')
    probe['active'] = rt.probe_logits(model, probe_batch)
    with model.disable_adapter(): probe['bare'] = rt.probe_logits(model, probe_batch)
    c.check_replay(probe, probe)  # qualify this live, pre-reload control; this is not a reload test
    doc = dict(d.record, runtime=rt.runtime, actual_epochs=actual, optimizer_steps=steps, base_config_sha256=base_config,
               initial_weights=before, fitted_weights=after, adapter_files=files, training_probe=probe)
    write_new(out/'fit.json', doc)
    print(f'[fit saved] optimizer_steps={steps} fresh_replay_required=True fit_sha256=' + c.file_sha(out/'fit.json'), flush=True)


def read_fit(out):
    raw = c.local(out, 'fit.json').read_bytes(); doc = json.loads(raw)
    required = {'actual_epochs', 'planned_epochs', 'initial_weights', 'fitted_weights', 'adapter_files', 'training_probe',
                'base_config_sha256', 'recipe', 'runtime'}
    c.need(isinstance(doc, dict) and required <= doc.keys() and doc.get('format') == FORMAT
           and doc.get('optimizer_steps') == 585 and doc['actual_epochs'] == doc['planned_epochs'], 'incomplete fit receipt')
    check_updates(doc['initial_weights'], doc['fitted_weights'], [ep['updates'] for ep in doc['actual_epochs']])
    c.check_replay(doc['training_probe'], doc['training_probe'])
    c.need(c.adapter_files(c.local(out, 'adapter')) == doc['adapter_files'], 'saved adapter file fingerprints differ')
    return doc, c.sha(raw)


def replay(out, rt, doc, fit_sha):
    from peft import PeftModel
    c.need(all(doc.get(k) == v for k, v in rt.data.record.items()), 'source, full dataset, recipe or planned epoch differs from fit')
    c.need(doc['runtime'] == rt.runtime, 'strict replay requires the fitting runtime and answer token IDs')
    adapter = c.local(out, 'adapter'); files = c.adapter_files(adapter)
    c.need(files == doc['adapter_files'], 'saved adapter file fingerprints differ')
    check_config(json.loads((adapter/'adapter_config.json').read_bytes()), rt.tr.MODEL, rt.tr.REV, rt.tr.TARGETS)
    batch, probe = rt.probe_inputs(); base, targets = rt.base()
    c.need(c.sha(base.config.to_json_string(use_diff=False).encode()) == doc['base_config_sha256'], 'base configuration changed')
    probe['bare'] = rt.probe_logits(base, batch)  # independently loaded, no adapter attached yet
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False, local_files_only=True).eval()
    loaded = weight_record(rt.t, adapter_params(model, targets, train=False))
    c.need(loaded == doc['fitted_weights'], 'loaded LoRA tensors differ from live fitted weights')
    probe['active'] = rt.probe_logits(model, batch); gap = c.check_replay(doc['training_probe'], probe)
    c.need(c.file_sha(c.local(out, 'fit.json')) == fit_sha, 'fit receipt changed during replay')
    identity = dict(format=FORMAT, purpose='training-side identity check only; not independent performance',
                    fit_sha256=fit_sha, adapter_files=files, reloaded_weights=loaded)
    path = c.local(out, 'replay.json')
    if path.exists():
        # 場測程序再次載入同一份權重：身分欄位要與第一次重載收據相同；本次浮點差距只印出，不改寫收據。
        prior = json.loads(path.read_bytes())
        c.need({k: prior.get(k) for k in identity} == identity, 'refusing to use a different replay receipt')
        gap = dict(vs_fit=gap, vs_first_replay=c.check_replay(prior['training_probe'], probe))
    else:
        write_new(path, dict(identity, training_probe=probe, max_abs_logit_gap_vs_fit=gap))
    print('[replay verified] fixed_train_queries=4 weights_exact=True distinct_from_base=True max_abs_logit_gap='
          + json.dumps(gap), flush=True)
    return model  # 場測只能沿用已通過上述逐參數權重核對的實例。


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = ap.add_subparsers(dest='action', required=True)
    for name in ('fit', 'replay'):
        sub.add_parser(name, allow_abbrev=False).add_argument('--run', required=True, help='name under the isolated full-fit result root')
    sub.add_parser('check-inputs', allow_abbrev=False, help='只用 CPU 驗真實訓練張量，不建結果目錄、不讀測試或載入模型')
    a = ap.parse_args(); root = Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve()
    if a.action == 'check-inputs':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        data = prepare(root); rt = Inputs(data, inputs_only=True)
        rt.encode([(k, flip) for k, _, _, flip in data.epochs[0][0]], 'train:0', audit=True)
        _, probe = rt.probe_inputs(); c.need(not rt.t.cuda.is_initialized(), 'CPU check unexpectedly initialized CUDA')
        print('[CPU inputs checked; NOT trained]', json.dumps(dict(counts=data.record['counts'],
              planned_updates=[e['updates'] for e in data.plan], probe_sha256=probe['inputs_sha256'])), flush=True)
        return
    out = c.run_path(root, a.run)
    if a.action == 'fit': c.need(not out.exists(), 'full-fit run already exists; never resume or overwrite')
    else: doc, fit_sha = read_fit(out)
    data = prepare(root)
    print('[training data]', json.dumps(dict(data.record['counts'], planned_updates=[ep['updates'] for ep in data.plan])), flush=True)
    if a.action == 'fit': out.mkdir(parents=True, exist_ok=False)  # reserve before touching CUDA; failed runs stay incomplete
    rt = Inputs(data)
    if a.action == 'fit': fit(out, rt)
    else: replay(out, rt, doc, fit_sha)


if __name__ == '__main__': main()
