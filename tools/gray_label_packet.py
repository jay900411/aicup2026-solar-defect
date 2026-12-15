"""訓練資料上，建立灰階模組的官方分類題。輸出 Qwen 對話與對應的圖片鍵；不載入模型、不產生預測。"""
from pathlib import PurePosixPath


CLASS_NAME = {'hotspot': '熱點', 'solar_panel': '正常'}
QUESTION = '依照官方訓練集的標註標準，待判圖中綠框內的模組是否屬於「熱點」？只回答「是」或「否」。'


def _frame(item, split):
    key, obj = item
    path = PurePosixPath(key)
    if (len(path.parts) != 4 or path.parts[:3] != ('train', 'IR', 'image')
            or path.suffix != '.jpg' or path.stem not in split or type(obj) is not int or obj < 0):
        raise ValueError(f'不是分折清單內的官方 IR 訓練圖物件：{item}')
    f = split[path.stem]
    if type(f) is not int or f not in (1, 2, 3, 4):
        raise ValueError(f'無效的分折值：{path.stem}')
    return path.stem


def make_packet(mode, target, refs, training_labels, split, held_fold):
    """target 與 refs 為 (官方影像鍵, GT 物件序號)。只查示範的標籤，不向呼叫方要待判圖的答案。

    direct 與 examples 的最後一張永遠是 target。呼叫方必須照回傳的 ids 順序取原圖裁切，
    並先行核對示範實體不重複；本函式只能驗證來源、折、影格及物件，不從編號推測是否重拍。
    """
    if mode not in ('direct', 'examples') or type(held_fold) is not int or held_fold not in (1, 2, 3, 4):
        raise ValueError('無效的題型或灰階留出折')
    target_frame = _frame(target, split)
    refs = list(refs)
    if mode == 'direct' and refs:
        raise ValueError('直接分類題不應含示範圖')
    if len(set(refs)) != len(refs):
        raise ValueError('重複的示範物件')
    parts = []
    labels = set()
    for ref in refs:
        fr = _frame(ref, split)
        if split[fr] == held_fold or fr == target_frame:
            raise ValueError('示範來自留出折或待判影格')
        label = training_labels.get(ref)
        if label not in CLASS_NAME:
            raise ValueError('示範缺少有效的官方 IR 標註')
        labels.add(label)
        parts.extend([{'type': 'image'}, {'type': 'text', 'text': f'上圖是訓練範例，綠框內模組的官方標註為「{CLASS_NAME[label]}」。'}])
    if mode == 'examples' and labels != set(CLASS_NAME):
        raise ValueError('範例題必須同時有官方熱點與正常範例')
    parts.extend([{'type': 'text', 'text': '下面是待判圖。'}, {'type': 'image'}, {'type': 'text', 'text': QUESTION}])
    return [{'role': 'user', 'content': parts}], [*refs, target]


def make_batch(mode, keys, query_images, *, split, fold, seed, phase, bank, ref_image):
    """每列末圖使用呼叫方傳入的待判圖（保留其擴增），只依鍵與階段抽示範，不接受待判答案。"""
    import random
    if mode not in ('direct', 'examples') or (bank is None) != (mode == 'direct'):
        raise ValueError('題型與示範池不符')
    if not keys or len(keys) != len(query_images):
        raise ValueError('待判鍵與影像必須非空且一一對齊')
    if phase not in ('held', 'probe') and not (phase.startswith('train:') and phase[6:].isdecimal()):
        raise ValueError('未知的示範抽樣階段')
    messages, flat, orders = [], [], []
    for iid, im in zip(keys, query_images):
        key, idx = iid.rsplit('|', 1); target = key, int(idx)
        refs = [] if bank is None else bank.draw(PurePosixPath(key).stem, random.Random(f'gray-label-v1|{seed}|{fold}|{phase}|{iid}'))
        msg, order = make_packet(mode, target, refs, {} if bank is None else bank.labels, split, fold)
        messages.append(msg); orders.append(order)
        flat.extend(ref_image(r) for r in order[:-1]); flat.append(im)
    return messages, flat, orders


def check_input():
    """在專案資料環境以 --check-input 執行：每折一個排線樣本。僅 CPU、官方訓練檔、離線處理器。"""
    import hashlib
    import importlib.util
    import json
    import math
    import os
    import sys
    from collections import defaultdict
    from itertools import groupby
    from pathlib import Path

    root = Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2])
    os.environ.update(SP_ROOT=str(root), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    src = root/'code_releases/vlmhn-5bd76ec/src'
    trainer = root/'code_releases/gray4vlm-6e739472892d/vlm_train_ir_gray.py'
    spec = importlib.util.spec_from_file_location('locked_gray_trainer', trainer)
    locked = importlib.util.module_from_spec(spec); spec.loader.exec_module(locked)
    sys.path.insert(0, str(src))
    import cv2
    import torch
    from PIL import Image
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    from transformers import AutoProcessor

    cv2.setNumThreads(1); torch.set_num_threads(1)
    train = root/'data/train/9_16_train_set/train'
    gt = load_train_gt(str(train), modalities=('IR',))
    split = json.loads((root/'data/derived/split_gray4.json').read_text(encoding='utf-8'))
    if any(type(v) is not int for v in split.values()) or set(split.values()) != {1, 2, 3, 4}:
        raise ValueError('需要原始四折整數分折清單；不自動改寫折號')
    groups = load_groups(str(root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    proc = AutoProcessor.from_pretrained(locked.MODEL, revision=locked.REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    pad = '<|image_pad|>'; image_id = proc.tokenizer.convert_tokens_to_ids(pad)

    def image(item):
        key, i = item
        raw = cv2.imread(str(train/'IR/image'/PurePosixPath(key).name), cv2.IMREAD_GRAYSCALE)
        if raw is None: raise FileNotFoundError(key)
        crop = locked.crop(cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), gt[key][i]['points'])
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def encode(mode, q, refs, labels, fold, images):
        msg, order = make_packet(mode, q, refs, labels, split, fold)
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        batch = proc(text=[text], images=[images[k] for k in order], return_tensors='pt', padding=True)
        grid = batch['image_grid_thw'].tolist(); pixels = batch['pixel_values']
        slots = [math.prod(g) for g in grid]
        if len(grid) != len(order) or sum(slots) != pixels.shape[0] or pixels.device.type != 'cpu':
            raise ValueError('圖像格數、像素張量或設備不符')
        digests = [hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for v in pixels.split(slots)]
        # 將真實 input_ids 中每張圖的連續 image pad 收回一個，再和原題逐字比。
        token_ids = batch['input_ids'][0].tolist(); compact = []; image_runs = []
        for tok, run in groupby(token_ids):
            n = sum(1 for _ in run)
            if tok == image_id: image_runs.append(n); compact.append(tok)
            else: compact.extend([tok]*n)
        merge = int(proc.image_processor.merge_size)
        if image_runs != [n//(merge*merge) for n in slots]: raise ValueError('圖片 token 數與格數不符')
        decoded = proc.tokenizer.decode(compact, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        fields = decoded.split(pad)
        if decoded != text or len(fields) != len(order)+1 or QUESTION not in fields[-1] or '標註為「' in fields[-1]:
            raise ValueError('前處理後的文字或待判圖位置不符')
        for i, ref in enumerate(refs, start=1):
            if f'標註為「{CLASS_NAME[labels[ref]]}」' not in fields[i]: raise ValueError('解碼後的範例標籤錯位')
        return order, digests, image_runs

    for fold in (1, 2, 3, 4):
        banks = defaultdict(lambda: defaultdict(list)); q = None
        for key, rows in sorted(gt.items()):
            fr = PurePosixPath(key).stem
            for i, row in enumerate(rows):
                if len(row['points']) < 3: continue
                if split[fr] == fold:
                    if q is None: q = (key, i)  # 只取第一個有框物件；不讀類別或成因
                elif row['label'] in CLASS_NAME:
                    banks[groups[fr]][row['label']].append((key, i))
        refs = None
        for group, bank in sorted(banks.items()):
            if not bank['hotspot']: continue
            h = bank['hotspot'][0]
            n = next((v for v in bank['solar_panel'] if v[0] != h[0]), None)
            if n:
                refs = [h, n]; break
        if q is None or refs is None: raise ValueError(f'折 {fold} 缺題目或同航次的正、負示範')
        if groups[PurePosixPath(q[0]).stem] == group: raise ValueError('示範航次與留出航次重疊')
        labels = {item: gt[item[0]][item[1]]['label'] for item in refs}
        images = {item: image(item) for item in [*refs, q]}
        if any(im.size != (448, 448) for im in images.values()): raise ValueError('不是初始版本的 448 px 裁切')
        singles = {item: encode('direct', item, [], {}, fold, images)[1][0] for item in images}
        if len(set(singles.values())) != 3: raise ValueError('獨立圖像張量重複，不能用來驗換序')
        for order in (refs, refs[::-1]):
            ids, got, counts = encode('examples', q, order, labels, fold, images)
            if got != [singles[k] for k in ids]: raise ValueError('三圖中的像素張量和各自單獨處理的圖不同')
        if torch.cuda.is_initialized(): raise RuntimeError('本檢查不應初始化 CUDA')
        print(f'fold={fold} source_flight={group} images=3 image_tokens={counts} both_orders=OK target_matches_direct=OK cpu_only=True', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=check_input.__doc__)
    parser.add_argument('--check-input', action='store_true', required=True)
    parser.parse_args()
    check_input()
