"""Training-only contracts for the full gray VLM fit. No model, GPU, or dataset access on import."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import random
import re

RELEASE = 'code_releases/graylabels-fceb19e19a4e'
BUNDLE = 'fceb19e19a4e6243f10e58d96fa8bfda7a8bcb8604a5b4ad0b9e4e78ff9e1ef7'
SNAPSHOT = {'vlm_train_ir_gray.py': 'bb0acfb443f54827da7c5f8d284d146dca8abfc1baeda0ffb4b806bf28328e85',
            'gray_label_packet.py': 'c812d815c5d4842448c34ca17dde9babf0028104178f0450a27ebcd555af0016',
            'gray_label_refs.py': '5aa97dcfe45789f5205d2af93b3c064e9846f22ec9a72344a27d291fdf486c93'}
SRC = 'code_releases/vlmhn-5bd76ec/src/spkit'
SUPPORT = {'vlm_hardneg.py': '4867fec80534f1ba7a47a1c51b48aa011a4d1cdb5803989e802dad35807ff2f2',
           'data/labelme.py': 'd6fe187e603180b30b7cc9c5798b9efe5343bf9cae097e563ed7b1c60eb4a015',
           'data/splits.py': '0ac5866c8906f685be478348fa0980aad53fd1f42762b07b5c1a841170ea7e01'}
GROUPS = 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
ENTITIES = 'runs/research_20261125/hot_entities_gtidx.json'
TRAIN_META = {GROUPS: 'a0a32c7e892a72e42d986e803d8b57afc963c5ceaa959092cb375215ca48c2f8',
              ENTITIES: 'b8947348fc860b28ec6330754ffbf89da60442cf373370a24fd86afa9b180e80'}
TRAIN = 'data/train/9_16_train_set/train'
RUNS = 'runs/research_20261203/gray_vlm_fullfit'
SEED, EPOCHS, RATIO, MICRO, ACCUM = 0, 3, 6, 4, 4
HOT, NORMAL = 'hotspot', 'solar_panel'


def need(condition, why):
    if not condition:
        raise ValueError(why)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def local(root, rel):
    """No traversal, symlinks or junctions into other datasets, releases, or results."""
    root = root.resolve(); path = root / rel
    need(path.is_relative_to(root) and path.resolve() == path and path != root, f'noncanonical path: {rel}')
    return path


def run_path(root, name):
    need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name) and not PureWindowsPath(name).is_reserved(), 'invalid run name')
    return local(root, f'{RUNS}/{name}')


def pinned(root, rel, expected):
    raw = local(root, rel).read_bytes()
    need(sha(raw) == expected, f'input SHA256 mismatch: {rel}')
    return raw


def verified_snapshot(root):
    need(json.loads(pinned(root, f'{RELEASE}/bundle.json', BUNDLE)) == SNAPSHOT, 'wrong snapshot members')
    return {n: pinned(root, f'{RELEASE}/{n}', h) for n, h in SNAPSHOT.items()}


def validate_frame_names(groups):
    need(groups and all(re.fullmatch(r'train_[0-9]+', f) for f in groups), 'not an official training frame name')


def frame_inventory(root, groups):
    validate_frame_names(groups)
    dirs = [('image', '.jpg'), ('label', '.json')]; paths = {}
    # Check BOTH exact member sets and every path before reading any member's bytes.
    for folder, ext in dirs:
        d = local(root, f'{TRAIN}/IR/{folder}')
        need({p.name for p in d.iterdir() if p.suffix.lower() == ext} == {fr + ext for fr in groups},
             f'official {folder} members differ from the registered training flights')
        paths[folder] = {fr: local(root, f'{TRAIN}/IR/{folder}/{fr}{ext}') for fr in sorted(groups)}
        need(all(p.is_file() for p in paths[folder].values()), f'missing official training {folder}')
    return {folder: {fr: file_sha(p) for fr, p in files.items()} for folder, files in paths.items()}


def collect_items(gt, groups):
    validate_frame_names(groups)
    need(set(gt) == {f'train/IR/image/{f}.jpg' for f in groups}, 'official GT keys do not match training flights')
    return {f'{k}|{i}': int(o['label'] == HOT) for k in sorted(gt) for i, o in enumerate(gt[k])
            if len(o['points']) >= 3 and o['label'] in (HOT, NORMAL)}


def require_full(items, groups):
    counts = Counter(items.values()); flights = set(groups.values())
    need(len(groups) == 1046 and flights == {f'G{i:02d}' for i in range(1, 13)} and counts == {1: 444, 0: 26257},
         'full fit requires the official 1,046 frames, 12 flights, 444 hotspots and 26,257 normals')
    return dict(frames=len(groups), flights=sorted(flights), hot=counts[1], normal=counts[0])


def build_bank(gt, groups, entity_of, refs):
    """No fold argument. Use the locked geometry and actual ReferenceBank.draw hierarchy."""
    items = collect_items(gt, groups)
    hot_ids = {f'{Path(k).stem}|{i}' for iid, y in items.items() if y for k, i in [iid.rsplit('|', 1)]}
    need(set(entity_of) == hot_ids, 'entity map must cover exactly the official hotspots')
    pools = defaultdict(lambda: defaultdict(list)); labels = {}; origin = {}
    for k, rows in sorted(gt.items()):
        fr = Path(k).stem; group = groups[fr]
        hot = [(i, refs.bounds(o['points'])) for i, o in enumerate(rows) if o['label'] == HOT]
        if not hot: continue
        normal = [(i, refs.bounds(o['points'])) for i, o in enumerate(rows) if o['label'] == NORMAL]
        clean = [(i, b) for i, b in normal if not any(refs.intersects(refs.crop_window(b), h) for _, h in hot)]
        for i, b in hot:
            track = entity_of[f'{fr}|{i}']
            need(isinstance(track, str) and track and origin.setdefault(track, group) == group, 'invalid or cross-flight hotspot track')
            partners = tuple((k, j) for j, n in clean if not refs.intersects(refs.crop_window(b), n))
            need(partners, f'no clean same-frame normal for {fr}|{i}')
            pools[group][track].append(((k, i), partners)); labels[k, i] = HOT
            labels.update(dict.fromkeys(partners, NORMAL))
    need(len(pools) >= 2, 'need more than one reference flight')
    return refs.ReferenceBank({g: dict(entities) for g, entities in pools.items()}, labels, dict(groups))


def make_packet(target, refs, bank, items, packet):
    # The registered renderer requires a held fold. Do not manufacture one; reproduce only
    # its three image/text slots, using the pinned class vocabulary and question verbatim.
    k, i = target
    need(type(i) is int and f'{k}|{i}' in items, 'target is not an eligible official training object')
    need(len(refs) == 2 and all(type(j) is int and f'{key}|{j}' in items for key, j in refs)
         and len(set(refs)) == 2 and refs[0][0] == refs[1][0], 'references must be two official, same-frame objects')
    g = bank.groups.get(Path(refs[0][0]).stem)
    need(g in bank.pools and g != bank.groups[Path(k).stem], 'reference flight must differ from query flight')
    need({bank.labels.get(r) for r in refs} == {HOT, NORMAL}, 'references must have both official classes')
    hot, normal = refs if bank.labels[refs[0]] == HOT else refs[::-1]
    need(any(h == hot and normal in partners for views in bank.pools[g].values() for h, partners in views), 'ineligible reference pair')
    return render_examples(target, refs, bank.labels, packet)


def render_examples(target, refs, reference_labels, packet):
    """已驗證的兩個訓練示範與待判圖共用題面，不接受待判答案。"""
    parts = []
    for r in refs:
        parts.extend([{'type': 'image'}, {'type': 'text', 'text': f'上圖是訓練範例，綠框內模組的官方標註為「{packet.CLASS_NAME[reference_labels[r]]}」。'}])
    parts.extend([{'type': 'text', 'text': '下面是待判圖。'}, {'type': 'image'}, {'type': 'text', 'text': packet.QUESTION}])
    return [{'role': 'user', 'content': parts}], [*refs, target]


def draw_order(iid, phase, bank):
    key, i = iid.rsplit('|', 1)
    refs = bank.draw(Path(key).stem, random.Random(f'gray-label-v1|{SEED}|full|{phase}|{iid}'))
    return [*refs, (key, int(i))]


def planned_layout(ep, batches, bank):
    h = hashlib.sha256()
    for batch in batches:
        h.update(canonical([draw_order(iid, f'train:{ep}', bank) for iid, _, _, _ in batch]) + b'\n')
    return h.hexdigest()


def observed_rows(requests, orders, labels, weights):
    observed = []
    for (key, flip), order, y, w in zip(requests, orders, labels, weights, strict=True):
        need(len(order) == 3, 'optimizer input lacks example images')
        frame, i = order[-1]; actual = f'{frame}|{i}'
        need(actual == key, 'loss target and emitted query image disagree')
        observed.append((actual, y, w, flip))
    return observed


def make_batch(keys, images, phase, bank, items, packet, ref_image):
    need(keys and len(keys) == len(images), 'one image per query required')
    need(phase in {'probe', *(f'train:{ep}' for ep in range(EPOCHS))}, 'unknown full-fit phase')
    messages, flat, orders = [], [], []
    for iid, im in zip(keys, images, strict=True):
        need(iid in items, 'unknown official training object')
        order = draw_order(iid, phase, bank)
        msg, order = make_packet(order[-1], order[:-1], bank, items, packet)
        messages.append(msg); orders.append(order); flat.extend(ref_image(r) for r in order[:-1]); flat.append(im)
    return messages, flat, orders


def make_schedule(items, epoch_samples):
    pos, pool = (sorted(k for k, y in items.items() if y == label) for label in (1, 0))
    schedules = []
    for ep in range(EPOCHS):
        rng = random.Random(SEED * 1000 + ep); flip = random.Random(SEED * 7919 + ep)
        sampled = epoch_samples(pos, pool, set(), RATIO * len(pos), 'ctrl', 1., rng)
        by_frame = defaultdict(list)
        for row in sampled: by_frame[row[0].rsplit('|', 1)[0]].append(row)
        frames = sorted(by_frame); rng.shuffle(frames); seq = []
        for fr in frames:
            rows = by_frame[fr]; rng.shuffle(rows); seq.extend((*row, flip.random() < .5) for row in rows)
        schedules.append([seq[i:i+MICRO] for i in range(0, len(seq), MICRO)])
    return schedules


def epoch_receipt(ep, batches, items, updates):
    seen = set(); positives = set(); digest = hashlib.sha256()
    for batch in batches:
        need(len(batch) == MICRO, 'incomplete full-fit microbatch')
        for k, y, w, flip in batch:
            need(k not in seen and items.get(k) == y and y in (0, 1) and w == 1. and type(flip) is bool,
                 'duplicate, out-of-pool or mislabelled training sample')
            seen.add(k)
            if y: positives.add(k)
        digest.update(canonical([ep, batch]) + b'\n')
    need(positives == {k for k, y in items.items() if y} and (len(positives), len(seen)-len(positives)) == (444, 2664),
         'per-epoch official positive or sampled normal coverage mismatch')
    need(len(batches) == 777 and updates == math.ceil(len(batches)/ACCUM) == 195, 'per-epoch tail or update count mismatch')
    return dict(epoch=ep, hot=len(positives), normal=len(seen)-len(positives), microbatches=len(batches),
                updates=updates, target_sha256=digest.hexdigest())


def adapter_files(directory):
    required = {'adapter_model.safetensors', 'adapter_config.json'}; files = {p.name for p in directory.iterdir()}
    need(required <= files <= required | {'README.md'}, 'adapter directory must contain only PEFT files, no base weights')
    result = {}
    for name in sorted(files):
        p = local(directory, name); need(p.is_file() and p.stat().st_size > 0, 'empty or missing adapter file: ' + name)
        result[name] = file_sha(p)
    return result


def check_replay(expected, actual):
    """身分只靠同一批輸入、逐張量權重指紋及「掛上權重 ≠ 裸基底」。

    兩個 GPU 程序的浮點運算不保證逐位元相同，沒有人要求這件事；只回傳最大 logit 差距供紀錄，不據此中止。
    """
    for s in (expected, actual):
        need(len(s['keys']) == len(set(s['keys'])) == len(s['orders']) == 4 and all(len(row) == 3 for row in s['orders']),
             'need four fixed training questions with three images each')
        for field in ('active', 'bare'):
            need(len(s[field]) == 4 and all(len(row) == 2 and all(math.isfinite(x) for x in row) for row in s[field]),
                 'missing or nonfinite replay logits')
        need(any(a-b != x-y for (a, b), (x, y) in zip(s['active'], s['bare'], strict=True)),
             'probe cannot distinguish trained adapter from bare base')
    for field in ('keys', 'orders', 'inputs_sha256'):
        need(expected[field] == actual[field], 'replay inputs differ from the fitted probe: ' + field)
    return {field: max(abs(u - v) for e, a in zip(expected[field], actual[field], strict=True) for u, v in zip(e, a, strict=True))
            for field in ('active', 'bare')}
