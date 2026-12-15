"""Registered balanced-batch classifier trial (docs/spec/labelled-source-scale.md).

Shared pieces: the batch-table replay sampler, the registered verdict rule, and --prepare, which
builds the full-pool training sets from the verified small-pool sets plus the 6,077 paired images.
Nothing here trains, scores the test set, or uploads.
"""
import csv, hashlib, json, shutil, sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.executable).parents[2]
STORE = ROOT/'runs/research_20261202'
AREA = STORE/'solar_source_scale_cls_v1'
PRIOR = STORE/'solar_hotspot_L1_224_v1'
SCALE = STORE/'solar_source_scale_L1_v1'
TRAINER = ROOT/'code_releases/hardneg-fb291de'
GEN = ROOT/'code_releases/lcond-a15a196ad0b3'
PRIOR_PREP = '05032f126bbdf683d3d8324511a019391af77c97c240594a8dda186a722e4a75'
SCALE_COMPLETE = '4f3e7230ee8be351b6fe685fca6a05f974a401bce94ce9310b255aa6f7ebef8a'
LEDGER = 'cf536d19f9ad8ad5ccc8ebdcf3c763b0d03f408d43c040d70cdb1360fe280dd4'
N0, NS, NF, NE = 20383, 224, 6077, 7080          # official / small pairs / full pairs / exam rows (both views together: 2 x 3,540)
VIEWS = ('native', 's61')
STEPS, EPOCHS, SPE = 1920, 12, 160
# arm -> (batch table, paired images, batch size)
ARMS = {'dose0': ('small', 'source', 64), 'small_source': ('small', 'source', 128), 'small_approved': ('small', 'approved', 128),
        'full_source': ('full', 'source', 128), 'full_approved': ('full', 'approved', 128)}
OLD_ARMS = {'old_small_source': 'source', 'old_small_approved': 'approved'}
ORDER = [(a, s) for s in (0, 1, 2) for a in ('dose0', 'small_source', 'small_approved', 'full_source', 'full_approved')]
COMPARISONS = [('C1', 'full_approved', 'full_source'), ('C2', 'small_approved', 'small_source'),
               ('C3a', 'full_source', 'small_source'), ('C3b', 'full_approved', 'small_approved'),
               ('C4a', 'full_source', 'dose0'), ('C4b', 'full_approved', 'dose0'),
               ('C5a', 'small_source', 'old_small_source'), ('C5b', 'small_approved', 'old_small_approved')]
USER_MESSAGE = '已取得授權：先小量試跑'


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def enc(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dg(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def excl(p, v):
    b = v if isinstance(v, bytes) else enc(v)
    with p.open('xb') as f:
        f.write(b)
    need(dg(p) == sha(b), 'readback mismatch: ' + p.name)


class ScheduleSampler:
    """Replays one frozen table: the e-th iteration yields steps e*SPE..(e+1)*SPE-1, flattened in order."""
    def __init__(self, table, steps_per_epoch, epochs, batch):
        need(len(table) == steps_per_epoch * epochs and all(len(r) == batch for r in table), 'table does not match the registered steps/batch')
        self.table, self.spe, self.epochs, self.batch, self.calls = table, steps_per_epoch, epochs, batch, 0

    def __len__(self):
        return self.spe * self.batch

    def __iter__(self):
        need(self.calls < self.epochs, 'sampler iterated more often than the registered epochs')
        e = self.calls
        self.calls += 1
        for row in self.table[e * self.spe:(e + 1) * self.spe]:
            for i in row:
                yield int(i)


def official_part(table, n0):
    """The official half of each balanced step, in batch order (indices below n0 are official rows)."""
    out = [[int(i) for i in row if i < n0] for row in table]
    need(all(len(r) == len(row) // 2 for r, row in zip(out, table)), 'a step is not half official rows')
    return out


def verdict(x, y, margin_top=4, margin_bright=2, margin_ap=0.02):
    """Registered rule. x, y: {view: {ap, seed_ap[3], track_ap, top_expected, bright_top}}."""
    seeds = {v: sum(a > b for a, b in zip(x[v]['seed_ap'], y[v]['seed_ap'])) for v in VIEWS}
    track = all(x[v]['track_ap'] >= y[v]['track_ap'] for v in VIEWS)
    top = all(x[v]['top_expected'] >= y[v]['top_expected'] - margin_top for v in VIEWS)
    bright = all(x[v]['bright_top'] <= y[v]['bright_top'] + margin_bright for v in VIEWS)
    ap = all(x[v]['ap'] >= y[v]['ap'] - margin_ap for v in VIEWS)
    detail = {'seed_wins': seeds, 'track_not_lower': track, 'top_within_4': top, 'bright_within_2': bright, 'ap_within_0.02': ap}
    if all(n >= 2 for n in seeds.values()) and track and top and bright:
        return 'beats', detail
    if top and bright and ap:
        return 'non_inferior', detail
    return 'worse_or_mixed', detail


def manifest(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def exposure(table, kind, end):
    import numpy as np
    c = np.bincount(np.asarray(table).ravel(), minlength=end)[:end]; k = kind[:end]; out = {}
    for g, name in enumerate(('official_hot', 'official_normal', 'paired_hot', 'paired_normal')):
        v = c[k == g]
        if len(v):
            out[name] = [int(v.min()), float(np.median(v)), int(v.max())]
    return out


def prepare():
    import numpy as np
    sys.path.insert(0, str(GEN)); sys.path.insert(0, str(TRAINER/'src'))
    from lcond_labels import verify
    from spkit.text.reason_rules import reason_category
    from spkit.train_cls import split_rows
    need(not AREA.exists() and ROOT.drive.upper() != 'C:' and shutil.disk_usage(ROOT).free > 6 * 2**30, 'output exists or data disk too full')
    need(dg(PRIOR/'prepared.json') == PRIOR_PREP, 'small-pool trial receipt changed'); pr = read(PRIOR/'prepared.json')
    for name in ('source_native', 'source_s61', 'approved_native', 'approved_s61'):
        for f, h in pr['catalog'][name].items():
            need(dg(PRIOR/name/f) == h, 'small-pool dataset changed: ' + name)
    for f, h in pr['files'].items():
        need(dg(PRIOR/f) == h, 'small-pool file changed: ' + f)
    need(dg(SCALE/'COMPLETE.json') == SCALE_COMPLETE, 'scale receipt changed'); comp = read(SCALE/'COMPLETE.json')
    for f, h in comp['outputs'].items():
        need(dg(SCALE/f) == h, 'scale output changed: ' + f)
    need(not comp['new_classifier_trained'] and not comp['new_batch_approved'], 'scale receipt flags changed')
    tidx = lines(SCALE/'training_index.jsonl'); labels = lines(SCALE/'image_labels.jsonl'); images = np.load(SCALE/'images.npy', mmap_mode='r', allow_pickle=False)
    prows = read(PRIOR/'rows.json'); prior_pins = read(PRIOR/'pair-inputs.json')
    need(len(tidx) == N0 + NF and len(prows) == N0 + NS + NE, 'unexpected row counts')
    need([(r['id'], r['label']) for r in prows[:N0 + NS]] == [(r['id'], r['label']) for r in tidx[:N0 + NS]], 'small pool is not nested in the full index')
    need(all(r['role'] == 'official' for r in prows[:N0]) and all(r['role'] == 'pair' for r in prows[N0:N0 + NS]) and all(r['role'] == 'exam' for r in prows[N0 + NS:]), 'unexpected roles')
    need(all(t['role'] == 'official' for t in tidx[:N0]) and all(t['role'] == 'paired' for t in tidx[N0:]), 'unexpected index roles')
    rows, receipt = verify(ROOT); by = {r['id']: r for r in rows}
    need(receipt['records_sha256'] == LEDGER, 'label ledger changed')
    base = ROOT/'runs/synth_keep/aicup_synth'; banks, tables = {}, {}
    for store, stem in (('base', 'merged2f'), ('extra', 'merged2bii')):
        for v in VIEWS:
            banks[store, v] = np.load(base/f'{stem}_{v}'/'crops_IR.npy', mmap_mode='r', allow_pickle=False)
            tables[store, v] = manifest(base/f'{stem}_{v}'/'manifest_IR.csv')
    AREA.mkdir()
    excl(AREA/'trial-release.json', {'authorization': USER_MESSAGE, 'scope': 'train and evaluate the registered balanced-batch trial only',
                                     'not_granted': ['visual pass of the 6,077 expanded images', 'replacing the current classifier', 'upload'],
                                     'scale_complete_sha256': SCALE_COMPLETE, 'scale_new_batch_approved_flag': comp['new_batch_approved']})
    total = N0 + NF + NE; pins = {}; catalog = {}
    for arm in ('source', 'approved'):
        for v in VIEWS:
            pdir = PRIOR/f'{arm}_{v}'; parr = np.load(pdir/'crops_IR.npy', mmap_mode='r', allow_pickle=False); pman = manifest(pdir/'manifest_IR.csv'); fields = list(pman[0])
            need(parr.shape == (N0 + NS + NE, 2, 128, 80) and len(pman) == N0 + NS + NE, 'small-pool array shape')
            d = AREA/f'full_{arm}_{v}'; d.mkdir()
            arr = np.lib.format.open_memmap(d/'crops_IR.npy', mode='w+', dtype='u1', shape=(total, 2, 128, 80))
            for s in range(0, N0, 4096):
                arr[s:min(N0, s + 4096)] = parr[s:min(N0, s + 4096)]
            for s in range(0, NE, 4096):
                e = min(NE, s + 4096); arr[N0 + NF + s:N0 + NF + e] = parr[N0 + NS + s:N0 + NS + e]
            man = [dict(r) for r in pman[:N0]]
            for j, t in enumerate(tidx[N0:]):
                r = by[t['id']]; view = t['source_view']; loc = (r['store'], view); q = labels[t['image_index']]
                raw = dict(tables[loc][r['idx']]); x = np.array(banks[loc][r['idx']])
                need(raw['key'] == r['key'] and raw['label'] == r['label'] == t['label'] and r['split'] == 'train' and sha(x[0].tobytes()) == r[view + '_sha256'], 'raw source changed: ' + t['id'])
                need(q['prelabel']['id'] == t['id'] and q['source_view'] == view and q['image_index'] == t['image_index'] and q['role'] in ('prior_approved', 'expanded_pending'), 'paired output mismatch: ' + t['id'])
                pin = {'source': r[view + '_sha256'], 'approved': q['image_sha256']}
                if arm == 'approved':
                    x[0] = images[t['image_index']]; need(sha(x[0].tobytes()) == q['image_sha256'], 'refined pixels changed')
                cat = reason_category(r['label'], r['reason']) if r['source'] == 'official' and r['label'] == 'hotspot' else ''
                if r['source'] == 'official':
                    need(raw['cat'] == cat, 'official reason category mismatch')
                raw.update(idx=str(N0 + j), key=f'pair/{view}/{t["id"]}', frame=r['frame'], group=r['group'], cat=cat); raw.pop('w', None)
                need(set(raw) <= set(fields), 'unexpected manifest column'); raw = {k: raw.get(k, '') for k in fields}
                if j < NS:
                    need(raw == pman[N0 + j] and np.array_equal(parr[N0 + j], x) and prior_pins[str(N0 + j)] == pin, 'first 224 pairs differ from the small-pool trial')
                need(pins.setdefault(str(N0 + j), pin) == pin, 'pin differs between views')
                arr[N0 + j] = x; man.append(raw)
            for r0 in pman[N0 + NS:]:
                rr = dict(r0); rr['idx'] = str(int(r0['idx']) + NF - NS); man.append(rr)
            need([int(r['idx']) for r in man] == list(range(total)), 'manifest idx not contiguous')
            arr.flush(); del arr
            with (d/'manifest_IR.csv').open('x', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(man)
            catalog[d.name] = {k: dg(d/k) for k in ('crops_IR.npy', 'manifest_IR.csv')}
    split = (PRIOR/'split.json').read_bytes(); excl(AREA/'split.json', split); sp = json.loads(split)
    need(all(sp.get(by[t['id']]['frame']) == 0 for t in tidx[N0:]), 'a paired donor frame is not in the training split')
    groups = ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'; exam_keys = [r['key'] for r in pman[N0 + NS:]]
    for arm in ('source', 'approved'):
        m = manifest(AREA/f'full_{arm}_native'/'manifest_IR.csv'); tr, va = split_rows(m, str(groups), '1', 'json', False, str(AREA/'split.json'))
        need([r['key'].split('/', 2)[2] for r in tr] == [t['id'] for t in tidx] and [r['key'] for r in va] == exam_keys, 'trainer split differs from the frozen index by ID')
    excl(AREA/'pair-inputs.json', pins)
    frozen = read(SCALE/'frozen.json'); kind = np.array([(0 if t['role'] == 'official' else 2) + (t['label'] == 'solar_panel') for t in tidx]); expo = {}
    with np.load(SCALE/'batch_indices.npz', allow_pickle=False) as z:
        for s in range(3):
            sm, fu = z[f'small_seed{s}'], z[f'full_seed{s}']
            need(sha(sm.tobytes()) == frozen['schedules'][f'small_seed{s}']['draws_sha256'] and sha(fu.tobytes()) == frozen['schedules'][f'full_seed{s}']['draws_sha256'], 'batch table changed')
            off = np.asarray(official_part(sm.tolist(), N0), np.int32)
            need(np.array_equal(off, np.asarray(official_part(fu.tolist(), N0), np.int32)) and sha(off.tobytes()) == frozen['schedules'][f'small_seed{s}']['common_official_draws_sha256'], 'official draws differ')
            expo[str(s)] = {'small': exposure(sm, kind, N0 + NS), 'full': exposure(fu, kind, N0 + NF), 'dose0': exposure(off, kind, N0)}
    rep = {'catalog': catalog, 'files': {k: dg(AREA/k) for k in ('trial-release.json', 'split.json', 'pair-inputs.json')}, 'prior_prepared': PRIOR_PREP,
           'scale_complete': SCALE_COMPLETE, 'counts': {'official': N0, 'small_pairs': NS, 'full_pairs': NF, 'exam': NE},
           'pair_labels_full': dict(Counter(t['label'] for t in tidx[N0:])), 'exposure_views_min_median_max': expo}
    excl(AREA/'prepared.json', rep)
    print(json.dumps({'catalog_sets': list(catalog), 'pairs': rep['pair_labels_full'], 'exposure_seed0': expo['0']}, ensure_ascii=False))


if __name__ == '__main__':
    need(sys.argv[1:] == ['--prepare'], 'usage: --prepare'); prepare()
