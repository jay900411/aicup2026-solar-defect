"""Freeze the labels of the original IR crops *before* fitting a renderer. CPU / stdlib only.

Data host: python -I -B lcond_labels.py --prepare   (new destination only)
           python -I -B lcond_labels.py --verify    (read-only, re-reads the original sources)
verify(root) -> (list of decoded records in JSONL order, decoded receipt); any mismatch raises.
Only split == 'train' is fit-eligible. Indices belong to their own raw store; both image digests
cover crops_IR.npy[idx, 0], C-order 128 x 80 uint8. rel_p95 is from s61, not a class or subtype.
"""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import sys


AREA = Path('runs/research_20261202')
OUT = AREA / 'lcond_labels_v1'
STORES = {'base': 'merged2f', 'extra': 'merged2bii'}
VIEWS = ('s61', 'native')
ROW_COUNT = 61814  # in EACH registered source manifest, before any filtering
MANIFEST_HASHES = {
    'merged2f_s61': 'acb616c64340c72f6e7e965368cc99ed129dd24ffc02ad25e6428b99b9000cf6',
    'merged2f_native': '340ad89efb3d778148ccabdfb0b74ae03d0f6050009f57bdd4e09030ed6e2c4c',
    'merged2bii_s61': '2bed93943575fdb4437cb0dacb0df47a43845a2a4be6f9463f1c8adabf0534aa',
    'merged2bii_native': 'f1e3c78cb277cfe22a908748f7262c84900d3d2295a3b6d98bb39d83ae4866d5',
}
# The independent raw-file and flight pins are also used in fold_refiner_source.py.
BASE_S61_NPY_SHA = 'f828b814dc59c21d822e2af437592d5f5e61c15ff22962a2ba5035582b3fd334'
GROUPS_SHA = 'a0a32c7e892a72e42d986e803d8b57afc963c5ceaa959092cb375215ca48c2f8'
# Independent original-generator replay, not a checksum inferred from the file being registered.
SIDECAR_SHA = 'fc7e621e1473fae77fef97e7b8512d36779291c87419a4b5496e7e15f7e9bf69'
SIDE_COUNTS = {1: 505, 2: 245}
EXTRA_COUNTS = {'neg_region': 1500, 'pos_region_cell_dark': 732, 'pos_region_cell': 768}
REVIEW_FAMILIES = {56894: 'pos_cells', 60882: 'pos_V1', 57157: 'pos_substring', 61176: 'pos_V2',
                   58981: 'neg_V2', 58158: 'neg_streak', 56402: 'neg_blob', 61605: 'neg_V2',
                   58824: 'pos_V2', 59236: 'pos_V2', 60740: 'pos_V2'}
HOT, NORMAL = 'hotspot', 'solar_panel'
FAMILIES = {'pos_cells': (HOT, 'cells'), 'pos_substring': (HOT, 'substring'),
            'pos_V1': (HOT, 'ring'), 'pos_V2': (HOT, None),
            # region_cell: local heating inside a bright region, without the broken border; not necessarily one cell.
            'pos_region_cell_dark': (HOT, 'broken_ring'), 'pos_region_cell': (HOT, 'region_cell'),
            'neg_blob': (NORMAL, 'glare'), 'neg_streak': (NORMAL, 'streak'),
            # neg_V1 adds no lesion; optional grid lines or other background interference can remain.
            'neg_V1': (NORMAL, 'no_added_lesion'), 'neg_V2': (NORMAL, 'shadow_only'),
            'neg_region': (NORMAL, 'bright_region')}
BASE_TAIL = {'pos_V1', 'pos_V2', 'neg_V1', 'neg_V2'}
IDENTITY = ('idx', 'key', 'obj', 'frame', 'group', 'label')
PLANE = 128 * 80
SPLIT_SALT = 'lcond_labels_v1/dev'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(',', ':')) + '\n').encode('utf-8')


def unique_object(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), 'duplicate JSON object key')
    return result


def read_json(data):
    return json.loads(data, object_pairs_hook=unique_object)


def table(data, required):
    rows = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    fields = rows.fieldnames or []
    check(len(fields) == len(set(fields)) and set(required) <= set(fields), 'invalid CSV columns')
    for row in rows:
        check(None not in row and None not in row.values(), f'incomplete CSV row {rows.line_num}')
        yield row


def uint(s):
    check(isinstance(s, str) and s.isascii() and s.isdecimal() and str(int(s)) == s,
          f'invalid nonnegative index: {s!r}')
    return int(s)


def pinned_bytes(path, expected, what):
    data = path.read_bytes()
    check(sha(data) == expected, what + ' SHA256 mismatch')
    return data


def truth(root):
    gp = root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    raw = pinned_bytes(gp, GROUPS_SHA, 'flight groups')
    inputs = {'groups_sha256': sha(raw)}
    groups = {}
    for row in table(raw, ('frame_id', 'group')):
        f, g = row['frame_id'], row['group']
        check(f and g and g != 'EXT' and f not in groups, 'invalid or duplicate official frame')
        groups[f] = g
    gt = {}; annotations = hashlib.sha256(); frames = set()
    for path in sorted((root/'data/train/9_16_train_set/train/IR/label').glob('*.json')):
        f = path.stem; data = path.read_bytes(); shapes = read_json(data)['shapes']
        check(f in groups and isinstance(shapes, list), f'invalid official IR frame {f}')
        frames.add(f); annotations.update(line([path.name, sha(data)]))
        for i, shape in enumerate(shapes):
            label = shape['label']; check(label in (HOT, NORMAL), f'unknown official label: {f}|{i}')
            gt[f, i] = (label, shape.get('reason'))
    check(gt and 'G04' in {groups[f] for f, _ in gt}, 'missing official IR data or G04')
    inputs.update(gt_files=len(frames), gt_shapes=len(gt), gt_files_sha256=annotations.hexdigest())
    data = (root/'runs/research_20261125/hot_entities_gtidx.json').read_bytes()
    inputs['tracks_sha256'] = sha(data); tracks = {}
    for key, track in read_json(data).items():
        f, i = key.split('|'); obs = (f, uint(i))
        check(isinstance(track, str) and track.strip() and obs in gt and gt[obs][0] == HOT,
              'unknown or non-hot official track member: ' + key)
        tracks[obs] = track
    check(set(tracks) == {obs for obs, (label, _) in gt.items() if label == HOT},
          'track coverage differs from official hotspots')
    data = (root/'runs/research_20261114/train_ir_reshoot.json').read_bytes(); inputs['reshoot_sha256'] = sha(data)
    pairs = read_json(data)['pairs']; check(isinstance(pairs, list) and pairs, 'empty reshoot source')
    parent = {f: f for f in frames}

    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]; f = parent[f]
        return f

    def join(left, right):
        check(left in frames and right in frames, f'unknown linked IR frame: {left}/{right}')
        check(groups[left] == groups[right], f'cross-flight link: {left}/{right}')
        a, b = find(left), find(right)
        # Lexical minimum is independent of both edge order and track enumeration.
        parent[max(a,b)] = min(a,b)

    used = 0; unscored = 0
    for pair in pairs:
        r = pair.get('r')  # unscored pairs in this source do not define edges
        if r is None:
            unscored += 1; continue
        check(type(r) in (int, float) and math.isfinite(r), 'invalid reshoot correlation')
        if r >= .8:
            join(pair['k1'], pair['k2']); used += 1
    check(used > 0, 'no qualifying reshoot links')
    first = {}
    for (f, _), t in tracks.items():
        join(f, first.setdefault(t, f))
    inputs.update(reshoot_pairs=len(pairs), reshoot_unscored=unscored, reshoot_used=used,
                  track_ids=len(first), tracked_official_hot=len(tracks))
    return groups, gt, tracks, {f: f'{groups[f]}/{find(f)}' for f in frames}, inputs


def side_map(root):
    raw = pinned_bytes(root/AREA/'lcond_side_labels_v1.json', SIDECAR_SHA, 'sidecar')
    doc = read_json(raw); n = sum(SIDE_COUNTS.values())
    check(doc['format'] == 'partial_sides_v1' and doc['manifest_sha256'] == MANIFEST_HASHES['merged2f_s61']
          and type(doc['checked_v2_pairs']) is int and doc['checked_v2_pairs'] == n
          and isinstance(doc['rows'], dict) and len(doc['rows']) == n, 'sidecar header/coverage mismatch')
    sides = {}
    for idx, entry in doc['rows'].items():
        check(isinstance(entry, dict) and set(entry) == {'key', 'n_sides'} and isinstance(entry['key'], str)
              and type(entry['n_sides']) is int and entry['n_sides'] in (1, 2), 'invalid sidecar entry: ' + idx)
        sides[uint(idx)] = (entry['key'], entry['n_sides'])
    check(Counter(count for _, count in sides.values()) == SIDE_COUNTS, 'sidecar side counts mismatch')
    return sides


class RawCrops:
    """Read only the fixed uint8 C-order NPY layout produced by open_memmap; never execute a header."""
    def __init__(self, fp, name):
        self.fp = fp; self.name = name
        check(fp.read(6) == b'\x93NUMPY', 'not an NPY: ' + name)
        version = fp.read(2); check(version in (b'\x01\0', b'\x02\0', b'\x03\0'), 'unknown NPY version: ' + name)
        fmt = '<H' if version[0] == 1 else '<I'
        n, = struct.unpack(fmt, fp.read(struct.calcsize(fmt)))
        check(0 < n <= 10000, 'invalid NPY header length: ' + name)
        hdr = ast.literal_eval(fp.read(n).decode('ascii').strip()); shape = hdr['shape']
        check(hdr['descr'] == '|u1' and hdr['fortran_order'] is False and isinstance(shape, tuple)
              and all(type(x) is int for x in shape) and shape == (ROW_COUNT, 2, 128, 80),
              'wrong crop shape/dtype/order: ' + name)
        self.offset = fp.tell()
        check(os.fstat(fp.fileno()).st_size == self.offset + ROW_COUNT * 2 * PLANE, 'wrong NPY size: ' + name)
        if name == 'merged2f_s61':
            fp.seek(0); digest = hashlib.sha256()
            for block in iter(lambda: fp.read(1 << 20), b''):
                digest.update(block)
            check(digest.hexdigest() == BASE_S61_NPY_SHA, 'wrong original base s61 NPY SHA256')

    def tile_sha(self, idx):
        self.fp.seek(self.offset + idx * 2 * PLANE)
        tile = self.fp.read(PLANE)
        check(len(tile) == PLANE, f'short source tile: {self.name}:{idx}')
        return sha(tile)


def source_label(row, group, gt, tracks, sides, idx):
    key, f, label = row['key'], row['frame'], row['label']; obj = uint(row['obj'])
    if row['group'] != 'EXT':
        obs = (f, obj // 2)
        check(key == f'train/IR/image/{f}.jpg' and f in group and row['group'] == group[f],
              'unknown official key or flight: ' + key)
        check(obs in gt and label == gt[obs][0], f'official GT index/label mismatch: {key} obj={obj}')
        if obj % 2:
            return None  # jitter rows have been checked but are never part of the frozen data
        return f, 'official', 'unknown', 'not_annotated', gt[obs][1], tracks.get(obs)
    parts = key.split('/')
    check(len(parts) == 4 and parts[0] == 'synth' and parts[3] in FAMILIES and f and obj == 0,
          'unknown synthetic key/draw: ' + key)
    donor, j, family = parts[1], uint(parts[2]), parts[3]
    check(donor in group and (donor, j) in gt and gt[donor, j][0] == NORMAL, 'invalid synthetic background: ' + key)
    expected, subtype = FAMILIES[family]; check(label == expected, 'synthetic label contradicts recipe: ' + key)
    if family == 'pos_V2':
        check(idx in sides and sides[idx][0] == key, f'sidecar index/key mismatch: {idx} {key}')
        return donor, 'synthetic', ('one_side' if sides[idx][1] == 1 else 'two_sides'), 'sidecar', None, None
    return donor, 'synthetic', subtype, 'recipe', None, None


def assign_splits(rows):
    review = {f'base:{idx}' for idx in REVIEW_FAMILIES}
    reserved = set(); group = {}; official_hot = set(); matched = set()
    for r in rows:
        c = r['component']; group[c] = r['group']
        if r['id'] in review:
            check(r['source'] == 'synthetic' and r['key'].rsplit('/', 1)[-1] == REVIEW_FAMILIES[r['idx']]
                  and r['group'] != 'G04', 'wrong review member: ' + r['id'])
            matched.add(r['id']); reserved.add(c)
        if r['source'] == 'official' and r['label'] == HOT:
            official_hot.add(c)
    check(matched == review, 'missing designated review ids')
    strata = defaultdict(list)
    choice = {}
    for c, g in group.items():
        if g == 'G04': choice[c] = 'hold_g04'
        elif c in reserved: choice[c] = 'quarantine'
        else: strata[g, c in official_hot].append(c)
    summary = {}
    for (g, hot), members in sorted(strata.items()):
        # Round n/5 to nearest integer, reserving at least one train component.
        n = len(members); nd = min(n-1, max(1, (n+2)//5))
        ranked = sorted(members, key=lambda c: (sha(line([SPLIT_SALT,g,hot,c])), c))
        for i, c in enumerate(ranked): choice[c] = 'dev' if i < nd else 'train'
        summary[f'{g}/{"official_hot" if hot else "no_official_hot"}'] = {'train': n-nd, 'dev': nd}
    for r in rows:
        r['split'] = 'review' if r['id'] in review else choice[r['component']]
    return summary


def audit(rows):
    # Review rows and their quarantined neighbours deliberately share a component, never with fit or dev.
    owners = {field: {} for field in ('component','frame','track')}; counts = Counter(); joint = Counter()
    for r in rows:
        s = r['split']; check((r['group'] == 'G04') == (s == 'hold_g04'), 'G04 split leak: ' + r['id'])
        bucket = 'review' if s == 'quarantine' else s
        for field, seen in owners.items():
            value = r[field]
            if value is not None:
                check(seen.setdefault(value, bucket) == bucket, f'cross-split {field}: {value}')
        counts[s] += 1; joint[s,r['group'],r['source'],r['label'],r['subtype']] += 1
    check(counts['train'] and counts['hold_g04'] and counts['review'] == len(REVIEW_FAMILIES), 'invalid split counts')
    return dict(sorted(counts.items())), {'/'.join(k): v for k,v in sorted(joint.items())}


def collect(root):
    groups, gt, tracks, component, inputs = truth(root); sides = side_map(root)
    inputs.update(sidecar_sha256=SIDECAR_SHA, side_counts={str(k):v for k,v in SIDE_COUNTS.items()},
                  base_s61_npy_sha256=BASE_S61_NPY_SHA, manifests_sha256={}, manifest_rows={})
    shared = ROW_COUNT - sum(EXTRA_COUNTS.values()); prefix = {}; official = set(); identities = set()
    matched_v2 = set(); families = defaultdict(Counter); rows = []; jitter = 0
    for store, stem in STORES.items():
        hashes = {v: hashlib.sha256() for v in VIEWS}
        tables = []; arrays = {}
        with ExitStack() as stack:
            for v in VIEWS:
                name = f'{stem}_{v}'; folder = root/'runs/synth_keep/aicup_synth'/name
                raw = pinned_bytes(folder/'manifest_IR.csv', MANIFEST_HASHES[name], 'manifest ' + name)
                inputs['manifests_sha256'][name] = MANIFEST_HASHES[name]
                tables.append(table(raw, (*IDENTITY, 'rel_p95')))
                arrays[v] = RawCrops(stack.enter_context((folder/'crops_IR.npy').open('rb')), name)
            n = 0
            for idx, (sim, native) in enumerate(zip(*tables, strict=True)):
                n += 1
                check(idx < ROW_COUNT and sim['idx'] == str(idx) and all(sim[k] == native[k] for k in IDENTITY),
                      f'{store}:{idx} native/s61 identity or index alignment mismatch')
                if idx < shared:
                    hashes['s61'].update(line(sim)); hashes['native'].update(line(native))
                    if store == 'extra': continue  # manifest-only comparison: no shared pixels, labels or rows recounted
                result = source_label(sim, groups, gt, tracks, sides, idx)
                if result is None:
                    check(store == 'base' and idx < shared, 'jitter outside official prefix')
                    jitter += 1; continue
                frame, source, subtype, origin, reason, track = result
                key = sim['key']; obj = uint(sim['obj'])
                if source == 'official':
                    check(store == 'base' and idx < shared, 'official row outside common prefix')
                    official.add((frame,obj//2))
                else:
                    family = key.rsplit('/',1)[1]; families[store][family] += 1
                    allowed = (EXTRA_COUNTS if store == 'extra' else BASE_TAIL if idx >= shared
                               else set(FAMILIES) - BASE_TAIL - EXTRA_COUNTS.keys())
                    check(family in allowed, 'unexpected family in source branch: ' + key)
                    if family == 'pos_V2': matched_v2.add(idx)
                # raw manifest frame is the synthetic *draw* id. Its donor and GT key can repeat.
                identity = (key, obj, sim['frame']); check(identity not in identities, 'duplicate source draw: ' + str(identity))
                identities.add(identity); rel = float(sim['rel_p95'])
                check(math.isfinite(rel), f'non-finite s61 rel_p95: {store}:{idx}')
                rows.append(dict(id=f'{store}:{idx}', store=store, idx=idx, key=key, frame=frame, group=groups[frame],
                                 source=source, label=sim['label'], subtype=subtype, subtype_source=origin, reason=reason,
                                 track=track, component=component[frame], s61_sha256=arrays['s61'].tile_sha(idx),
                                 native_sha256=arrays['native'].tile_sha(idx), rel_p95=rel))
            check(n == ROW_COUNT, f'wrong manifest row count: {store} {n}')
            for v in VIEWS: inputs['manifest_rows'][f'{stem}_{v}'] = n
        prefix[store] = {v: h.hexdigest() for v,h in hashes.items()}
    check(prefix['base'] == prefix['extra'], 'shared manifest prefix mismatch')
    check(official == gt.keys(), 'official original GT membership mismatch')
    check(matched_v2 == sides.keys(), 'sidecar coverage differs from actual pos_V2 indices')
    check(families['extra'] == EXTRA_COUNTS, 'extra region family counts mismatch')
    check(families['base'].keys() == FAMILIES.keys() - EXTRA_COUNTS.keys() and
          all(families['base'][f] == len(sides) for f in BASE_TAIL), 'base family counts mismatch')
    check(len(rows) == ROW_COUNT - jitter + sum(EXTRA_COUNTS.values()), 'included row count mismatch')
    strata = assign_splits(rows); counts, conditions = audit(rows)
    inputs.update(shared_prefix_rows=shared, shared_prefix_metadata_sha256=prefix['base'],
                  skipped_base_jitter=jitter, synthetic_families={k: dict(v) for k,v in families.items()})
    h = hashlib.sha256()
    for r in rows: h.update(line(r))
    receipt = dict(format='lcond_labels_v1', records_sha256=h.hexdigest(), rows=len(rows), inputs=inputs,
                   split_counts=counts, condition_counts=conditions, stratum_components=strata,
                   review_ids=sorted(REVIEW_FAMILIES), split_salt=SPLIT_SALT,
                   pixel_hash_scope='crops_IR.npy[idx,0], C-order uint8[128,80]', rel_p95_view='s61',
                   fit_split='train', isolation_scope='Known donor frames, r>=0.8 reshoots and estimated hot tracks; not complete physical entity truth.')
    return rows, receipt


def readback(out, expected, receipt):
    raw_receipt = (out/'receipt.json').read_bytes(); saved = read_json(raw_receipt)
    check(raw_receipt == line(receipt), 'receipt differs from original inputs, counts, conditions or record digest')
    actual = []; h = hashlib.sha256()
    with (out/'records.jsonl').open('rb') as f:
        for r in expected:
            raw = f.readline(); check(raw == line(r), 'frozen record differs from its source: ' + r['id'])
            h.update(raw); actual.append(read_json(raw))
        check(not f.read(1), 'extra records after expected source membership')
    check(len(actual) == saved['rows'] and h.hexdigest() == saved['records_sha256'], 'records count or SHA256 mismatch')
    return actual, saved


def prepare(root):
    """Create a new freeze; never repair, replace, or fall back from an existing or partial one."""
    root = Path(root); out = root/OUT
    if out.exists(): raise FileExistsError(out)
    rows, receipt = collect(root)  # all source validation precedes creation
    out.mkdir(parents=True, exist_ok=False)  # exclusive, including concurrent --prepare
    with (out/'records.jsonl').open('xb') as f:
        for r in rows: f.write(line(r))
    with (out/'receipt.json').open('xb') as f: f.write(line(receipt))
    return readback(out, rows, receipt)


def verify(root):
    """Return (decoded JSONL rows, decoded receipt), or raise; no cached/fast path and no writes.

    Each call reads all four manifests and annotation/link inputs, hashes the full original base s61
    NPY, and hashes 2 x 10,240 bytes per admitted row. It does not hash the extra store's shared pixels.
    """
    root = Path(root); out = root/OUT
    for name in ('records.jsonl','receipt.json'):
        if not (out/name).is_file(): raise FileNotFoundError(out/name)
    return readback(out, *collect(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true'); mode.add_argument('--verify', action='store_true')
    args = parser.parse_args(); root = Path(sys.executable).parents[2]
    _, receipt = (prepare if args.prepare else verify)(root)
    print(json.dumps({k: receipt[k] for k in ('format','rows','records_sha256','split_counts')}, sort_keys=True))
