"""資料準備的行為規格。所有檔案都是暫存的小型原始輸入，不需 NumPy、GPU 或連線。

給定原標註／合成配方，凍結時逐筆繼承；紅線：不從亮度、reason 或成品猜標籤。
給定兩種成像及側邊回放，讀入時核身分、像素與見證；紅線：不拿共有前綴或近似鍵補數。
給定重拍、熱點追蹤、指定預覽，分割時先合併影格；紅線：不讓同群或 G04 進 fit。
給定已凍結的檔案，驗證時逐列重建；紅線：不覆寫、不信任只和自己對得上的收據。
"""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/seg0_blob'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, ensure_ascii=False).encode('utf-8'))


def put_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def npy_bytes(indices, tag):
    # Standard NPY v1; the module plane, context plane and both views have different pixels.
    header = repr({'descr': '|u1', 'fortran_order': False, 'shape': (len(indices), 2, 128, 80)}).encode('ascii')
    header += b' ' * (-(10 + len(header) + 1) % 64) + b'\n'
    return (b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header +
            b''.join(bytes([i + tag]) * 10240 + bytes([250]) * 10240 for i in indices))


class FrozenLabels(unittest.TestCase):
    def setUp(self):
        try:
            import lcond_labels
        except ImportError:
            self.fail('缺少可在純 CPU 上 prepare／verify 的標籤模組')
        self.m = lcond_labels
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.synth = self.root / 'runs/synth_keep/aicup_synth'
        self.area = self.root / 'runs/research_20261202'
        self.out = self.area / 'lcond_labels_v1'
        self.side = self.area / 'lcond_side_labels_v1.json'
        self.gp = self.root / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
        self.gt = self.root / 'data/train/9_16_train_set/train/IR/label'
        self.tp = self.root / 'runs/research_20261125/hot_entities_gtidx.json'
        self.rp = self.root / 'runs/research_20261114/train_ir_reshoot.json'
        groups = {c: ('G04' if c == 'g' else 'G02' if c == 'z' else 'G01') for c in 'abcdefghijkz'}
        put_csv(self.gp, [dict(frame_id=f, group=g) for f, g in groups.items()])
        put_json(self.tp, {'a|1': 'track0', 'c|1': 'track0', 'h|1': 'track1', 'i|1': 'track2'})
        put_json(self.rp, {'pairs': [dict(k1='a', k2='b', r=.8), dict(k1='e', k2='f', r=.91),
                                     dict(k1='i', k2='h', r=.79), dict(k1='d', k2='j', r=None)]})
        common = []
        for f, g in groups.items():
            shapes = [{'label': 'solar_panel', 'reason': '亮區仍是正常'}]
            if f in 'achi':
                shapes.append({'label': 'hotspot', 'reason': '原標註，不是外型'})
            put_json(self.gt / (f + '.json'), {'shapes': shapes})
            for j, shape in enumerate(shapes):
                for obj in (2*j, 2*j+1):
                    common.append(dict(idx=len(common), key=f'train/IR/image/{f}.jpg', obj=obj,
                                       frame=f, group=g, label=shape['label'], rel_p95='99.75'))
        self.n_official = len(common) // 2

        def add(pool, draws, prefix):
            for n, (f, family) in enumerate(draws):
                pool.append(dict(idx=len(pool), key=f'synth/{f}/0/{family}', obj=0,
                                 frame=f'{prefix}_{n}', group='EXT', rel_p95='99.75',
                                 label='hotspot' if family.startswith('pos') else 'solar_panel'))
        add(common, [('g', 'pos_cells'), ('a', 'neg_blob'), ('d', 'pos_substring'),
                     ('j', 'neg_streak'), ('a', 'neg_blob')], 'synth')
        self.prefix = len(common)
        base = common.copy(); extra = common.copy()
        add(base, [('k', 'pos_V1'), ('k', 'neg_V1'), ('e', 'pos_V2'), ('e', 'neg_V2'),
                   ('j', 'pos_V1'), ('j', 'neg_V1'), ('d', 'pos_V2'), ('d', 'neg_V2')], 'synthf2')
        add(extra, [('b', 'neg_region'), ('b', 'pos_region_cell_dark'), ('g', 'neg_region'),
                    ('g', 'pos_region_cell'), ('a', 'neg_region'), ('a', 'pos_region_cell'),
                    ('a', 'neg_region'), ('a', 'pos_region_cell')], 'synthp')
        self.review_idx = self.prefix + 2
        self.tables = {}
        for store, table in [('merged2f', base), ('merged2bii', extra)]:
            for tag, view in [(0, 's61'), (50, 'native')]:
                name = store + '_' + view; d = self.synth / name
                self.tables[name] = [dict(row, rel_p95='-6.25') if tag else dict(row) for row in table]
                put_csv(d / 'manifest_IR.csv', self.tables[name])
                pixels = [i + (60 if store == 'merged2bii' and i >= self.prefix else 0) for i in range(len(table))]
                (d / 'crops_IR.npy').write_bytes(npy_bytes(pixels, tag))
        side_rows = {str(i): {'n_sides': n, 'key': base[i]['key']} for i, n in
                     [(self.review_idx, 1), (self.prefix+6, 2)]}
        put_json(self.side, {'format': 'partial_sides_v1', 'manifest_sha256': self.man_hash('merged2f_s61'),
                             'checked_v2_pairs': 2, 'rows': side_rows})
        # Only independent input pins change for the miniature release. No loader / verifier is mocked.
        self.pins = dict(ROW_COUNT=len(base), MANIFEST_HASHES={k: self.man_hash(k) for k in self.tables},
                         BASE_S61_NPY_SHA=sha((self.synth/'merged2f_s61/crops_IR.npy').read_bytes()),
                         GROUPS_SHA=sha(self.gp.read_bytes()), SIDECAR_SHA=sha(self.side.read_bytes()),
                         SIDE_COUNTS={1: 1, 2: 1}, REVIEW_FAMILIES={self.review_idx: 'pos_V2'},
                         EXTRA_COUNTS={'neg_region': 4, 'pos_region_cell_dark': 1, 'pos_region_cell': 3})
        fixture_pins = patch.multiple(self.m, **self.pins)
        fixture_pins.start(); self.addCleanup(fixture_pins.stop)

    def man_hash(self, name):
        return sha((self.synth/name/'manifest_IR.csv').read_bytes())

    def change_manifest(self, name, idx, **updates):
        self.tables[name][idx].update(updates)
        put_csv(self.synth/name/'manifest_IR.csv', self.tables[name])
        self.m.MANIFEST_HASHES[name] = self.man_hash(name)

    def prepare(self):
        self.m.prepare(self.root)
        return self.m.verify(self.root)

    def test_original_gt_and_all_known_families_survive_freeze(self):
        rows, receipt = self.prepare()
        self.assertEqual(len(rows), self.n_official + 5 + 8 + 8)
        self.assertEqual(set(rows[0]), set('id store idx key frame group split source label subtype subtype_source reason track component s61_sha256 native_sha256 rel_p95'.split()))
        self.assertEqual(receipt['records_sha256'], sha((self.out/'records.jsonl').read_bytes()))
        real = [r for r in rows if r['source'] == 'official']
        self.assertEqual(len(real), self.n_official)
        self.assertEqual({r['subtype'] for r in real}, {'unknown'})
        normal, hot = real[:2]
        self.assertEqual((normal['idx'], normal['label'], normal['rel_p95'], normal['reason'], normal['track']),
                         (0, 'solar_panel', 99.75, '亮區仍是正常', None))
        self.assertEqual((hot['idx'], hot['label'], hot['reason'], hot['track'], hot['subtype_source']),
                         (2, 'hotspot', '原標註，不是外型', 'track0', 'not_annotated'))
        self.assertEqual((normal['s61_sha256'], normal['native_sha256']),
                         (sha(bytes(10240)), sha(bytes([50])*10240)))
        synth = [r for r in rows if r['source'] == 'synthetic']
        self.assertFalse(any(r['reason'] is not None or r['track'] is not None for r in synth))
        mapping = {r['key'].split('/')[-1]: (r['label'], r['subtype'], r['subtype_source'])
                   for r in synth if not r['key'].endswith('/pos_V2')}
        self.assertEqual(mapping, {
            'pos_cells': ('hotspot','cells','recipe'), 'pos_substring': ('hotspot','substring','recipe'),
            'pos_V1': ('hotspot','ring','recipe'), 'pos_region_cell_dark': ('hotspot','broken_ring','recipe'),
            'pos_region_cell': ('hotspot','region_cell','recipe'), 'neg_blob': ('solar_panel','glare','recipe'),
            'neg_streak': ('solar_panel','streak','recipe'), 'neg_V1': ('solar_panel','no_added_lesion','recipe'),
            'neg_V2': ('solar_panel','shadow_only','recipe'), 'neg_region': ('solar_panel','bright_region','recipe')})
        self.assertEqual([(r['idx'],r['subtype'],r['subtype_source'],r['label']) for r in synth
                          if r['key'].endswith('/pos_V2')],
                         [(self.review_idx,'one_side','sidecar','hotspot'), (self.prefix+6,'two_sides','sidecar','hotspot')])
        self.assertEqual([r['idx'] for r in rows if r['store']=='extra'], list(range(self.prefix, self.prefix+8)))
        same_key = [r for r in rows if r['key']=='synth/a/0/neg_blob']
        self.assertEqual(len(same_key), 2)
        self.assertNotEqual(same_key[0]['s61_sha256'], same_key[1]['s61_sha256'])
        self.assertEqual({r['id'] for r in rows}, {f"{r['store']}:{r['idx']}" for r in rows})

    def test_group_first_stratification_review_and_g04_donors(self):
        rows, _ = self.prepare()
        def splits(frames): return {r['split'] for r in rows if r['frame'] in frames}
        self.assertEqual(splits('g'), {'hold_g04'})
        self.assertEqual(splits('z'), {'train'})
        self.assertEqual(splits('ef'), {'review', 'quarantine'})
        self.assertEqual([r['id'] for r in rows if r['split']=='review'], [f'base:{self.review_idx}'])
        self.assertEqual(len({r['component'] for r in rows if r['frame'] in 'abc'}), 1)
        self.assertEqual(len(splits('abc')), 1)  # r=.8 a-b + hotspot track a-c, including synthetic donors
        for frames in ('ahi', 'djk'):  # 3 independent components in each G01 stratum
            self.assertCountEqual([next(iter(splits(f))) for f in frames], ['train','train','dev'])
        for field in ('frame','component','track'):
            fit = {r[field] for r in rows if r['split']=='train'} - {None}
            self.assertFalse(fit & {r[field] for r in rows if r['split']!='train'})

    def test_valid_one_two_swap_even_with_same_histogram_is_not_a_verified_sidecar(self):
        d = json.loads(self.side.read_bytes())
        for v in d['rows'].values(): v['n_sides'] = 3-v['n_sides']
        put_json(self.side,d)
        with self.assertRaisesRegex(ValueError, 'sidecar'): self.m.prepare(self.root)
        self.assertFalse(self.out.exists())

    def test_sidecar_key_coverage_value_and_manifest_checked_beyond_file_pin(self):
        initial = self.side.read_bytes()
        for case in ('key','missing','bool','foreign','manifest','count'):
            with self.subTest(case=case):
                d = json.loads(initial); key = str(self.review_idx)
                if case=='key': d['rows'][key]['key'] = 'synth/f/0/pos_V2'
                if case=='missing': del d['rows'][key]
                if case=='bool': d['rows'][key]['n_sides'] = True
                if case=='foreign': d['rows'][str(self.review_idx-1)] = d['rows'].pop(key)
                if case=='manifest': d['manifest_sha256'] = '0'*64
                if case=='count': d['checked_v2_pairs'] = 1
                put_json(self.side, d)
                with patch.object(self.m, 'SIDECAR_SHA', sha(self.side.read_bytes())):
                    with self.assertRaisesRegex(ValueError, 'sidecar'): self.m.prepare(self.root)

    def test_duplicate_draw_identity_rejected_even_at_another_idx(self):
        for name in ('merged2bii_s61','merged2bii_native'):
            self.change_manifest(name, self.prefix+6, frame=self.tables[name][self.prefix+4]['frame'])
        with self.assertRaisesRegex(ValueError, 'duplicate'): self.m.prepare(self.root)

    def test_extra_views_must_name_the_same_draw(self):
        self.change_manifest('merged2bii_native', self.prefix, frame='synthp_other')
        with self.assertRaisesRegex(ValueError, 'align|identity'): self.m.prepare(self.root)

    def test_shared_prefix_must_really_match_without_readmitting_it(self):
        for name in ('merged2bii_s61','merged2bii_native'):
            self.change_manifest(name, 0, frame='wrong')
        with self.assertRaisesRegex(ValueError, 'prefix'): self.m.prepare(self.root)

    def test_gt_synthetic_background_and_negative_semantics_are_enforced(self):
        for updates in (dict(key='synth/b/0/unknown'), dict(label='hotspot'),
                        dict(key='synth/a/1/neg_region'), dict(key='synth/a/8/neg_region')):
            with self.subTest(updates=updates):
                for name in ('merged2bii_s61','merged2bii_native'):
                    self.change_manifest(name,self.prefix, **(dict(key='synth/b/0/neg_region',label='solar_panel')|updates))
                with self.assertRaises(ValueError): self.m.prepare(self.root)

    def test_original_official_indices_and_hot_track_coverage_are_not_optional(self):
        p = self.gt/'b.json'; original = p.read_bytes()
        put_json(p, {'shapes': []})
        with self.assertRaisesRegex(ValueError, 'official GT index/label'): self.m.prepare(self.root)
        put_json(p, {'shapes': [{'label':'solar_panel'}, {'label':'solar_panel'}]})
        with self.assertRaisesRegex(ValueError, 'official original GT membership'): self.m.prepare(self.root)
        p.write_bytes(original)
        d = json.loads(self.tp.read_bytes()); del d['i|1']; put_json(self.tp, d)
        with self.assertRaisesRegex(ValueError, 'track coverage'): self.m.prepare(self.root)
        self.assertFalse(self.out.exists())

    def test_unregistered_manifest_wrong_npy_size_or_wrong_whole_base_fails(self):
        p = self.synth/'merged2f_native/manifest_IR.csv'; original = p.read_bytes(); p.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError, 'manifest.*SHA256'): self.m.prepare(self.root)
        p.write_bytes(original)
        p = self.synth/'merged2bii_native/crops_IR.npy'; original = p.read_bytes(); p.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, 'NPY size'): self.m.prepare(self.root)
        p.write_bytes(original)
        p = self.synth/'merged2f_s61/crops_IR.npy'; data = bytearray(p.read_bytes()); data[-1] ^= 1
        p.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'base s61 NPY SHA256'): self.m.prepare(self.root)
        self.assertFalse(self.out.exists())

    def test_cross_flight_reshoot_or_track_rejected(self):
        orig = self.rp.read_bytes(); put_json(self.rp, {'pairs':[dict(k1='b',k2='g',r=.8)]})
        with self.assertRaisesRegex(ValueError, 'cross.flight'): self.m.prepare(self.root)
        self.rp.write_bytes(orig)
        p = self.gt/'g.json'; put_json(p, {'shapes':[{'label':'hotspot'}]})
        d = json.loads(self.tp.read_bytes()); d['g|0'] = 'track0'; put_json(self.tp, d)
        with self.assertRaisesRegex(ValueError, 'cross.flight'): self.m.prepare(self.root)

    def test_prepare_never_overwrites_and_verify_never_recreates(self):
        with self.assertRaises(FileNotFoundError): self.m.verify(self.root)
        self.prepare(); r = self.out/'records.jsonl'; r.write_text('incomplete\n')
        with self.assertRaises(FileExistsError): self.m.prepare(self.root)
        with self.assertRaises(ValueError): self.m.verify(self.root)
        self.assertEqual(r.read_text(), 'incomplete\n')

    def test_coherent_self_signed_records_do_not_replace_source_truth(self):
        rows, receipt = self.prepare()
        p = self.out/'records.jsonl'; q = self.out/'receipt.json'
        raw = p.read_bytes(); self.assertIn(b'"one_side"', raw)
        new = raw.replace(b'"one_side"', b'"two_sides"', 1); p.write_bytes(new)
        q.write_bytes(q.read_bytes().replace(receipt['records_sha256'].encode(), sha(new).encode()))
        with self.assertRaises(ValueError): self.m.verify(self.root)

    def test_actual_pixels_are_rechecked_including_extra_native(self):
        self.prepare(); p = self.synth/'merged2bii_native/crops_IR.npy'
        with p.open('r+b') as f:
            f.seek(-20480, 2); old = f.read(1); f.seek(-1,1); f.write(bytes([old[0]^1]))
        with self.assertRaises(ValueError): self.m.verify(self.root)


if __name__ == '__main__':
    unittest.main()
