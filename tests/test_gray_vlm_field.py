"""場測的輸入、分數與輸出邊界；以下小例都不是比賽預測。"""
import copy
import importlib.util
import math
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0, str(TOOLS))
import gray_label_packet as packet
import gray_label_refs as refs
import gray_vlm_fullfit_core as c


def key(mod, i):
    return f'test/{mod}/image/test_{i:03d}.jpg'


def box(x):
    return [[x, 0], [x+4, 0], [x+4, 7], [x, 7]]


def item(label, x):
    o = {'label': label, 'points': box(x)}
    if label != 'solar_panel': o['reason'] = '原有的成因'
    return o


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gray_vlm_field'), '尚無全量場測入口')
        import gray_vlm_field as field
        self.f = field
        self.ir, self.col, self.empty = [key('IR', i) for i in (1, 2, 3)]
        self.base = {self.ir: [item('hotspot', 0), item('solar_panel', 10), item('hotspot', 20)],
                     self.col: [item('hotspot', 0)], self.empty: []}
        self.base.update({key('EO', i): [item('crack' if i == 1 else 'solar_panel', 0)] for i in (1, 2, 3)})
        self.geo = field.geometry(self.base)
        self.inv = {k: {'gray': k != self.col, 'image_sha256': 'a'*64,
                        'geometry_sha256': c.sha(c.canonical(q)), 'count': len(q)} for k, q in self.geo.items()}
        self.rows = {self.ir: [{'obj': i, 'points_sha256': c.sha(c.canonical(q)), 'yes': y, 'no': n}
                               for i, (q, (y, n)) in enumerate(zip(self.geo[self.ir], [(1., 1.), (2., 1.), (-1., -2.)]))], self.empty: []}

    def test_geometry_has_no_class_or_reason_and_scores_choose_by_raw_answer(self):
        base = copy.deepcopy(self.base); base[self.ir][0] = item('solar_panel', 0)
        self.assertEqual(self.f.geometry(base), self.geo)
        self.assertEqual(self.f.decisions(self.geo, self.inv, self.rows),
                         {(self.ir, 0): False, (self.ir, 1): True, (self.ir, 2): True})
        self.rows[self.ir][0]['yes'] = math.nextafter(1., 2.)
        self.assertTrue(self.f.decisions(self.geo, self.inv, self.rows)[self.ir, 0])

    def test_all_gray_frames_and_objects_exactly_once_including_empty(self):
        for what in ('duplicate', 'wrong_id', 'wrong_box', 'nonfinite', 'bool', 'missing', 'extra_color', 'no_empty', 'wrong_inventory'):
            with self.subTest(what=what):
                scores = copy.deepcopy(self.rows); inv = copy.deepcopy(self.inv); rows = scores[self.ir]
                if what == 'duplicate': rows[1]['obj'] = 0
                if what == 'wrong_id': rows[1]['obj'] = 20
                if what == 'wrong_box': rows[1]['points_sha256'] = rows[0]['points_sha256']
                if what == 'nonfinite': rows[1]['no'] = math.nan
                if what == 'bool': rows[1]['yes'] = True
                if what == 'missing': rows.pop()
                if what == 'extra_color': scores[self.col] = []
                if what == 'no_empty': del scores[self.empty]
                if what == 'wrong_inventory': inv[self.col] = inv.pop(self.empty)
                with self.assertRaises(ValueError): self.f.decisions(self.geo, inv, scores)

    def test_unknown_query_has_only_official_refs_no_fake_fold_or_truth(self):
        g = {}; labels = {}; pools = {}
        for i in (1, 2):
            k = f'train/IR/image/train_{i:04d}.jpg'; group = f'G{i:02d}'
            g[Path(k).stem] = group; h, n = (k, 0), (k, 1)
            labels.update({h: 'hotspot', n: 'solar_panel'}); pools[group] = {str(i): [(h, (n,))]}
        bank = refs.ReferenceBank(pools, labels, g)
        msg, ids = self.f.question(self.ir, 0, bank, packet)
        self.assertEqual(ids[-1], (self.ir, 0)); self.assertEqual({labels[r] for r in ids[:-1]}, {'hotspot', 'solar_panel'})
        self.assertEqual(ids[0][0], ids[1][0]); self.assertNotIn('test_001', bank.groups)
        bits = msg[0]['content']; self.assertEqual([x['type'] for x in bits], ['image','text','image','text','text','image','text'])
        for r, j in zip(ids[:2], (1, 3)):
            self.assertEqual(bits[j]['text'], f'上圖是訓練範例，綠框內模組的官方標註為「{packet.CLASS_NAME[labels[r]]}」。')
        self.assertEqual(bits[-1]['text'], packet.QUESTION)
        self.f.question(self.ir, 1, bank, packet)
        self.assertEqual(self.f.question(self.ir, 0, bank, packet), (msg, ids))
        for k, i in [('train/IR/image/train_0001.jpg', 0), (key('EO', 1), 0), (self.ir, True), (self.ir, -1)]:
            with self.assertRaises(ValueError): self.f.question(k, i, bank, packet)

    def test_compose_only_true_delta_and_independently_reject_other_changes(self):
        decisions = self.f.decisions(self.geo, self.inv, self.rows); reasons = {(self.ir, 1): '分類器選的新成因'}
        before = copy.deepcopy(self.base); candidate, stats = self.f.compose(self.base, decisions, reasons)
        self.assertEqual(self.base, before); self.assertEqual((stats['added'], stats['removed'], stats['retained_hot']), (1, 1, 1))
        self.assertEqual(candidate[self.ir][0], item('solar_panel', 0)); self.assertEqual(candidate[self.ir][1]['reason'], reasons[self.ir, 1]); self.assertEqual(candidate[self.ir][2], self.base[self.ir][2])
        self.assertEqual(candidate[self.col], self.base[self.col]); self.assertEqual(candidate[key('EO', 1)], self.base[key('EO', 1)])
        for bad in ({}, {**reasons, (self.col, 0): '其他'}, {(self.ir, 1): ' '}):
            with self.assertRaises(ValueError): self.f.compose(self.base, decisions, bad)
        for k, field in ((self.col, 'reason'), (key('EO', 1), 'points'), (self.ir, 'points')):
            changed = copy.deepcopy(candidate); changed[k][0][field] = '壞掉的輸出'
            with self.assertRaises(ValueError): self.f.audit(self.base, changed, decisions, reasons)

    def test_add_only_keeps_every_existing_hotspot_even_when_model_says_no(self):
        import gray_vlm_add_only as add
        decisions = self.f.decisions(self.geo, self.inv, self.rows)  # obj0 舊熱點→否、obj1 正常→是、obj2 熱點→是
        forced, added, extra = add.add_only(self.base, decisions)
        self.assertEqual(added, {(self.ir, 1)}); self.assertEqual(extra, {'model_yes_on_v39a_hot': 1, 'model_no_on_v39a_hot': 1})
        reasons = {(self.ir, 1): '分類器選的新成因'}
        candidate, stats = self.f.compose(self.base, forced, reasons)
        self.assertEqual((stats['added'], stats['removed']), (1, 0))
        add.strict_audit(self.base, candidate, added, reasons)
        self.assertEqual(candidate[self.ir][0], self.base[self.ir][0]); self.assertEqual(candidate[self.ir][2], self.base[self.ir][2])
        for k, i, field_, value in ((self.ir, 0, 'label', 'solar_panel'), (key('EO', 1), 0, 'reason', '改過'), (self.col, 0, 'points', [[0, 0], [1, 1]])):
            bad = copy.deepcopy(candidate); bad[k][i][field_] = value
            with self.subTest(k=k, field=field_), self.assertRaises(ValueError): add.strict_audit(self.base, bad, added, reasons)
        none_yes = {pos: False for pos in decisions}
        self.assertEqual(add.add_only(self.base, none_yes)[1], set())
        with self.assertRaises(ValueError): add.strict_audit(self.base, copy.deepcopy(self.base), set(), {})

    def test_add_only_reads_only_scores_signed_by_the_receipt(self):
        import json, tempfile
        import gray_vlm_add_only as add
        with tempfile.TemporaryDirectory() as t:
            out = Path(t).resolve(); scope = b'{"inventory":{}}'; (out/'scope.json').write_bytes(scope)
            scores = json.dumps({'scope_sha256': c.sha(scope), 'scores': {}}).encode(); (out/'scores.json').write_bytes(scores)
            (out/'score-receipt.json').write_text(json.dumps({'scope_sha256': c.sha(scope), 'scores_sha256': c.sha(scores), 'rows': 0}))
            self.assertEqual(add.signed_scores(out)[1], {'inventory': {}})
            (out/'scores.json').write_bytes(scores.replace(b'{}', b'{"x":[]}', 1))
            with self.assertRaises(ValueError): add.signed_scores(out)

    def test_colour_version_scores_only_pseudocolour_frames_and_pins_v49b(self):
        import gray_vlm_field_color as col
        inv = {k: {'colored': k == self.col, 'image_sha256': 'a'*64, 'geometry_sha256': c.sha(c.canonical(q)), 'count': len(q)}
               for k, q in self.geo.items()}
        rows = {self.col: [{'obj': 0, 'points_sha256': c.sha(c.canonical(self.geo[self.col][0])), 'yes': 1., 'no': 0.}]}
        self.assertEqual(col.decisions(self.geo, inv, rows), {(self.col, 0): True})
        with self.assertRaises(ValueError): col.decisions(self.geo, inv, self.rows)  # 灰階影格的分數不收
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'x.json'; p.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'v49b'): col.baseline(Path(t), p)

    def test_cnn_restore_does_not_request_pretrained_downloads(self):
        # 本機沒有 torch；在 timm 工廠的邊界截取真 Net 建構子的呼叫，不模擬任何預測。
        import ast
        from types import SimpleNamespace
        from unittest.mock import patch
        class StopAtFactory(Exception): pass
        seen = []
        def create(arch, *, pretrained, **kwargs):
            seen.append(pretrained); raise StopAtFactory
        node = next(n for n in ast.parse((TOOLS.parent/'src/spkit/train_cls.py').read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'Net')
        scope = {'nn': SimpleNamespace(Module=object)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'test-Net', 'exec'), scope)
        with patch.dict(sys.modules, timm=SimpleNamespace(create_model=create)):
            with self.assertRaises(StopAtFactory): scope['Net']('example', 1)
            with self.assertRaises(StopAtFactory): scope['Net']('example', 1, pretrained=False)
        self.assertEqual(seen, [True, False])

    def test_missing_replay_never_creates_it_to_qualify_field_scoring(self):
        import os, subprocess
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            out = Path(tmp); (out/'fit.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'replay'): self.f.checkpoint(out)
            self.assertFalse((out/'replay.json').exists())
            for mode in ('score', 'build'):
                res = subprocess.run([sys.executable, '-I', '-B', str(TOOLS/'gray_vlm_field.py'), mode,
                                      '--base', str(out/'must-not-open'), '--run', 'v1'], capture_output=True, text=True,
                                     env={**os.environ, 'SP_ROOT': tmp})
                self.assertNotEqual(res.returncode, 0)
                self.assertIn('independent replay receipt required', res.stderr)
                self.assertFalse((out/'runs').exists())


if __name__ == '__main__': unittest.main()
