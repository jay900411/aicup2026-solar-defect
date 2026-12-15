"""v6 合併契約測試，不需模型、資料集或 GPU。"""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spkit.text.reason_rules import ALL_CATS
from spkit.vlm_submission import build_candidate, finalize_candidate, load_json_strict, restore_raw_scores, select_topk_scores

SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]
EO = "test/EO/image/f1.jpg"
IR = "test/IR/image/f1.jpg"
SENT = {c: "S_" + c for c in ALL_CATS}


def probabilities(obj, cls, **cats):
    return {"obj": obj, "p_cls": cls,
            "p_cat": [cats.get(c, 0.0) for c in ALL_CATS]}


def fixture():
    eo = {EO: [{"points": SQ}, {"points": SQ}, {"points": SQ}]}
    ir = {IR: [{"points": SQ}]}
    ce = {EO: [probabilities(0, [.9, 0, .1], crack_surface=1.0),
               probabilities(1, [.1, 0, .9], crack_surface=1.0),
               probabilities(2, [.99, 0, .01], crack_surface=1.0)]}
    ci = {IR: [probabilities(0, [.9, .1, 0], hot_hidden_electrical=.6, hot_panel_broken=.4)]}
    base = {EO: [{"points": SQ, "label": "solar_panel"},
                 {"points": SQ, "label": "crack", "reason": "S_crack_surface"},
                 {"points": SQ, "label": "solar_panel"}],
            IR: [{"points": SQ, "label": "hotspot", "reason": "S_hot_panel_broken"}]}
    return dict(det_eo=eo, det_ir=ir, score_det=copy.deepcopy(eo), cls_eo=ce,
                cls_ir=ci, sentences=SENT, baseline=base,
                config={"thr_crack": .5, "thr_hotspot": .05, "rule_thr_hot": .5, "cat_mode": "rule"},
                scores={EO: [{"obj": 2, "p_det": .8}, {"obj": 0, "p_det": .9}, {"obj": 1, "p_det": .1}]})


class SelectionTests(unittest.TestCase):
    def test_top1_uses_object_ids_not_row_order(self):
        # 若以分數列的位置當 obj，或把所有達門檻者保留，會失敗。
        d = fixture()
        got = select_topk_scores(d['det_eo'], d['scores'], threshold=.05, top_k=1)
        self.assertEqual(got[EO], [{"obj": 0, "p_det": .9}, {"obj": 1, "p_det": 0.0}, {"obj": 2, "p_det": 0.0}])

    def test_threshold_is_inclusive_and_is_applied_per_image(self):
        d = {"a": [{"points": SQ}], "b": [{"points": SQ}], "c": []}
        s = {"a": [{"obj": 0, "p_det": .05}], "b": [{"obj": 0, "p_det": .049}]}
        self.assertEqual(select_topk_scores(d, s, .05, 1), {
            "a": [{"obj": 0, "p_det": .05}], "b": [{"obj": 0, "p_det": 0.0}], "c": []})

    def test_ties_use_smaller_object_id_without_mutating_inputs(self):
        d = fixture()
        d['scores'][EO] = [{"obj": i, "p_det": .7} for i in (2, 1, 0)]
        before = copy.deepcopy(d)
        p = select_topk_scores(d['det_eo'], d['scores'], .05, 1)
        self.assertEqual([r['obj'] for r in p[EO] if r['p_det'] > 0], [0])
        self.assertEqual(d, before)

    def test_rejects_missing_extra_duplicate_or_invalid_score(self):
        bad_sets = [[], [{"obj": 0, "p_det": .9}] * 3,
                    [{"obj": i, "p_det": .1} for i in (0, 1, 3)]]
        for val in (float('nan'), float('inf'), -.01, 1.01, '0.5', True):
            bad_sets.append([{"obj": i, "p_det": val if i == 1 else .1} for i in range(3)])
        for rows in bad_sets:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                select_topk_scores(fixture()['det_eo'], {EO: rows}, .05, 1)
        for bad_id in (True, 0.0, '0'):
            rows = [{"obj": bad_id, "p_det": .9}] + [{"obj": i, "p_det": .1} for i in (1, 2)]
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                select_topk_scores(fixture()['det_eo'], {EO: rows}, .05, 1)
        with self.assertRaises(ValueError):
            select_topk_scores(fixture()['det_eo'], {"unexpected": []}, .05, 1)

    def test_raw_scores_preserve_threshold_boundary_and_reject_mismatch(self):
        det = {'a': [{'points': SQ}]}
        encoded = {'a': [{'obj': 0, 'p_det': .05}]}
        original = restore_raw_scores(det, encoded, [.0499998])
        self.assertEqual(select_topk_scores(det, original, .05, 1)['a'][0]['p_det'], 0.0)
        for raw in ([], [.1], [float('nan')], [.05, .1]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                restore_raw_scores(det, encoded, raw)

    def test_rejects_invalid_policy(self):
        for t, k in ((0, 1), (-.1, 1), (float('nan'), 1), (1.1, 1), (.05, 0), (.05, True), (.05, 1.5)):
            with self.subTest(t=t, k=k), self.assertRaises(ValueError):
                select_topk_scores({}, {}, t, k)

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_literals(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'data.json'
            for text in ('{"x": [], "x": []}', '{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}'):
                p.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    load_json_strict(p)
            p.write_text('{"x": [0.5, 0, 1]}')
            self.assertEqual(load_json_strict(p), {"x": [.5, 0, 1]})


class AssemblyTests(unittest.TestCase):
    def test_union_keeps_cnn_crack_and_all_boxes_and_ir_labels(self):
        d = fixture()
        before = copy.deepcopy(d)
        sub, selected, report = build_candidate(**d, threshold=.05, top_k=1)
        self.assertEqual([o['label'] for o in sub[EO]], ['crack', 'crack', 'solar_panel'])
        self.assertEqual(sub[EO][0]['reason'], 'S_crack_surface')
        self.assertEqual(sub[IR], d['baseline'][IR])
        self.assertTrue(report['all_points_unchanged'])
        self.assertTrue(report['ir_labels_unchanged'])
        self.assertEqual(report['vlm_candidates'], 1)
        self.assertEqual(report['added_cracks'], 1)
        self.assertEqual(report['reason_changes'], {'EO': 0, 'IR': 0})
        self.assertEqual(d, before)
        self.assertEqual(len(selected[EO]), 3)

    def test_no_runner_up_when_vlm_winner_is_already_a_cnn_crack(self):
        d = fixture()
        d['scores'][EO] = [{'obj': 0, 'p_det': .8}, {'obj': 1, 'p_det': .9}, {'obj': 2, 'p_det': .7}]
        sub, _, report = build_candidate(**d)
        self.assertEqual(sub, d['baseline'])
        self.assertEqual(report['added_cracks'], 0)
        self.assertEqual(report['vlm_cnn_overlap'], 1)

    def test_new_crack_can_change_ir_reason_without_changing_ir_label(self):
        d = fixture()
        d['cls_eo'][EO][1]['p_cls'] = [.9, 0, .1]
        d['baseline'][EO][1] = {"points": SQ, "label": "solar_panel"}
        d['baseline'][IR][0]['reason'] = 'S_hot_hidden_electrical'
        sub, _, report = build_candidate(**d, threshold=.05, top_k=1)
        self.assertEqual(sub[IR][0]['label'], 'hotspot')
        self.assertEqual(sub[IR][0]['reason'], 'S_hot_panel_broken')
        self.assertEqual(report['reason_changes'], {'EO': 0, 'IR': 1})

    def test_rejects_reference_that_cannot_be_reproduced(self):
        d = fixture()
        d['baseline'][IR][0]['reason'] = 'unrelated'
        with self.assertRaisesRegex(ValueError, 'baseline'):
            build_candidate(**d)

    def test_rejects_changed_score_boxes(self):
        d = fixture()
        d['score_det'][EO][0]['points'] = [[1, 0], [10, 0], [10, 10], [1, 10]]
        with self.assertRaisesRegex(ValueError, 'geometry'):
            build_candidate(**d)

    def test_rejects_missing_classifier_rows_and_bad_vectors(self):
        for field in ('cls_eo', 'cls_ir'):
            d = fixture()
            d[field] = {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_candidate(**d)
        for vector in ('p_cls', 'p_cat'):
            d = fixture()
            d['cls_eo'][EO][0][vector] = [float('nan')]
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                build_candidate(**d)

    def test_rejects_unsupported_cached_pipeline_options(self):
        for field, value in (('base_sub', 'baseline.json'), ('relhot_ir', 'model.pkl'), ('diode_band_thr', 2.5)):
            d = fixture()
            d['config'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_candidate(**d)


class PublicationTests(unittest.TestCase):
    def test_failed_kit_never_publishes_submission(self):
        # 真正執行外部程式，以非零退出測試父程序是否擋住發布。
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            kit = root/'kit.py'
            kit.write_text("print('invalid submission'); raise SystemExit(1)")
            keys = root/'images.csv'
            keys.write_text('filename\n')
            out = root/'result'
            with self.assertRaises(RuntimeError):
                finalize_candidate({}, {}, {}, out, kit, keys)
            self.assertFalse((out/'submission.json').exists())
            self.assertFalse((out/'manifest.json').exists())
            self.assertIn('invalid submission', (out/'kit_check.log').read_text())

    def test_success_hashes_the_actual_file_and_refuses_overwrite(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            kit = root/'kit.py'
            kit.write_text("import sys; assert '--check' in sys.argv; assert '--test-images' in sys.argv; print('ok')")
            keys = root/'images.csv'
            keys.write_text('filename\n')
            out = root/'result'
            report = finalize_candidate({'frame': []}, {'frame': []}, {'source': 'fixture'}, out, kit, keys)
            data = (out/'submission.json').read_bytes()
            self.assertEqual(json.loads(data), {'frame': []})
            self.assertEqual(report['output']['md5'], hashlib.md5(data).hexdigest())
            self.assertEqual(report['kit_exit'], 0)
            self.assertEqual(report['status'], 'verified')
            self.assertEqual(load_json_strict(out/'manifest.json'), report)
            with self.assertRaises(FileExistsError):
                finalize_candidate({}, {}, {}, out, kit, keys)
            self.assertEqual((out/'submission.json').read_bytes(), data)

    def test_modified_source_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            kit = root/'kit.py'
            kit.write_text("print('ok')")
            keys = root/'images.csv'
            keys.write_text('filename\n')
            source = root/'input.json'
            source.write_text('{}')
            manifest = {'inputs': {'fixture': {'path': str(source), 'sha256': 'wrong'}}}
            with self.assertRaisesRegex(ValueError, 'source changed'):
                finalize_candidate({}, {}, manifest, root/'result', kit, keys)
            self.assertFalse((root/'result/submission.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
