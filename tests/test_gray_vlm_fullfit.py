"""全量入口的邊界與可重現性；不載模型、不讀競賽資料。"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / 'tools'
ENTRY = TOOLS / 'gray_vlm_fullfit.py'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / 'src'))
import gray_label_packet as old_packet
import gray_label_refs as old_refs
from spkit.vlm_hardneg import epoch_samples


def key(i):
    return f'train/IR/image/train_{i:04d}.jpg'


def panel(x, label):
    return {'label': label, 'points': [(x, 0), (x + 10, 0), (x + 10, 10), (x, 10)]}


def fixture():
    gt = {key(i): [panel(0, 'hotspot'), panel(12, 'solar_panel'), panel(40, 'solar_panel')]
          for i in (1, 2, 3)}
    gt[key(4)] = [panel(0, 'solar_panel')]
    groups = {Path(k).stem: 'G%02d' % i for i, k in enumerate(gt, 1)}
    ids = {f'train_{i:04d}|0': f'h{i}' for i in (1, 2, 3)}
    return gt, groups, ids


class FullFitCLI(unittest.TestCase):
    def cli(self, root, *args):
        return subprocess.run([sys.executable, '-I', '-B', str(ENTRY), *args], capture_output=True,
                              text=True, env={**os.environ, 'SP_ROOT': str(root)})

    def test_registered_example_cli_still_rejects_fold_zero_and_test_scoring(self):
        # The registered script imports CV/NumPy before parse_args. Only these import names
        # are supplied; an attempt to actually use them or reach model code cannot pass.
        source = ('import runpy,sys,types; sys.modules.update({n:types.ModuleType(n) for n in ("cv2","numpy")}); '
                  'sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")')
        with tempfile.TemporaryDirectory() as tmp:
            for flags in [('--fold', '0'), ('--fold', '1', '--test-gray')]:
                result = subprocess.run([sys.executable, '-I', '-B', '-c', source, str(TOOLS/'vlm_train_ir_gray.py'),
                                         '--question', 'examples', '--split-json', 'absent', '--code', 'absent', *flags],
                                        env={**os.environ, 'SP_ROOT': tmp}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('只使用官方訓練資料四折，不讀測試灰階', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_exposes_full_fit_fresh_replay_and_separate_readonly_cpu_check(self):
        result = self.cli('.', '--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('{fit,replay,check-inputs}', result.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.cli(tmp, 'check-inputs', '--run', 'v1')
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('unrecognized arguments', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        for flag in ('--test-gray', '--fold', '--max-steps', '--eval-limit', '--epochs', '--adapter', '--out'):
            with self.subTest(flag=flag):
                result = self.cli('.', 'fit', '--run', 'v1', flag, '0')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('unrecognized arguments', result.stderr)

    def test_partial_or_short_receipt_is_rejected_before_reading_training_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / 'runs/research_20261203/gray_vlm_fullfit/v1'; run.mkdir(parents=True)
            for doc in [{}, {'format': 'gray-vlm-examples-fullfit-v1', 'optimizer_steps': 6}]:
                (run/'fit.json').write_text(json.dumps(doc))
                res = self.cli(root, 'replay', '--run', 'v1')
                self.assertNotEqual(res.returncode, 0); self.assertIn('incomplete fit receipt', res.stderr)
                self.assertNotIn('bundle.json', res.stderr); self.assertFalse((run/'replay.json').exists())

    def test_existing_directory_missing_receipt_and_unsafe_paths_stop_before_ml_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / 'runs/research_20261203/gray_vlm_fullfit/v1'
            run.mkdir(parents=True); sentinel = run / 'untouched'; sentinel.write_bytes(b'original')
            for args, why in [(('fit', '--run', 'v1'), 'already exists'),
                              (('replay', '--run', 'v1'), 'fit.json'),
                              (('fit', '--run', '../vlm_gray_labels/study_v1'), 'run name'),
                              (('fit', '--run', r'..\submit\v39a'), 'run name')]:
                with self.subTest(args=args):
                    res = self.cli(root, *args); self.assertNotEqual(res.returncode, 0)
                    self.assertIn(why, res.stderr); self.assertNotIn('ModuleNotFoundError', res.stderr)
            self.assertEqual([p.name for p in run.iterdir()], ['untouched'])
            self.assertEqual(sentinel.read_bytes(), b'original')


class FullFitContract(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gray_vlm_fullfit_core'),
                             'missing full-fit contract (must be usable without GPU packages)')
        import gray_vlm_fullfit_core
        self.c = gray_vlm_fullfit_core

    def test_snapshot_is_the_registered_three_sources_and_rejects_modified_bytes(self):
        manifest = {n: hashlib.sha256((TOOLS / n).read_bytes()).hexdigest()
                    for n in ('vlm_train_ir_gray.py', 'gray_label_packet.py', 'gray_label_refs.py')}
        self.assertEqual(hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                         'fceb19e19a4e6243f10e58d96fa8bfda7a8bcb8604a5b4ad0b9e4e78ff9e1ef7')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); release = root / 'code_releases/graylabels-fceb19e19a4e'; release.mkdir(parents=True)
            for n in manifest: (release / n).write_bytes((TOOLS / n).read_bytes())
            (release / 'bundle.json').write_bytes(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode())
            self.assertEqual(set(self.c.verified_snapshot(root)), set(manifest))
            (release / 'gray_label_packet.py').write_bytes((release / 'gray_label_refs.py').read_bytes())
            with self.assertRaises(ValueError): self.c.verified_snapshot(root)

    def test_training_image_and_label_sets_match_csv_before_reading_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); base = root / 'data/train/9_16_train_set/train/IR'; groups = {'train_0001': 'G01'}
            for folder, ext in [('image', '.jpg'), ('label', '.json')]:
                (base / folder).mkdir(parents=True); (base / folder / ('train_0001' + ext)).write_bytes(b'x')
            checks = self.c.frame_inventory(root, groups)
            self.assertEqual(set(checks), {'image', 'label'})
            (base / 'image/train_0001.jpg').rename(base / 'image/test_0001.jpg')
            with self.assertRaises(ValueError): self.c.frame_inventory(root, groups)
            (base / 'image/train_0001.jpg').symlink_to(base / 'image/test_0001.jpg'); (base / 'image/test_0001.jpg').rename(root / 'other.jpg')
            with self.assertRaises(ValueError): self.c.frame_inventory(root, groups)
            (base / 'image/train_0001.jpg').unlink(); (base / 'image/train_0001.jpg').symlink_to(root / 'other.jpg')
            with self.assertRaises(ValueError): self.c.frame_inventory(root, groups)
            with self.assertRaises(ValueError): self.c.frame_inventory(root, {'../other': 'G01'})

    def test_full_reference_bank_and_packet_match_registered_policy_without_a_fold(self):
        gt, groups, entities = fixture(); items = self.c.collect_items(gt, groups)
        bank = self.c.build_bank(gt, groups, entities, old_refs)
        split = {'train_0001': 1, 'train_0002': 1, 'train_0003': 2, 'train_0004': 3}
        old = old_refs.build_bank({k: v for k, v in gt.items() if k != key(4)}, groups, split, entities, 3)
        self.assertEqual(bank.pools, old.pools)
        # Two flights from the same historical fold remain eligible for one another in full fit.
        self.assertEqual({r[0] for s in range(60) for r in bank.draw('train_0001', random.Random(s))}, {key(2), key(3)})
        refs = [(key(2), 0), (key(2), 2)]; target = (key(4), 0)
        for pair in (refs, refs[::-1]):
            self.assertEqual(self.c.make_packet(target, pair, bank, items, old_packet),
                             old_packet.make_packet('examples', target, pair, old.labels, split, 3))
        keys = [key(1) + '|0', key(4) + '|0']; images = ['flipped', 'plain']
        def batch(keys, images):
            return self.c.make_batch(keys, images, 'train:0', bank, items, old_packet, lambda r: ('ref', r))
        msgs, flat, order = batch(keys, images)
        for i in (0, 1):
            self.assertEqual(flat[i * 3:i * 3 + 3], [('ref', r) for r in order[i][:-1]] + [images[i]])
            self.assertEqual(batch(keys[i:i + 1], images[i:i + 1]), ([msgs[i]], flat[i * 3:i * 3 + 3], [order[i]]))
        for bad in [(('test/IR/image/train_0004.jpg', 0), refs), ((key(4), 999), refs),
                    (target, [(key(2), 0), (key(3), 2)]), (target, [(key(2), 0), (key(2), 1)]),
                    ((key(2), 1), refs), (target, [refs[0], refs[0]]), (target, [(key(2), False), (key(2), 2)])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.c.make_packet(*bad, bank, items, old_packet)
        with self.assertRaises(ValueError): batch(keys, ['only one'])

    def test_reject_relabelled_test_frame_missing_entity_and_cross_flight_track(self):
        gt, groups, entities = fixture()
        gt['test/IR/image/train_0004.jpg'] = gt.pop(key(4))
        with self.assertRaises(ValueError): self.c.collect_items(gt, groups)
        gt, groups, entities = fixture(); entities['train_0002|0'] = entities['train_0001|0']
        with self.assertRaises(ValueError): self.c.build_bank(gt, groups, entities, old_refs)
        del entities['train_0002|0']
        with self.assertRaises(ValueError): self.c.build_bank(gt, groups, entities, old_refs)

    def test_full_schedule_membership_tail_updates_and_no_short_fit(self):
        groups = {f'train_{i:04d}': f'G{i % 12 + 1:02d}' for i in range(1046)}
        items = {f'{key(i % 1046)}|{i // 1046}': int(i < 444) for i in range(26701)}
        self.c.require_full(items, groups)
        with self.assertRaises(ValueError): self.c.require_full(dict(list(items.items())[1:]), groups)
        epochs = self.c.make_schedule(items, epoch_samples)
        self.assertEqual(len(epochs), 3); signatures = []
        for ep, batches in enumerate(epochs):
            got = self.c.epoch_receipt(ep, batches, items, updates=195)
            self.assertEqual([got[k] for k in ('hot', 'normal', 'microbatches', 'updates')], [444, 2664, 777, 195])
            signatures.append(got['target_sha256'])
        self.assertEqual(len(set(signatures)), 3)
        self.assertEqual(epochs, self.c.make_schedule(items, epoch_samples))
        rows = copy.deepcopy(epochs[0]); rows[0][0] = rows[0][1]
        for mbs, updates in [(epochs[0][:-1], 195), (epochs[0], 194), (rows, 195)]:
            with self.subTest(updates=updates), self.assertRaises(ValueError): self.c.epoch_receipt(0, mbs, items, updates)

    def test_epoch_accounting_uses_emitted_query_and_reference_order(self):
        gt, groups, ids = fixture(); items = self.c.collect_items(gt, groups); bank = self.c.build_bank(gt, groups, ids, old_refs)
        self.assertTrue(hasattr(self.c, 'observed_rows'), 'actual optimizer inputs are not yet audited')
        rows = [(key(1)+'|0', 1, 1., True), (key(4)+'|0', 0, 1., False)]
        req = [(r[0], r[3]) for r in rows]; labels = [1, 0]; weights = [1., 1.]
        _, _, orders = self.c.make_batch([k for k, _ in req], [1, 2], 'train:0', bank, items, old_packet, lambda x: x)
        self.assertEqual(self.c.observed_rows(req, orders, labels, weights), rows)
        planned = self.c.planned_layout(0, [rows], bank)
        self.assertEqual(planned, hashlib.sha256(json.dumps(orders, separators=(',', ':')).encode()+b'\n').hexdigest())
        changed = [[*orders[0][:2][::-1], orders[0][-1]], orders[1]]
        self.assertNotEqual(planned, hashlib.sha256(json.dumps(changed, separators=(',', ':')).encode()+b'\n').hexdigest())
        with self.assertRaises(ValueError): self.c.observed_rows(req, orders[::-1], labels, weights)
        with self.assertRaises(ValueError): self.c.observed_rows(req, orders[:1], labels, weights)

    def test_replay_checks_identity_and_records_cross_process_logit_gap(self):
        snap = {'keys': [key(i) + '|0' for i in (1, 2, 3, 4)], 'orders': [[i, i + 1, i + 2] for i in range(4)],
                'inputs_sha256': '9' * 64, 'active': [[2., 1.], [1., 3.], [0., -1.], [3., 1.]],
                'bare': [[0., 1.], [1., 3.], [0., -1.], [3., 1.]]}
        self.assertEqual(self.c.check_replay(snap, copy.deepcopy(snap)), {'active': 0., 'bare': 0.})
        # 同權重、同輸入在另一個 GPU 程序的微小浮點差：記錄，不中止。
        gap = self.c.check_replay(snap, {**snap, 'active': [[2.0001, 1.], *snap['active'][1:]]})
        self.assertAlmostEqual(gap['active'], 1e-4); self.assertEqual(gap['bare'], 0.)
        for key_, bad in [('keys', snap['keys'][::-1]), ('orders', snap['orders'][::-1]), ('inputs_sha256', '8' * 64),
                          ('active', snap['bare']), ('bare', [[0., 1.]]), ('active', [[float('nan'), 0.]] * 4)]:
            with self.subTest(field=key_), self.assertRaises(ValueError): self.c.check_replay(snap, {**snap, key_: bad})
        blind = {**snap, 'active': snap['bare']}
        with self.assertRaises(ValueError): self.c.check_replay(blind, blind)

    def test_no_acceptance_for_decay_only_wrong_base_or_incomplete_updates(self):
        self.assertIsNotNone(importlib.util.find_spec('gray_vlm_fullfit'), 'missing fit and checkpoint validation')
        import gray_vlm_fullfit as driver
        initial = {kind: {'tensors': 2, 'params': 16, 'sha256': '1' * 64} for kind in ('vision_A', 'vision_B', 'language_A', 'language_B')}
        trained = {name: {**v, 'sha256': '2' * 64} for name, v in initial.items()}
        driver.check_updates(initial, trained, [195, 195, 195])
        for after, steps in [({**trained, 'vision_B': initial['vision_B']}, [195] * 3),
                             ({**trained, 'language_B': initial['language_B']}, [195] * 3),
                             (trained, [194, 195, 196])]:
            with self.assertRaises(ValueError): driver.check_updates(initial, after, steps)
        cfg = {'base_model_name_or_path': 'Qwen/Qwen3-VL-8B-Instruct', 'revision': '123', 'target_modules': 'exact-regex',
               'peft_type': 'LORA', 'inference_mode': True, 'bias': 'none', 'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05}
        driver.check_config(cfg, cfg['base_model_name_or_path'], '123', 'exact-regex')
        for field, bad in [('base_model_name_or_path', 'another'), ('revision', 'main'), ('r', 4),
                           ('target_modules', 'q_proj'), ('bias', 'all'), ('modules_to_save', ['lm_head'])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                driver.check_config({**cfg, field: bad}, cfg['base_model_name_or_path'], '123', 'exact-regex')

    def test_pure_input_check_cannot_load_model_weights(self):
        import gray_vlm_fullfit as driver
        rt = object.__new__(driver.Inputs); rt.inputs_only = True
        with self.assertRaisesRegex(ValueError, 'input-only'):
            rt.base()

    def test_adapter_package_allows_only_peft_weights_config_and_optional_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); (d / 'adapter_model.safetensors').write_bytes(b'weight bytes for file checks only')
            (d / 'adapter_config.json').write_text('{}'); (d / 'README.md').write_text('card')
            files = self.c.adapter_files(d); self.assertIn('adapter_model.safetensors', files)
            (d / 'adapter_model.safetensors').write_bytes(b'changed bytes')
            self.assertNotEqual(files, self.c.adapter_files(d))
            (d / 'model.safetensors').touch()
            with self.assertRaises(ValueError): self.c.adapter_files(d)
            (d / 'model.safetensors').unlink(); (d / 'adapter_model.safetensors').unlink()
            with self.assertRaises(ValueError): self.c.adapter_files(d)


if __name__ == '__main__': unittest.main()
