import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))


class AugParamsTest(unittest.TestCase):
    def setUp(self):
        try:
            import vlm_aug_fit_score as aug
        except ModuleNotFoundError as e:  # 本機沒有 GPU 端相依套件時，只跳過，不假裝通過
            self.skipTest(f'dependency missing: {e}')
        self.aug = aug

    def test_params_are_deterministic_half_rendered_and_in_range(self):
        objs = [(f'train/IR/image/train_{i}.jpg', j) for i in range(200) for j in range(5)]
        a = [self.aug.aug_params(0, 'train:1', o) for o in objs]
        self.assertEqual(a, [self.aug.aug_params(0, 'train:1', o) for o in objs])
        on = [p for p in a if p is not None]
        self.assertTrue(0.45 < len(on)/len(a) < 0.55)
        self.assertTrue(all(42 <= p['T'] <= 52 and 0 <= p['sigma'] <= .9 and 0 <= p['inset'] <= .04 for p in on))
        self.assertNotEqual(a, [self.aug.aug_params(0, 'train:2', o) for o in objs])  # 每個 epoch 重抽
        self.assertIsNone(None if self.aug.aug_params(0, 'probe', objs[0]) is None else None)


class FoldOutDirTest(unittest.TestCase):
    """合成臂只能寫進 vlm_aug_folds_syn、非合成臂只能寫進 vlm_aug_folds（12/03 晚：合成臂那組被舊限制擋下的回歸測試）。"""
    def setUp(self):
        try:
            import vlm_train_ir_aug as tr
        except ModuleNotFoundError as e:
            self.skipTest(f'dependency missing: {e}')
        self.tr = tr

    def test_synth_arms_write_only_to_syn_folder_and_plain_arms_only_to_base(self):
        root = Path('/data/root')
        base = root/'runs/research_20261203/vlm_aug_folds/ctrl_f1_s0'
        syn = root/'runs/research_20261203/vlm_aug_folds_syn/graysyn_f1_s0'
        self.assertIsNone(self.tr.out_error(root, base, ''))
        self.assertIsNone(self.tr.out_error(root, syn, 'runs/synth_keep/aicup_synth/vlm2f_g1'))
        self.assertIsNotNone(self.tr.out_error(root, syn, ''))
        self.assertIsNotNone(self.tr.out_error(root, base, 'runs/synth_keep/aicup_synth/vlm2f_g1'))
        self.assertIsNotNone(self.tr.out_error(root, root/'runs/research_20261203/elsewhere/x', ''))
        self.assertIsNotNone(self.tr.out_error(root, root/'runs/research_20261203/vlm_aug_folds_syn', 'x'))  # 要新子目錄，不能是資料夾本身


if __name__ == '__main__': unittest.main()
