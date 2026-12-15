"""LoRA 資料選取：整群隔離、正式模型全異常保留、正常樣本上限。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from spkit.vlm_adapter_data import select_training_rows


def row(group, mod, number, positive=False):
    return {'group': group, 'mod': mod, 'key': f'train/{mod}/image/{group}_{number}.jpg', 'obj': '0',
            'label': ('crack' if mod == 'EO' else 'hotspot') if positive else 'solar_panel'}


class SelectionTests(unittest.TestCase):
    def test_holdout_excludes_both_modalities_before_sampling(self):
        rows=[row(g,m,i,i==0) for g in ('G01','G02','G04') for m in ('EO','IR') for i in range(8)]
        selected=select_training_rows(rows, {'G04'}, normal_per_group=2, seed=1)
        self.assertFalse(any(r['group']=='G04' for r in selected))
        positives=[r for r in selected if r['label']!='solar_panel']
        self.assertEqual(len(positives),4)
        for g in ('G01','G02'):
            for m in ('EO','IR'):
                self.assertEqual(sum(r['group']==g and r['mod']==m and r['label']=='solar_panel' for r in selected),2)

    def test_hard_negatives_are_only_selected_from_training_groups(self):
        rows=[row(g,'EO',i,i==0) for g in ('G01','G04') for i in range(10)]
        scores={(r['key'],int(r['obj'])): (1.0 if r['group']=='G04' else .9 if r['key'].endswith('_9.jpg') else .1) for r in rows}
        selected=select_training_rows(rows,{'G04'},normal_per_group=2,seed=7,scores=scores)
        self.assertIn('train/EO/image/G01_9.jpg',[r['key'] for r in selected])
        self.assertEqual(len(selected),3)

    def test_selection_is_stable_and_preserves_all_positives(self):
        rows=[row('G01','EO',i,i<4) for i in range(20)]
        a=select_training_rows(rows,set(),normal_per_group=4,seed=17)
        b=select_training_rows(list(reversed(rows)),set(),normal_per_group=4,seed=17)
        self.assertEqual(a,b)
        self.assertEqual(sum(r['label']=='crack' for r in a),4)
        self.assertEqual(len(a),8)

    def test_rejects_duplicate_rows_test_data_and_invalid_modality(self):
        r=row('G01','EO',0,True)
        with self.assertRaises(ValueError): select_training_rows([r,r],set())
        bad=dict(r,key='test/EO/image/test_001.jpg')
        with self.assertRaises(ValueError): select_training_rows([bad],set())
        bad=dict(r,label='hotspot')
        with self.assertRaises(ValueError): select_training_rows([bad],set())
        with self.assertRaises(ValueError): select_training_rows([r],set(),normal_per_group=0)


if __name__=='__main__': unittest.main(verbosity=2)
