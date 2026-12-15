"""多題訓練輸入必須保留每一份已擴增的待判圖，且示範不受分批、順序或標籤影響。"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import gray_label_packet as packet
from gray_label_refs import ReferenceBank


def k(f): return f'train/IR/image/{f}.jpg'


class TestLabelBatch(unittest.TestCase):
    split = {'a':1, 'b':3, 'q':2, 'q2':2}
    bank = ReferenceBank({g:{g:[((k(g),0),((k(g),1),(k(g),2)))]} for g in ('a','b')},
                         {(k(g),i):'hotspot' if i==0 else 'solar_panel' for g in ('a','b') for i in range(3)},
                         {'a':'A','b':'B','q':'Q','q2':'Q'})

    def call(self, mode, keys, images, **kwargs):
        return packet.make_batch(mode, keys, images, split=self.split, fold=2, seed=7,
                                 phase=kwargs.get('phase','train:0'), bank=kwargs.get('bank', self.bank if mode=='examples' else None),
                                 ref_image=lambda ref: ('render',ref))

    def test_rows_carry_their_own_augmented_query_and_reference_images(self):
        keys=[k('q')+'|0', k('q2')+'|7', k('q')+'|0']; images=[object(),object(),object()]
        msgs,flat,orders=self.call('examples',keys,images)
        self.assertEqual(len(msgs),3); self.assertEqual(len(flat),9)
        for i,(key,im) in enumerate(zip(keys,images)):
            fr,j=key.rsplit('|',1); self.assertEqual(orders[i][-1],(fr,int(j)))
            self.assertEqual(flat[3*i:3*i+2],[('render',r) for r in orders[i][:-1]])
            self.assertIs(flat[3*i+2],im)
            self.assertEqual(sum(p['type']=='image' for p in msgs[i][0]['content']),3)
        self.assertEqual(orders[0],orders[2]); self.assertIsNot(flat[2],flat[8])

    def test_eval_is_invariant_to_reordering_and_regrouping(self):
        keys=[k('q')+'|1', k('q2')+'|5']; imgs=['P','Q']; state=random.getstate()
        msgs,flat,orders=self.call('examples',keys,imgs,phase='held')
        rev=self.call('examples',keys[::-1],imgs[::-1],phase='held')
        self.assertEqual(rev[0][::-1],msgs); self.assertEqual(rev[2][::-1],orders)
        for i in range(2):
            one=self.call('examples',keys[i:i+1],imgs[i:i+1],phase='held')
            self.assertEqual((one[0][0],one[1],one[2][0]),(msgs[i],flat[3*i:3*i+3],orders[i]))
        self.assertEqual(random.getstate(),state)

    def test_direct_uses_only_supplied_query_images(self):
        keys=[k('q')+'|0',k('q')+'|1']; imgs=['flipped','not-flipped']
        msgs,flat,orders=self.call('direct',keys,imgs)
        self.assertEqual(flat,imgs);self.assertEqual(orders,[[(k('q'),0)],[(k('q'),1)]])
        self.assertTrue(all(len([x for x in msg[0]['content'] if x['type']=='image'])==1 for msg in msgs))

    def test_no_silent_zip_or_fallback(self):
        for mode,keys,imgs,bank in [('direct',[k('q')+'|0'],[],None),('examples',[k('q')+'|0'],['q'],None),('direct',[],[],None),('direct',[k('q')+'|0'],['q'],self.bank)]:
            with self.subTest(mode=mode),self.assertRaises(ValueError): self.call(mode,keys,imgs,bank=bank)


if __name__ == '__main__': unittest.main()
