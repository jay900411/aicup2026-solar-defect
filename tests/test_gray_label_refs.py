"""官方示範須與題目分離，且不能讓一個熱點搭得上的正常數量決定抽中率。"""
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from gray_label_packet import make_packet
from gray_label_refs import build_bank


def key(fr): return f'train/IR/image/{fr}.jpg'

def panel(x, label):
    return {'label': label, 'points': [(x, 10), (x+10, 10), (x+10, 20), (x, 20)]}


class TestGrayReferences(unittest.TestCase):
    def setUp(self):
        self.split = {'a': 1, 'a2': 1, 'a3': 1, 'b': 3, 'q': 2}
        self.groups = {'a': 'A', 'a2': 'A', 'a3': 'A', 'b': 'B', 'q': 'Q'}
        self.gt = {key('a'): [panel(0, 'hotspot'), panel(12, 'solar_panel'), panel(40, 'solar_panel')],
                   key('a2'): [panel(0, 'hotspot'), panel(40, 'solar_panel')],
                   key('a3'): [panel(0, 'hotspot'), panel(40, 'solar_panel')],
                   key('b'): [panel(0, 'hotspot')] + [panel(40+20*i, 'solar_panel') for i in range(20)]}
        self.ids = {'a|0':'e1','a2|0':'e1','a3|0':'e2','b|0':'e3'}

    def bank(self):
        return build_bank(self.gt, self.groups, self.split, self.ids, 2)

    def test_excludes_query_flight_for_train_and_held_labels_never_required(self):
        bank = self.bank(); rng = random.Random(5)
        for fr in self.split:
            for _ in range(10):
                refs = bank.draw(fr, rng)
                self.assertEqual(refs[0][0],refs[1][0]); rf = Path(refs[0][0]).stem
                self.assertNotEqual(self.groups[fr],self.groups[rf]); self.assertNotEqual(self.split[rf],2)
                self.assertEqual({bank.labels[r] for r in refs},{'hotspot','solar_panel'})
                _, order = make_packet('examples',(key(fr),0),refs,bank.labels,self.split,2)
                self.assertEqual(order[-1],(key(fr),0))

    def test_crop_context_excludes_near_normal_and_other_hot_in_background(self):
        self.gt[key('a')] += [panel(100,'hotspot'),panel(112,'solar_panel')]; self.ids['a|3']='e4'
        b=self.bank(); by_hot={h:ns for group in b.pools.values() for ent in group.values() for h,ns in ent}
        self.assertEqual(by_hot[(key('a'),0)],((key('a'),2),))
        self.assertEqual(by_hot[(key('a'),3)],((key('a'),2),))

    def test_flights_and_entity_ids_not_weighted_by_number_of_pairs_or_views(self):
        b=self.bank(); rng=random.Random(19); count=Counter(); placements=Counter()
        for _ in range(8000):
            refs=b.draw('q',rng); h=next(r for r in refs if b.labels[r]=='hotspot'); fr=Path(h[0]).stem
            count[self.ids[f'{fr}|{h[1]}']]+=1; placements[refs.index(h)]+=1
        for entity,want in [('e1',.25),('e2',.25),('e3',.50)]: self.assertAlmostEqual(count[entity]/8000,want,delta=.025)
        self.assertAlmostEqual(placements[0]/8000,.5,delta=.025)
        self.assertEqual(b.draw('q',random.Random(4)),b.draw('q',random.Random(4)))

    def test_extra_held_frame_missing_training_frame_and_missing_entity_rejected(self):
        self.gt[key('q')]=self.gt[key('a')]
        with self.assertRaises(ValueError): self.bank()
        del self.gt[key('q')]; old=self.gt.pop(key('a2'))
        with self.assertRaises(ValueError): self.bank()
        self.gt[key('a2')]=old; del self.ids['b|0']
        with self.assertRaises(ValueError): self.bank()

    def test_same_registered_entity_in_different_flights_and_no_partner_rejected(self):
        self.ids['b|0']='e1'
        with self.assertRaises(ValueError): self.bank()
        self.ids['b|0']='e3'; self.gt[key('b')]=[panel(0,'hotspot'),panel(12,'solar_panel')]
        with self.assertRaises(ValueError): self.bank()

    def test_unknown_query_or_single_source_never_silently_falls_back(self):
        with self.assertRaises(ValueError): self.bank().draw('not-in-split',random.Random(0))
        self.gt[key('b')]=[panel(40,'solar_panel')]
        with self.assertRaises(ValueError): self.bank()


if __name__ == '__main__':
    unittest.main()
