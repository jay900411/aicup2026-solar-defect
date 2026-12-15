"""檢查官方標註題的圖片順序、標籤來源與禁止示範的範圍；不需 GPU。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from gray_label_packet import make_packet  # noqa: E402


def item(n):
    return (f'train/IR/image/train_{n:04d}.jpg', 0)


class TestLabelPacket(unittest.TestCase):
    target, hot, normal, another_held = map(item, [1, 2, 3, 4])
    split = {'train_0001': 2, 'train_0002': 1, 'train_0003': 1, 'train_0004': 2}

    def packet(self, mode, refs, labels=None, target=None):
        if labels is None:
            labels = {self.hot: 'hotspot', self.normal: 'solar_panel'}  # 不提供待判圖的標籤
        return make_packet(mode, self.target if target is None else target, refs, labels, self.split, 2)

    def test_direct_only_unlabeled_target(self):
        msg, ids = self.packet('direct', [], {})
        self.assertEqual(ids, [self.target]); self.assertEqual(msg[0]['role'], 'user')
        parts = msg[0]['content']; self.assertEqual(sum(x['type']=='image' for x in parts), 1)
        self.assertIn('官方', parts[-1]['text']); self.assertIn('熱點', parts[-1]['text'])
        self.assertNotIn('比較亮', str(msg)); self.assertNotIn('train_0001',str(msg))

    def test_both_orders_put_official_answer_after_right_image(self):
        direct, _ = self.packet('direct', [])
        for refs, names in [([self.hot,self.normal],['熱點','正常']),([self.normal,self.hot],['正常','熱點'])]:
            msg, ids = self.packet('examples',refs); parts=msg[0]['content']
            self.assertEqual(ids, refs+[self.target]); slots=[i for i,p in enumerate(parts) if p['type']=='image']
            self.assertEqual(len(slots),3)
            for i,name in zip(slots[:2],names): self.assertIn('標註為「'+name+'」',parts[i+1]['text'])
            self.assertEqual(parts[slots[-1]+1:], direct[0]['content'][-1:])

    def test_no_fallback_for_missing_or_one_sided_examples(self):
        for refs in ([],[self.hot],[self.normal],[self.hot,self.hot,self.normal]):
            with self.subTest(refs=refs), self.assertRaises(ValueError): self.packet('examples',refs)
        with self.assertRaises(ValueError): self.packet('direct',[self.hot,self.normal])

    def test_held_frame_same_query_frame_and_test_image_rejected(self):
        test=('test/IR/image/train_0002.jpg',0)
        same=(self.hot[0],1)
        labels={self.hot:'hotspot',self.normal:'solar_panel',self.another_held:'hotspot',test:'hotspot'}
        for target,ref in [(self.target,self.another_held),(same,self.hot),(self.target,test)]:
            with self.subTest(ref=ref), self.assertRaises(ValueError): self.packet('examples',[ref,self.normal],labels,target)

    def test_malformed_split_cannot_turn_held_data_into_a_reference(self):
        labels = {self.another_held: 'hotspot', self.normal: 'solar_panel'}
        for wrong in ('2', 0, None, True):
            split = {**self.split, 'train_0004': wrong}
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                make_packet('examples', self.target, [self.another_held, self.normal], labels, split, 2)

    def test_unrecognized_reference_or_official_label_rejected(self):
        for labels in ({self.hot:'hotspot'}, {self.hot:'bright_blob',self.normal:'solar_panel'}):
            with self.subTest(labels=labels), self.assertRaises(ValueError): self.packet('examples',[self.hot,self.normal],labels)


if __name__ == '__main__':
    unittest.main()
