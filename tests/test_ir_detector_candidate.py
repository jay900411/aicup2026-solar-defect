"""IR 對照只移除 CNN-only 熱點，不得改 EO、幾何或共用熱點文字。"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_submission as vs

EO='test/EO/image/a.jpg'; IR='test/IR/image/a.jpg'

def obj(label,x,reason=None):
    result={'label':label,'points':[[x,0],[x+1,0],[x+1,1],[x,1]]}
    if reason is not None: result['reason']=reason
    return result

def fixture():
    ref={EO:[obj('crack',0,'EO 原因固定')],IR:[obj('hotspot',0,'CNN'),obj('hotspot',2,'共同原因'),obj('solar_panel',4)]}
    union=copy.deepcopy(ref)
    union[IR][2]=obj('hotspot',4,'baseline 原因'); union[IR].append(obj('hotspot',6,'新增框原因'))
    det={IR:[{'label':'solar_panel','points':copy.deepcopy(o['points'])} for o in union[IR]]}
    scores={IR:[{'obj':i,'p_det':p} for i,p in enumerate([0.0,1.0,1.0,1.0])]}
    return {'reference':ref,'union':union,'det_ir':det,'baseline_scores':scores}


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.build=getattr(vs,'build_ir_detector_candidate',None)
        self.assertTrue(callable(self.build),'尚未提供 IR 模型來源對照組裝')

    def test_only_cnn_only_hotspot_becomes_normal(self):
        data=fixture(); before=copy.deepcopy(data)
        candidate,audit=self.build(**data)
        self.assertEqual(candidate[EO],data['reference'][EO])
        self.assertEqual(candidate[IR],[obj('solar_panel',0),obj('hotspot',2,'共同原因'),obj('hotspot',4,'baseline 原因'),obj('hotspot',6,'新增框原因')])
        self.assertEqual(audit['removed_cnn_only_hotspots'],1)
        self.assertEqual(audit['retained_detector_hotspots'],3)
        self.assertEqual(audit['extra_baseline_objects'],1)
        self.assertEqual(data,before)

    def test_rejects_eo_changes_geometry_changes_and_reason_changes(self):
        for change in ('eo','geometry','reason'):
            d=fixture()
            if change=='eo': d['union'][EO][0]['reason']='changed'
            elif change=='geometry': d['det_ir'][IR][0]['points'][0][0]=.2
            else: d['union'][IR][0]['reason']='changed'
            with self.subTest(change=change),self.assertRaises(ValueError): self.build(**d)

    def test_rejects_nonbinary_missing_duplicate_or_inconsistent_flags(self):
        for change in ('nonbinary','missing','duplicate','extra_unmarked','union_label'):
            d=fixture()
            if change=='nonbinary': d['baseline_scores'][IR][0]['p_det']=.9
            elif change=='missing': d['baseline_scores'][IR].pop()
            elif change=='duplicate': d['baseline_scores'][IR][1]['obj']=0
            elif change=='extra_unmarked': d['baseline_scores'][IR][-1]['p_det']=0
            else: d['union'][IR][2]['label']='solar_panel'
            with self.subTest(change=change),self.assertRaises(ValueError): self.build(**d)

    def test_rejects_missing_images(self):
        d=fixture(); del d['union'][EO]
        with self.assertRaises(ValueError): self.build(**d)


class ScoreArtifactTests(unittest.TestCase):
    def test_publisher_labels_ir_scores_without_claiming_they_are_vlm_eo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); checker=root/'check.py'; checker.write_text('raise SystemExit(0)')
            images=root/'images.csv'; images.write_text('filename\n')
            selected={'ir':[{'obj':0,'p_det':1.0}]}; out=root/'candidate'
            try:
                vs.finalize_candidate({},selected,{},out,checker,images,score_filename='pdet_ir_baseline.json')
            except TypeError as exc:
                self.fail(f'發布器尚不支援正確標示 IR 分數來源: {exc}')
            self.assertEqual(json.loads((out/'pdet_ir_baseline.json').read_text()),selected)
            self.assertFalse((out/'pdet_eo_vlm_top1.json').exists())

    def test_score_filename_cannot_escape_or_overwrite_submission(self):
        for name in ('../source.json','submission.candidate.json'):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); out=root/'candidate'
                try:
                    with self.assertRaises(ValueError):
                        vs.finalize_candidate({}, {}, {}, out, root/'unused.py', root/'unused.csv',score_filename=name)
                except TypeError as exc:
                    self.fail(f'發布器尚無分數檔名防護: {exc}')
                self.assertFalse(out.exists())


if __name__=='__main__': unittest.main(verbosity=2)
