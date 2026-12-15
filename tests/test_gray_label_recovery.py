"""復原屬於另一次嘗試：原六份不可改，只有缺少的後綴可重訓，不能放寬原失敗門檻。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'tools'))
import gray_label_study as prior
import gray_label_recovery as rec


def compact(value): return json.dumps(value,sort_keys=True,separators=(',',':')).encode()


class InterruptedStudy(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.raw=(REPO/'scripts/remote/jobs/gray_official_pair.json').read_bytes();self.p=json.loads(self.raw)
        self.a=json.loads((REPO/'scripts/remote/jobs/gray_official_recovery1.json').read_bytes())
        self.old=self.root/self.p['out'];self.old.mkdir(parents=True);(self.old/'plan.json').write_bytes(self.raw)
        (self.old/'DONE').write_bytes((self.a['original_marker']+'\n').encode());self.a['original_marker_sha256']=prior.sha((self.old/'DONE').read_bytes())
        log=self.root/self.a['original_log'];log.parent.mkdir();log.write_bytes(b'original failure\n');self.a['original_log_sha256']=prior.sha(log.read_bytes())
        for name in self.a['frozen']:
            path=self.old/name/'result.json';path.parent.mkdir();path.write_bytes(('fixture '+name).encode());self.a['frozen'][name]=prior.sha(path.read_bytes())
        self.a['frozen_set_sha256']=prior.sha(compact(self.a['frozen']));self.a_raw=compact(self.a)
        self.dst=self.root/self.a['out']

    def new_pair(self):
        self.dst.mkdir();(self.dst/'original-plan.json').write_bytes(self.raw);(self.dst/'recovery-plan.json').write_bytes(self.a_raw)
        dig={}
        for f,m in self.a['suffix']:
            name=f'{m}_f{f}_s0';file=self.dst/name/'result.json';file.parent.mkdir();file.write_bytes(('new '+name).encode());dig[name]=prior.sha(file.read_bytes())
        (self.dst/'outputs.sha256.json').write_bytes(compact(dig));(self.dst/'DONE').write_text(self.a['success_marker']+'\n')

    def test_collects_authentic_six_and_two_separately(self):
        self.new_pair();folders,dig=rec.complete_sources(self.root,self.p,self.raw,self.a,self.a_raw)
        self.assertEqual(set(folders),prior.expected_names(self.p));self.assertEqual(set(dig),set(folders))
        for name in folders:self.assertEqual(folders[name],(self.old if name in self.a['frozen'] else self.dst)/name)
        with self.assertRaises(ValueError):prior.require_complete((self.old/'DONE').read_text().strip(),set(folders),self.p)
        self.assertFalse((self.old/'outputs.sha256.json').exists());self.assertFalse((self.old/'comparison.json').exists())

    def test_wrong_member_or_tampered_original_rejected_before_new_run(self):
        name=next(iter(self.a['frozen']));actual=self.old/name;wrong=self.old/'not_registered';actual.rename(wrong)
        with self.assertRaises(ValueError):rec.check_original(self.root,self.p,self.raw,self.a)
        wrong.rename(actual);(actual/'result.json').write_bytes(b'different')
        with self.assertRaises(ValueError):rec.check_original(self.root,self.p,self.raw,self.a)

    def test_replacing_original_failure_or_creating_missing_dir_rejected(self):
        (self.old/'examples_f4_s0').mkdir()
        with self.assertRaises(ValueError):rec.check_original(self.root,self.p,self.raw,self.a)
        (self.old/'examples_f4_s0').rmdir();(self.old/'DONE').write_text('DONE exit=0 stage=full\n')
        with self.assertRaises(ValueError):rec.check_original(self.root,self.p,self.raw,self.a)

    def test_cannot_read_partial_failed_or_wrong_supplement(self):
        with self.assertRaises((ValueError,FileNotFoundError)):rec.complete_sources(self.root,self.p,self.raw,self.a,self.a_raw)
        self.new_pair(); marker=self.dst/'DONE';marker.write_text('DONE exit=1 stage=direct_f4_s0\n')
        with self.assertRaises(ValueError):rec.complete_sources(self.root,self.p,self.raw,self.a,self.a_raw)
        marker.write_text(self.a['success_marker']);(self.dst/'direct_f4_s0'/'result.json').write_bytes(b'alt')
        with self.assertRaises(ValueError):rec.complete_sources(self.root,self.p,self.raw,self.a,self.a_raw)

    def test_one_free_reading_stale_window_or_insufficient_space_cannot_admit(self):
        from datetime import datetime, timedelta
        now=datetime(2026,12,3,10,0)
        def sample(age,free=27935):return {'observed':(now-timedelta(seconds=age)).isoformat(),'free_mib':free,'util_pct':0,'project_trainers':0,'can_review':True}
        ok=[sample(605),sample(305),sample(5)];rec.validate_window(ok,self.p,now)
        for wrong in ([sample(1)],[sample(10),sample(5),sample(1)],[sample(1600),sample(1300),sample(1000)],ok[:2]+[sample(5,17354)],ok[:2]+[{**ok[2],'project_trainers':1}]):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):rec.validate_window(wrong,self.p,now)

    def test_only_missing_suffix_and_only_output_argument_changes(self):
        rec.validate_contract(self.p,self.a)
        for f,m in self.a['suffix']:
            cmd=rec.suffix_command(self.root,self.p,self.a,m,f);old=prior.train_command(self.root,self.p,m,f)
            self.assertEqual([i for i in range(len(old)) if old[i]!=cmd[i]],[old.index('--out')+1]);self.assertEqual(len(old),len(cmd))
            self.assertEqual(Path(cmd[cmd.index('--out')+1]),Path(self.a['out'])/f'{m}_f{f}_s0')
        with self.assertRaises(ValueError):rec.suffix_command(self.root,self.p,self.a,'direct',1)
        for key,val in [('suffix',[[4,'direct'],[4,'examples']]),('out',self.p['out']),('original_attempt_success',True)]:
            with self.subTest(key=key),self.assertRaises(ValueError):rec.validate_contract(self.p,{**self.a,key:val})

if __name__=='__main__':unittest.main()
