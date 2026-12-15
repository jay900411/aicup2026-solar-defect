"""顯存異常只能用同一張卡、同一程序的同期取樣解釋。"""
import contextlib, io, json, os, sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import gpu_pressure_attribution as audit

class PressureChecks(unittest.TestCase):
    def test_single_adapter_only_and_ambiguous_samples_rejected(self):
        p='pid_12_luid_0x00000000_0x000000ab_phys_0'; other='pid_12_luid_0x00000000_0x000000ac_phys_0'
        self.assertEqual(audit.target_bytes([(p,100),(other,9000)],(0,171)),{12:100})
        for rows in ([(other,200)],[(p,100),(p+'#1',300)],[(p,100),(p.replace('phys_0','phys_1'),300)]):
            with self.assertRaises(ValueError):audit.target_bytes(rows,(0,171))
    def test_zero_duplicate_does_not_drop_a_valid_counter(self):
        p='pid_12_luid_0x00000000_0x000000ab_phys_0'
        self.assertEqual(audit.target_bytes([(p,0),(p+'#1',800)],(0,171)),{12:800})
        self.assertEqual(audit.target_bytes([(p,800),(p+'#1',0)],(0,171)),{12:800})
        self.assertEqual(audit.target_bytes([(p,0),(p+'#1',0)],(0,171)),{})
    def test_largest_is_not_necessarily_growing(self):
        old={'p':{'1':{'exe':'train.exe','born':10,'bytes':10000},'2':{'exe':'other.exe','born':20,'bytes':100}},'epoch':50}
        new={'p':{'1':{'exe':'train.exe','born':10,'bytes':10000},'2':{'exe':'other.exe','born':20,'bytes':900}},'epoch':55}
        rows=audit.increases(old,new);self.assertEqual([(x['pid'],x['delta_bytes']) for x in rows],[(2,800)])
    def test_missing_identity_or_reuse_not_counted_as_same_process(self):
        old={'p':{'4':{'exe':'a','born':10,'bytes':900}},'epoch':100}
        new={'p':{'4':{'exe':'b','born':102,'bytes':700},'5':{'exe':'z','born':None,'bytes':400}},'epoch':105}
        rows=audit.increases(old,new);self.assertEqual([(x['pid'],x['delta_bytes'],x['comparison']) for x in rows],[(4,700,'new process')])
        self.assertIsNone(audit.increases({'p':None,'epoch':100},new))

    def test_failure_after_release_uses_prior_low_sample_not_current_largest(self):
        def snap(t,free,a,b):return {'epoch':t,'at':str(t),'total_mib':32000,'free_mib':free,'p':{'1':{'exe':'training.exe','born':1,'bytes':a},'2':{'exe':'new.exe','born':2,'bytes':b}}}
        data=[snap(100,7000,12000,500),snap(105,139,12000,9000),snap(110,17000,0,9000)]
        e=audit.evidence(data,2048,'DONE exit=1 stage=test')
        self.assertTrue(e['sampled_below_guard']);self.assertEqual(e['event_sample']['at'],'105');self.assertEqual(e['latest_sample']['at'],'110')
        self.assertEqual(e['increases'][0]['pid'],2);self.assertEqual(e['increases'][0]['delta_bytes'],8500)
        self.assertNotIn('p',e['baseline']);self.assertNotIn('born',e['present_by_size'][0]);self.assertNotIn('culprit',e)
    def test_failure_without_low_sample_is_not_a_confirmed_pressure_stop(self):
        e=audit.evidence([{'epoch':4,'at':'t','total_mib':30000,'free_mib':8000,'p':None,'counter_error':'unavailable'}],2048,'DONE exit=1 stage=something')
        self.assertFalse(e['sampled_below_guard']);self.assertIsNone(e['increases']);self.assertIsNone(e['baseline'])

    def test_bounded_event_writer_and_finished_job_noop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);study=root/'runs'/'fixture';study.mkdir(parents=True)
            (study/'plan.json').write_text(json.dumps({'out':'runs/fixture','running_free_mib':2048}))
            marker=study/'DONE'; ix=iter([(50,7000,100),(55,139,8500),(60,20000,8500)])
            def sampled(*unused):
                t,free,b=next(ix)
                if t==60:marker.write_text('DONE exit=1 stage=example')
                return {'epoch':t,'at':str(t),'free_mib':free,'total_mib':32000,'p':{'1':{'exe':'train.exe','born':1,'bytes':9000,'this_job':True},'2':{'exe':'other.exe','born':2,'bytes':b}}}
            with patch.dict(os.environ,SP_ROOT=d),patch.object(sys,'argv',['watch','--watch','--study','runs/fixture','--job-pid','123']),patch.object(audit,'verified_owner',return_value=(123,2)),patch.object(audit,'Device') as dev,patch.object(audit,'Counters'),patch.object(audit,'snapshot',side_effect=sampled),patch.object(audit.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
                dev.return_value.name='test-device';audit.main();dev.reset_mock();audit.main();dev.assert_not_called()
            files=list((root/'logs/gpu_pressure/fixture').glob('incident-*.json'));self.assertEqual(len(files),2)
            entries=[json.loads(f.read_text()) for f in files];self.assertEqual({e['reason'] for e in entries},{'live_low_memory','job_nonzero_or_unrecognized'})
            for e in entries:self.assertEqual(e['increases'][0]['pid'],2)
            self.assertEqual({p.name for p in study.iterdir()},{'plan.json','DONE'})

if __name__=='__main__':unittest.main()
