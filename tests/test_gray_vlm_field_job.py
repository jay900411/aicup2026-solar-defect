"""共用卡工作入口的排程／保護測例；不使用 GPU，不產生比賽結果。"""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0,str(TOOLS))

class Job(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gray_vlm_field_job'), '需要一個有界的前景交件工作')
        import gray_vlm_field_job as j
        self.j = j

    def test_only_real_stages_fixed_truthful_name_and_explicit_base(self):
        base = Path('known-v39a.json').resolve(); stages=self.j.commands(base)
        self.assertEqual(list(stages), ['check-inputs','fit','replay','score','build'])
        self.assertEqual(stages['check-inputs'][-1],'check-inputs'); self.assertNotIn('--run',stages['check-inputs'])
        for k in ('fit','replay','score','build'):
            cmd=stages[k]; self.assertEqual(cmd[cmd.index('--run')+1], 'aicup_solar_gray_examples_v1'); self.assertIn(k,cmd)
            self.assertNotIn('--max-steps',cmd);self.assertNotIn('--test-gray',cmd)
        for k in ('score','build'): self.assertEqual(stages[k][stages[k].index('--base')+1],str(base))

    def test_pressure_terminates_only_the_subprocess_we_started(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            p=subprocess.Popen([sys.executable,'-I','-B','-c','import threading;threading.Event().wait(30)'],cwd=root)
            try:
                with self.assertRaisesRegex(RuntimeError,'2048'):
                    self.j.guard(p, root, lambda: 2047, timeout=10, interval=.04)
                self.assertIsNotNone(p.poll())
            finally:
                if p.poll() is None: p.terminate();p.wait(timeout=5)

    def test_failed_worker_and_missing_delivery_are_never_completion(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            p=subprocess.Popen([sys.executable,'-I','-B','-c','raise SystemExit(3)'],cwd=root)
            with self.assertRaisesRegex(RuntimeError,'exit=3'): self.j.guard(p,root,lambda:30000,timeout=10,interval=.04)
            p=subprocess.Popen([sys.executable,'-I','-B','-c','import threading;threading.Event().wait(30)'],cwd=root)
            try:
                with self.assertRaisesRegex(RuntimeError,'時限'): self.j.guard(p,root,lambda:30000,timeout=.2,interval=.04)
                self.assertIsNotNone(p.poll())
            finally:
                if p.poll() is None: p.terminate();p.wait(timeout=5)
            with self.assertRaises((ValueError,FileNotFoundError)): self.j.delivered(root)

    def test_observer_failure_only_loses_attribution(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t:
            o=self.j.Observer(Path(t).resolve())
            with patch.dict(sys.modules,psutil=SimpleNamespace(Process=lambda:SimpleNamespace(create_time=lambda:0.))), \
                 patch.object(self.j.pressure,'Device',side_effect=RuntimeError('no NVML here')):
                o.begin()  # 不得拋錯：訓練照常，只是無法歸因。
                o.thread.join(timeout=5)
            self.assertIn('no NVML here',o.error); self.assertFalse(o.ok())

    def test_counter_gap_is_recorded_and_own_low_sample_is_evidence_not_a_kill(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        for own in (False, True):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as t:
                root=Path(t).resolve(); o=self.j.Observer(root); o.terminal='DONE exit=1 stage=fit';o.stop.set()
                snap={'at':'sample','epoch':1.,'total_mib':32000,'free_mib':2047,
                      'p':{'12':{'this_job':own,'exe':'test','born':.5,'bytes':1024}}}
                with patch.dict(sys.modules,psutil=SimpleNamespace(Process=lambda:SimpleNamespace(create_time=lambda:0.))), \
                     patch.object(self.j.pressure,'Device',return_value=SimpleNamespace(name='RTX 5090',close=lambda:None)), \
                     patch.object(self.j.pressure,'Counters',return_value=SimpleNamespace(close=lambda:None)), \
                     patch.object(self.j.pressure,'snapshot',return_value=snap):
                    o.collect()
                self.assertIsNone(o.error); self.assertEqual(o.low,2047)
                self.assertEqual(any((root/'logs/gpu_pressure'/self.j.NAME).glob('incident-*.json')),own)
        o=self.j.Observer(Path('.').resolve()); o.stop.set()
        gap={'at':'sample','epoch':1.,'total_mib':32000,'free_mib':9000,'p':None,'counter_error':'PDH read failed'}
        with patch.dict(sys.modules,psutil=SimpleNamespace(Process=lambda:SimpleNamespace(create_time=lambda:0.))), \
             patch.object(self.j.pressure,'Device',return_value=SimpleNamespace(name='RTX 5090',close=lambda:None)), \
             patch.object(self.j.pressure,'Counters',return_value=SimpleNamespace(close=lambda:None)), \
             patch.object(self.j.pressure,'snapshot',return_value=gap):
            o.collect()
        self.assertIsNone(o.error); self.assertEqual(o.counter_errors,1)

    def test_between_stages_settles_then_waits_for_room_within_a_cap(self):
        import time
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve(); slept=[]; seq=iter([(20000,0),(26000,90),(26000,5)])
            info=self.j.wait_for_room(root,self.j.START,time.monotonic()+3600,sleep=slept.append,gpu=lambda:next(seq),trainers=lambda:0)
            self.assertIn('free_mib=26000 util=5',info); self.assertEqual(slept,[3.,60.,60.])
            # 組檔只需小分類器的空間，不看利用率。
            self.assertIn('need_mib=4096',self.j.wait_for_room(root,self.j.BUILD,time.monotonic()+60,sleep=lambda s:None,gpu=lambda:(5000,100),trainers=lambda:0))
            # 有其他專案訓練或空間不夠：在上限內等，到上限才放棄；不終止任何人。
            with self.assertRaisesRegex(RuntimeError,'等待上限'):
                self.j.wait_for_room(root,self.j.START,time.monotonic()+30,sleep=lambda s:None,gpu=lambda:(30000,0),trainers=lambda:1)

if __name__=='__main__': unittest.main()
