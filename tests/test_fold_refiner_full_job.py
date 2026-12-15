"""完整產圖的狀態：啟動不等於成功，首批須對上，監看也要看得到失敗。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))
from fold_refiner_full_job import inputs,log_progress,state_values,watch


class FullJob(unittest.TestCase):
    def test_progress_from_real_log_format(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); self.assertEqual(log_progress(p),(0,False)); (p/'train.log').write_text('09:00:00 sim (1,2)\n09:00:03 it 1 D 1.3 adv 0.2\n09:01:02 it 200 D 1.1 adv 0.4\n')
            self.assertEqual(log_progress(p),(200,False)); (p/'train.log').write_text('09:00:00 it 30000 D 1.2 adv .1\n09:00:05 train done 3000 s\n')
            self.assertEqual(log_progress(p),(30000,True))

    def test_first_batch_is_real_fold_and_formal_size(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); e=dict(held_flight='G04',rows=56652,source_tensor_sha256='a',train_idx_sha256='b',eval_original_idx_sha256='c',receipt_sha256='d')
            (p/'source_intake.json').write_text(json.dumps(e)); (p/'first_source_batch.json').write_text(json.dumps({'n':32,'drawn_original_indices_sha256':'a'*64})); self.assertEqual(inputs(p,e)['n'],32)
            with self.assertRaises(ValueError):inputs(p,e|{'held_flight':'G01'})
            (p/'first_source_batch.json').write_text(json.dumps({'n':1,'drawn_original_indices_sha256':'a'*64}))
            with self.assertRaises(ValueError):inputs(p,e)

    def test_watcher_emits_fail_stop_and_stale(self):
        for status,age in [('resource_stop',0),('failed',0),('launch_failed',0),('verified',0),('training',500)]:
            with self.subTest(status=status),tempfile.TemporaryDirectory() as td:
                p=Path(td); (p/'state.json').write_text(json.dumps(state_values(status)|{'updated':time.time()-age})); stream=io.StringIO()
                with contextlib.redirect_stdout(stream): watch(p)
                self.assertEqual(json.loads(stream.getvalue())['event'],'terminal_or_attention')


if __name__=='__main__': unittest.main()
