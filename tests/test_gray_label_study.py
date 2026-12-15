"""正式研究的啟動契約：兩臂、四折、全量評分、相同設定，以及只認正確的八個結果。"""
import json
from pathlib import Path
import sys
import unittest

repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo/'tools'))
import gray_label_study as study

class StudyContract(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((repo/'scripts/remote/jobs/gray_official_pair.json').read_bytes())

    def test_command_diff_only_question_and_output(self):
        study.validate_plan(self.plan)
        def options(mode):
            cmd=study.train_command(Path('root'),self.plan,mode,2,'python');start=cmd.index('--code')
            return dict(zip(cmd[start::2],cmd[start+1::2],strict=True))
        d,e=options('direct'),options('examples');self.assertEqual({k for k in d if d[k]!=e[k]},{'--out','--question'})
        for a in (d,e):
            self.assertEqual((a['--max-steps'],a['--eval-limit'],a['--epochs'],a['--neg-per-pos']),('0','0','3','6'))
            self.assertNotIn('--test-gray',a);self.assertEqual(int(a['--accum'])*int(a['--micro']),16)

    def test_launch_wrapper_pins_this_manifest(self):
        jobs=repo/'scripts/remote/jobs'; digest=study.sha((jobs/'gray_official_pair.json').read_bytes())
        wrapper=(jobs/'gray_official_pair.ps1').read_text(encoding='ascii')
        self.assertIn('--plan-sha256 '+digest,wrapper)

    def test_equal_count_wrong_members_and_partial_job_are_not_complete(self):
        names=study.expected_names(self.plan);study.require_complete('DONE exit=0 stage=full',names,self.plan)
        for mark,members in [('DONE exit=1 stage=full',names),('DONE exit=0 stage=full',names-{'direct_f2_s0'}|{'unexpected'}),('',set())]:
            with self.subTest(mark=mark),self.assertRaises(ValueError): study.require_complete(mark,members,self.plan)

    def test_cannot_replace_or_omit_fold_or_run_a_smoke_as_formal(self):
        for cfg in ('sequence','eval_limit','max_steps','out'):
            p=json.loads(json.dumps(self.plan))
            if cfg=='sequence': p['sequence'][-1]=p['sequence'][0]
            elif cfg=='out': p['out']='runs/research_20261202/vlm_gray4'
            else: p['args'][cfg]=2
            with self.subTest(cfg=cfg),self.assertRaises(ValueError): study.validate_plan(p)

if __name__=='__main__': unittest.main()
