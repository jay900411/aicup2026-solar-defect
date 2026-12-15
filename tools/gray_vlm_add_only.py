"""開分前修訂的交付檔：從已簽收的場測分數，只在灰階 v39a 正常框上新增「是 > 否」的熱點，既有熱點逐位元不動。

SP_ROOT 指向正式資料根目錄。執行：python -I -B -u tools/gray_vlm_add_only.py --run <場測名稱> --base <v39a的submission.json>
不重算原始碼指紋（另一個程式包），改用 score-receipt.json 裡的指紋驗 scope.json 與 scores.json；盤點取自 scope。
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gray_vlm_field as field
sys.path.pop(0)
c = field.c
OUT = 'delivery_add_only'


def add_only(base, chosen):
    """模型說「否」的既有熱點照樣留著；回傳不會產生任何移除的決策與統計。"""
    forced = {pos: yes or base[pos[0]][pos[1]]['label'] == c.HOT for pos, yes in chosen.items()}
    added, removed, kept = field.change_sets(base, forced)
    c.need(not removed, 'add-only rule produced a removal')
    model_no_on_hot = sum(1 for pos, yes in chosen.items() if not yes and base[pos[0]][pos[1]]['label'] == c.HOT)
    return forced, added, dict(model_yes_on_v39a_hot=len(kept) - model_no_on_hot, model_no_on_v39a_hot=model_no_on_hot)


def strict_audit(base, candidate, added, reasons):
    """獨立於差集推導再核一次：唯一的改動是新增熱點；所有既有熱點與其他模組逐位元相同。"""
    c.need(set(base) == set(candidate) and set(reasons) == added and added, 'wrong membership or no additions')
    for k, rows in base.items():
        c.need(len(rows) == len(candidate[k]), 'changed box count')
        for i, (old, new) in enumerate(zip(rows, candidate[k], strict=True)):
            if (k, i) in added:
                c.need(old['label'] == c.NORMAL and field.IR.fullmatch(k) and new == {'label': c.HOT, 'points': old['points'], 'reason': reasons[k, i]}, 'wrong addition')
            else:
                c.need(new == old, 'an existing prediction changed')
    hot = lambda v: sum(o['label'] == c.HOT for objs in v.values() for o in objs)
    c.need(hot(candidate) == hot(base) + len(added), 'hotspot count does not equal base plus additions')


def signed_scores(out):
    sign = json.loads(c.local(out, 'score-receipt.json').read_bytes())
    scope_raw = c.pinned(out, 'scope.json', sign['scope_sha256'])
    payload = json.loads(c.pinned(out, 'scores.json', sign['scores_sha256']))
    c.need(payload['scope_sha256'] == sign['scope_sha256'], 'scores are not for this scope')
    return sign, json.loads(scope_raw), payload['scores']


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--run', required=True); ap.add_argument('--base', type=Path, required=True); a = ap.parse_args()
    c.need(os.environ.get('SP_ROOT'), 'set SP_ROOT to the approved project data root'); root = Path(os.environ['SP_ROOT']).resolve()
    os.environ.update(HF_HOME=str(root/'cache/hf'), TORCH_HOME=str(root/'cache/torch'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(field.REPO/'src'))
    train_run = c.run_path(root, a.run); out = c.local(root, 'runs/research_20261203/gray_vlm_field/'+a.run)
    _, fit_sha, rep_sha = field.checkpoint(train_run)
    base = field.baseline(root, a.base); sign, scope, scores = signed_scores(out)
    c.need(scope['policy'] == field.POLICY and scope['run'] == a.run and scope['base_sha256'] == field.BASE and
           scope['list_sha256'] == field.LIST and scope['fit_sha256'] == fit_sha and scope['replay_sha256'] == rep_sha, 'scope does not match this model or base')
    geo = field.geometry(base); inv = scope['inventory']
    chosen = field.decisions(geo, inv, scores); c.need(len(chosen) == sign['rows'], 'score receipt row count differs')
    forced, added, extra = add_only(base, chosen)
    if not added: raise SystemExit('NO_ADDITIONS: the model said yes on no gray v39a-normal module; no new submission')
    checker = c.local(root, field.KIT+'/make_submission.py'); c.need(c.file_sha(checker) == field.CHECKER, 'wrong official checker')
    dest = c.local(out, OUT); dest.mkdir(exist_ok=False)
    reasons = field.new_reasons(root, base, geo, inv, added, dest)
    candidate, stats = field.compose(base, forced, reasons); strict_audit(base, candidate, added, reasons)
    pending = dest/'candidate.pending.json'
    with pending.open('xb') as f:
        f.write(json.dumps(candidate, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    strict_audit(base, json.loads(pending.read_bytes()), added, reasons)
    run = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', str(checker), '--check', str(pending), '--test-images',
                          str(c.local(root, field.KIT+'/test_images.csv'))], capture_output=True, text=True, encoding='utf-8')
    c.need(run.returncode == 0, 'official check failed: '+run.stdout+run.stderr)
    gray_hot = sum(o['label'] == c.HOT for k, objs in base.items() if k in inv and inv[k]['gray'] for o in objs)
    receipt = dict(stats, **extra, rule='add-only: yes>no on gray v39a-normal modules; every existing prediction unchanged',
                   gray_frames=sum(v['gray'] for v in inv.values()), gray_boxes=len(chosen), gray_v39a_hot=gray_hot,
                   added_by_frame={k: sorted(i for kk, i in added if kk == k) for k in sorted({k for k, _ in added})},
                   base_sha256=field.BASE, submission_sha256=c.file_sha(pending), scores_sha256=sign['scores_sha256'],
                   scope_sha256=sign['scope_sha256'], fit_sha256=fit_sha, replay_sha256=rep_sha,
                   checker_sha256=field.CHECKER, image_list_sha256=field.LIST, official_stdout=run.stdout, official_stderr=run.stderr)
    field.full.write_new(dest/'delivery.json', receipt); pending.rename(dest/'submission.json')
    print('[add-only candidate verified]', json.dumps({k: receipt[k] for k in ('added', 'removed', 'gray_boxes', 'gray_v39a_hot',
          'model_yes_on_v39a_hot', 'model_no_on_v39a_hot', 'submission_sha256')}), flush=True)


if __name__ == '__main__': main()
