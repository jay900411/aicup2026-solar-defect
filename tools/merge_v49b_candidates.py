"""把幾份「底版 v49b、各自只改了某些物件的標籤／成因句」的候選合成一份（例如上傳一＝測試 1 熱點 259 個＋裂縫 VLM 新增）。全自動、不看任何答案。

- 每份候選都要和 v49b 同樣的影格、同樣的物件數與順序、每個物件的框（points）完全相同；只准標籤與成因句不同。
- 同一個物件只准被一份候選改到（互不重疊），否則停；加 --allow-identical 時，幾份候選對同一物件改成一模一樣（標籤、成因句、框都同）的只算一次，改得不一樣照樣停。
- 合成後和 v49b 的差異必須剛好是各候選差異的聯集，且在每份候選改到的位置和那份候選一字不差。
- 文字斷崖防護：合成檔裡的（標籤, 成因句）組合都必須是 v49b 已有的，v49b 有的組合也一個都不能消失。
- 上傳資料夾只放 submission.json；收據另存 --receipt。
  python3 -I -B tools/merge_v49b_candidates.py --base <v49b submission.json> --cand <檔>:<SHA-256> [--cand ...] --out <新資料夾> --receipt <JSON>
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

BASE_SHA = '2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e'   # v49b


def need(ok, msg):
    if not ok: raise ValueError(msg)


def sha(b): return hashlib.sha256(b).hexdigest()


def pinned(p, want):
    b = Path(p).read_bytes(); need(sha(b) == want, f'{p}: SHA-256 {sha(b)[:12]}… ≠ {want[:12]}…'); return json.loads(b)


def combos(sub): return Counter((o['label'], o.get('reason')) for objs in sub.values() for o in objs)


def diffs(base, cand, name):
    need(set(cand) == set(base), f'{name}: image set differs from v49b')
    out = {}
    for k, objs in base.items():
        c = cand[k]; need(len(c) == len(objs), f'{name}: {k} object count {len(c)} ≠ {len(objs)}')
        for i, (o, n) in enumerate(zip(objs, c)):
            need(n['points'] == o['points'], f'{name}: {k}#{i} box differs')
            need(set(n) <= {'label', 'points', 'reason'}, f'{name}: {k}#{i} unexpected fields {sorted(n)}')
            if n != o: out[(k, i)] = n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True); ap.add_argument('--cand', action='append', required=True, help='<path>:<sha256>')
    ap.add_argument('--out', required=True); ap.add_argument('--receipt', required=True)
    ap.add_argument('--allow-identical', action='store_true', help='同一物件被幾份候選改成一模一樣時只算一次')
    a = ap.parse_args()
    base = pinned(a.base, BASE_SHA); allc = {}; per = []
    for spec in a.cand:
        p, want = spec.rsplit(':', 1); cand = pinned(p, want); d = diffs(base, cand, Path(p).parent.name)
        need(d, f'{p}: no change from v49b')
        clash = set(d) & set(allc); same = {q for q in clash if d[q] == allc[q]}
        bad = clash - same if a.allow_identical else clash
        need(not bad, f'{p}: {len(bad)} objects also changed by an earlier candidate{" differently" if a.allow_identical else ""} (e.g. {sorted(bad)[:2]})')
        allc.update(d)
        per.append({'file': str(p), 'sha256': want, 'changed': len(d), 'identical_overlap_with_earlier': len(same) if a.allow_identical else 0,
                    'transitions': dict(Counter(f"{base[k][i]['label']}->{n['label']}" for (k, i), n in d.items()))})
    out = copy.deepcopy(base)
    for (k, i), n in allc.items(): out[k][i] = copy.deepcopy(n)
    got = diffs(base, out, 'merged'); need(got == allc, 'merged differences are not exactly the union')
    cb, cm = combos(base), combos(out)
    need(set(cm) <= set(cb), f'new (label, reason) combinations: {sorted(set(cm) - set(cb), key=str)[:3]}')
    need(set(cb) <= set(cm), f'(label, reason) combinations lost: {sorted(set(cb) - set(cm), key=str)[:3]}')
    od = Path(a.out); od.mkdir(parents=True, exist_ok=False)
    blob = json.dumps(out, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    with (od/'submission.json').open('xb') as f: f.write(blob)
    rec = {'rule': 'merge of v49b-based candidates; disjoint object changes; boxes identical; no new or lost (label, reason) combination',
           'base_sha256': BASE_SHA, 'candidates': per, 'changed_total': len(allc),
           'labels_after': dict(Counter(o['label'] for objs in out.values() for o in objs)),
           'submission_sha256': sha(blob), 'submission_md5': hashlib.md5(blob).hexdigest(), 'bytes': len(blob)}
    Path(a.receipt).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: rec[k] for k in ('changed_total', 'labels_after', 'submission_sha256', 'submission_md5', 'bytes')}, ensure_ascii=False))
    for c in per: print(' ', Path(c['file']).parent.name, c['changed'], c['transitions'])


if __name__ == '__main__':
    main()
