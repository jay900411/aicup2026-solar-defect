"""裂縫 VLM 的組檔（底版 v49b）：依部署分數加入從沒被標過的裂縫、（可選）拿掉現有裂縫中分數最低者。全自動、不看任何答案。

- 分數：crack_vlm_fold.py 的 result.json（test_all：鍵＝影格|v49b 框編號 → z＝logit[是]−logit[否]）。
- 加入：v49b 的可見光正常框裡，z>0、且**在任何一份上傳中都沒當過裂縫**（同影格框重疊 IoU≥0.5 視為同一個；EO 框在 v25 換過，不靠編號）
  依 z 由高到低取前 --add 個。
- 拿掉（--remove，預設 0）：v49b 現有裂縫裡 z<0 者依 z 由低到高取前 --remove 個，改回正常。
- 成因句：加入的用 v49b 裡裂縫最常見的成因句；拿掉的用同影格正常框最常見的成因句（沒有就用全檔正常框最常見者）。
  都必須是 v49b 已有的（標籤, 成因）組合；組完核對沒有新組合出現、也沒有任何組合消失（防文字斷崖）。
- 框、物件順序、其他物件一律不動。上傳資料夾只放 submission.json；收據另存 --receipt。
  python3 -I -B tools/crack_vlm_addonly.py --base <v49b> --scores <result.json> --history <上傳資料夾> --add K [--remove R] --out <新資料夾> --receipt <JSON>
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

BASE_SHA = '2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e'   # v49b
SKIP = re.compile('撤回|等4結果')


def need(ok, msg):
    if not ok: raise ValueError(msg)


def sha(b): return hashlib.sha256(b).hexdigest()


def bbox(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    ax0, ay0, ax1, ay1 = bbox(a); bx0, by0, bx1, by1 = bbox(b)
    iw = max(0., min(ax1, bx1) - max(ax0, bx0)); ih = max(0., min(ay1, by1) - max(ay0, by0)); inter = iw*ih
    u = (ax1 - ax0)*(ay1 - ay0) + (bx1 - bx0)*(by1 - by0) - inter
    return inter/u if u > 0 else 0.


def ever_crack(base, history_dir, out_name):
    """v49b 的每個可見光框（影格|編號）是否在任何一份上傳中當過裂縫；回傳 (集合, 讀了幾份)。"""
    hits, n = set(), 0
    for d in sorted(p for p in history_dir.iterdir() if p.is_dir() and p.name.startswith('v') and not SKIP.search(p.name) and p.name != out_name):
        f = d/'submission.json'
        if not f.is_file(): continue
        doc = json.loads(f.read_bytes()); n += 1
        for k, objs in doc.items():
            if '/EO/' not in k or k not in base: continue
            cr = [o['points'] for o in objs if o['label'] == 'crack']
            if not cr: continue
            for i, o in enumerate(base[k]):
                if any(iou(o['points'], c) >= .5 for c in cr): hits.add(f'{k}|{i}')
    return hits, n


def combos(doc):
    return Counter((o['label'], o.get('reason', '')) for v in doc.values() for o in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ('base', 'scores', 'history', 'out', 'receipt'): ap.add_argument('--'+a, type=Path, required=True)
    ap.add_argument('--add', type=int, required=True); ap.add_argument('--remove', type=int, default=0); a = ap.parse_args()
    braw = a.base.read_bytes(); need(sha(braw) == BASE_SHA, 'base is not v49b'); base = json.loads(braw)
    res = json.loads(a.scores.read_bytes()); z = res['test_all']
    eo = [f'{k}|{i}' for k in sorted(base) if '/EO/' in k for i in range(len(base[k]))]
    need(set(z) == set(eo), 'scores do not cover exactly the v49b EO boxes')
    need(not a.out.exists() and not a.receipt.exists(), 'output exists; never overwrite')
    hist, n_hist = ever_crack(base, a.history, a.out.name)
    lab = lambda key: base[key.rsplit('|', 1)[0]][int(key.rsplit('|', 1)[1])]['label']   # noqa: E731
    cur_crack = [k for k in eo if lab(k) == 'crack']
    need(all(k in hist for k in cur_crack), 'history does not include the current cracks (history read wrong)')
    pool = sorted((k for k in eo if lab(k) != 'crack' and k not in hist and z[k] > 0), key=lambda k: -z[k])
    add = pool[:a.add]
    rem = sorted((k for k in cur_crack if z[k] < 0), key=lambda k: z[k])[:a.remove]
    crack_reason = Counter(o.get('reason', '') for v in base.values() for o in v if o['label'] == 'crack').most_common(1)[0][0]
    norm_all = Counter(o.get('reason', '') for k, v in base.items() if '/EO/' in k for o in v if o['label'] == 'solar_panel')
    doc = json.loads(braw); changes = []
    for key in add:
        k, i = key.rsplit('|', 1); o = doc[k][int(i)]; changes.append(dict(key=key, z=z[key], from_=[o['label'], o.get('reason', '')]))
        o['label'] = 'crack'; o['reason'] = crack_reason
    for key in rem:
        k, i = key.rsplit('|', 1); o = doc[k][int(i)]
        same = Counter(x.get('reason', '') for x in base[k] if x['label'] == 'solar_panel')
        changes.append(dict(key=key, z=z[key], from_=[o['label'], o.get('reason', '')]))
        o['label'] = 'solar_panel'; o['reason'] = (same or norm_all).most_common(1)[0][0]
    cb, cc = combos(base), combos(doc)
    need(set(cc) == set(cb), 'a (label, reason) combination appeared or vanished')
    for k in base:   # 幾何、順序、其他物件不動
        need(len(base[k]) == len(doc[k]) and all(x['points'] == y['points'] for x, y in zip(base[k], doc[k])), 'geometry changed in ' + k)
    changed = {c['key'] for c in changes}
    need(sum(1 for k in base for i, (x, y) in enumerate(zip(base[k], doc[k])) if x != y) == len(changed), 'unexpected object changes')
    a.out.mkdir(parents=True); body = json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    (a.out/'submission.json').write_bytes(body)
    rec = dict(rule=f'crack VLM z>0, never crack in any upload (IoU>=0.5), top {a.add} by z; remove lowest-z current cracks with z<0 (max {a.remove})',
               base_sha256=BASE_SHA, scores_sha256=sha(a.scores.read_bytes()), history_files=n_hist, pool=len(pool),
               added=[c for c in changes if c['key'] in set(add)], removed=[c for c in changes if c['key'] in set(rem)],
               crack_reason=crack_reason, submission_sha256=sha(body), md5=hashlib.md5(body).hexdigest(),
               cracks_after=sum(o['label'] == 'crack' for v in doc.values() for o in v))
    a.receipt.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: rec[k] for k in ('pool', 'history_files', 'cracks_after', 'submission_sha256', 'md5')}, ensure_ascii=False))
    for c in rec['added']: print('ADD', c['key'], round(c['z'], 3))
    for c in rec['removed']: print('REMOVE', c['key'], round(c['z'], 3))


if __name__ == '__main__': main()
