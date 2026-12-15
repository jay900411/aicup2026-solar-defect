"""偽彩色 VLM 只新增候選 → 只留「整片新板」：該視角與（段 0）同一片板的其他視角，從沒在任何一份上傳中當過熱點。

為什麼：灰階 v49b 的 29 個全是從沒被標過的模組，實測命中約 0.5；偽彩色 218 個裡 108 個曾在某些上傳中當過熱點、
現在不是（它們最後一次被量的那批，實測命中約 0.05～0.36，見 submissions.md v50a 節），另 53 個是那些板子的別張。
只留從沒被標過的板子，才是在測這個模型自己的判斷。
規則全自動：VLM「是 > 否」→ 排除曾在任何上傳中是熱點的視角 → 段 0 再排除同一實體（r08）有任何視角曾是熱點者。不看任何答案。

  python3 -I -B tools/color_vlm_newboards.py --base <v49b> --candidate <218 版> --entities <seg0_clusters_r08.json>
         --reference <v12B 提交檔> --history <上傳資料夾> --out <新資料夾> --receipt <收據 JSON>
上傳資料夾只放 submission.json；收據（規則、雜湊、分類、57 個物件清單）另存到 --receipt，不放進上傳資料夾。
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

BASE_SHA = '2aebd1196e26a66d0774274f201d16f9755ee3bfeedb9887638dfee78889800e'   # v49b
CAND_SHA = '8a83fcfec0596e535936a54aaf9ff1b602874296682d5256652891ebeb2dbe01'   # 偽彩色只新增 218 個
ENT_SHA = 'd3abf60fc670845dc9de7699271673a90b4360bd066a0e1a0bc8f50cec0e681d'    # seg0_clusters_r08.json
SKIP = re.compile('撤回|等4結果')   # 資料夾名標明沒上傳的


def sha(b): return hashlib.sha256(b).hexdigest()


def need(ok, msg):
    if not ok: raise ValueError(msg)


def pinned(path, digest):
    raw = Path(path).read_bytes(); need(sha(raw) == digest, f'unexpected bytes: {path}'); return json.loads(raw)


def centre(o):
    xs, ys = zip(*o['points']); return sum(xs)/len(xs), sum(ys)/len(ys), math.sqrt(max(1., (max(xs)-min(xs))*(max(ys)-min(ys))))


def same_module(a, b):
    (x, y, s), (u, v, _) = centre(a), centre(b); return math.hypot(x-u, y-v) <= 0.5*s


def additions(base, cand):
    need(set(base) == set(cand), 'member set differs'); out = []
    for k in sorted(base):
        need(len(base[k]) == len(cand[k]), 'object count differs: '+k)
        for i, (o, n) in enumerate(zip(base[k], cand[k])):
            if o == n: continue
            need(o['points'] == n['points'] and o['label'] == 'solar_panel' and n['label'] == 'hotspot' and k.startswith('test/IR/'), 'not a pure add: '+k)
            out.append((k, i))
    return out


def entity_table(clusters, base, reference):
    ent = {}
    for e, cl in enumerate(clusters):
        for k, j in cl:
            need(j < len(base[k]) and j < len(reference[k]) and same_module(reference[k][j], base[k][j]), 'entity index no longer points at the same module')
            ent[(k, j)] = e
    members = {}
    for kj, e in ent.items(): members.setdefault(e, []).append(kj)
    return ent, members


def descendant(doc, base, cand):
    """只由 base 加上 cand 的物件組成的檔（含本程式自己的產出）不是獨立的歷史證據。"""
    if set(doc) != set(base): return False
    return all(len(doc[k]) == len(base[k]) and all(o == b or o == c for o, b, c in zip(doc[k], base[k], cand[k])) for k in base)


def history(folder, base, cand, uploaded=()):
    """uploaded：已實際上傳過的資料夾名，一律算歷史（即使內容剛好可由 base＋cand 組成）。"""
    docs = []
    for p in sorted(Path(folder).iterdir()):
        f = p/'submission.json'
        if not (re.match(r'v\d+', p.name) and f.is_file()) or SKIP.search(p.name): continue
        doc = json.loads(f.read_bytes())
        if p.name not in uploaded and descendant(doc, base, cand): continue
        docs.append((p.name, doc))
    need(docs, 'no upload history found'); need(set(uploaded) <= {n for n, _ in docs}, 'an uploaded folder is missing from history')
    return docs


def ever_hot(docs, base, kj):
    k, j = kj; ref = base[k][j]
    for name, doc in docs:
        for o in doc.get(k, []):
            if len(o.get('points', [])) >= 2 and same_module(ref, o):
                if o.get('label') == 'hotspot': return name
                break
    return None


def classify(added, base, seg_of, ent, members, docs):
    cls = {}
    for k, i in added:
        own = ever_hot(docs, base, (k, i)); seg0 = seg_of.get(Path(k).stem) == 0; e = ent.get((k, i))
        if own: cls[k, i] = 'previously_hot'
        elif not seg0: cls[k, i] = 'new_other_colour'
        elif e is None: cls[k, i] = 'new_seg0_no_entity'
        else:
            others = [m for m in members[e] if m != (k, i)]
            if any(base[m[0]][m[1]]['label'] == 'hotspot' for m in others): cls[k, i] = 'view_of_current_hot_board'
            elif any(ever_hot(docs, base, m) for m in others): cls[k, i] = 'view_of_removed_board'
            else: cls[k, i] = 'new_seg0_board'
    return cls


KEEP = ('new_seg0_board', 'new_seg0_no_entity', 'new_other_colour')


def compose(base, cand, keep):
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    for k, i in keep: out[k][i] = dict(cand[k][i])
    return out


def audit(base, new, keep):
    changed = [(k, i) for k in base for i, (a, b) in enumerate(zip(base[k], new[k])) if a != b]
    need(sorted(changed) == sorted(keep) and all(len(base[k]) == len(new[k]) for k in base), 'unexpected changes')
    combos = lambda d: {(o['label'], o.get('reason', o.get('description'))) for v in d.values() for o in v}
    need(combos(new) <= combos(base) and combos(base) <= combos(new), 'a (label, reason) combination appeared or vanished')


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for a in ('base', 'candidate', 'entities', 'reference', 'history', 'out', 'receipt', 'segments'): ap.add_argument('--'+a, type=Path, required=a != 'segments')
    ap.add_argument('--candidate-sha', default=CAND_SHA, help='候選檔的 SHA-256（預設：12/03 偽彩色 218 版）')
    ap.add_argument('--uploaded', nargs='*', default=[], help='已上傳、一律算歷史的資料夾名')
    a = ap.parse_args(); seg_file = a.segments or Path(__file__).resolve().parents[1]/'docs/ops/test_segments.json'
    need(a.out.resolve() not in a.receipt.resolve().parents and not a.receipt.exists(), 'receipt must be new and outside the upload folder')
    base = pinned(a.base, BASE_SHA); cand = pinned(a.candidate, a.candidate_sha); clusters = pinned(a.entities, ENT_SHA)['clusters']
    reference = json.loads(a.reference.read_bytes()); seg_of = {f: s['seg'] for s in json.loads(seg_file.read_bytes()) for f in s['frames']}
    added = additions(base, cand); ent, members = entity_table(clusters, base, reference)
    docs = history(a.history, base, cand, set(a.uploaded)); cls = classify(added, base, seg_of, ent, members, docs)
    keep = sorted(p for p in added if cls[p] in KEEP); need(keep, 'nothing to keep')
    new = compose(base, cand, keep); audit(base, new, keep)
    a.out.mkdir(parents=True, exist_ok=False)
    raw = json.dumps(new, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    (a.out/'submission.json').write_bytes(raw)
    counts = {c: sum(v == c for v in cls.values()) for c in sorted(set(cls.values()))}
    rec = dict(rule='VLM yes>no on pseudo-colour IR; never hot in any upload; seg0 board (r08) never hot in any view', base_sha256=BASE_SHA,
               candidate_sha256=a.candidate_sha, entities_sha256=ENT_SHA, history_files=len(docs), uploaded_forced=sorted(a.uploaded), classes=counts, kept=len(keep),
               kept_seg0=sum(seg_of.get(Path(k).stem) == 0 for k, _ in keep), kept_by_class={c: sum(cls[p] == c for p in keep) for c in KEEP},
               kept_objects=[[k, i] for k, i in keep], submission_sha256=sha(raw))
    a.receipt.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: rec[k] for k in ('classes', 'kept', 'kept_seg0', 'kept_by_class', 'history_files', 'submission_sha256')}, ensure_ascii=False))


if __name__ == '__main__': main()
