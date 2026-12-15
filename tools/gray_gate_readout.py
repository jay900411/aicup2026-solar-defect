"""灰階同尺比較的登記讀數（12/02 登記，docs/ops/experiments.md「灰階 VLM」一節）。在 5090 上執行，只讀訓練標註與各模型的折外分數。

單位：官方訓練灰階的 GT 模組（26,701 片；tools/make_split_gray4.py 的四折各留出一次，每片剛好被留出一次）。
- CNN（B、M11、C3e）：crops_rect 每片兩列（兩個略有位移的框），取兩列熱點機率的平均。列對到 GT 用 obj//2，
  並用框中心核對（距離 ≤ 板子邊長一半）；對不上就改用同影格最近的 GT 中心，次數記在 diag。
- VLM 兩臂：vlm_train_ir_gray.py 的 result.json 原始 z。
操作點：四折留出的正常板子分數合併，取第 b 大的正常分數當門檻（b＝四捨五入(比例×正常數)；主讀 0.2%，另報 0.1%、0.5%）。
門檻上同分的按比例計（期望值），所以每個打分者剛好放進 b 個正常。
讀數：觀測召回、實體平均召回（每片實體的觀測被抓到的比例，再對實體平均；runs/research_20261125/hot_entities_gtidx.json）、
抓到過半的實體數、各折實體平均召回、各航次的假警報、VLM 各臂對最佳 CNN 的逐實體單邊符號檢定、只被 VLM／只被 B 抓到過半的實體數。
判定（登記）：某一臂的實體平均召回比最佳 CNN 高 ≥0.10，且單邊符號檢定 p ≤0.025（兩臂各自，Bonferroni），才算明顯領先。
缺任何打分者就停（--allow-missing 只能看進度，輸出會標記不能判定）。

用法：python -I -B -X utf8 gray_gate_readout.py --code <ROOT>/code_releases/vlmhn-5bd76ec/src --out runs/research_20261202/gray4_readout.json
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

R = Path(sys.executable).parents[2]
CNN = {
    'B': {1: ('ir_rect_noctx_foldA', 12), 2: ('ir_rect_noctx_foldB', 12), 3: ('ir_rect_noctx_gray4_f3_s0', 12), 4: ('ir_rect_noctx_gray4_f4_s0', 12)},
    'M11': {1: ('ir_tg_t_foldA', 8), 2: ('ir_tg_t_foldB', 8), 3: ('ir_tg_t_gray4_f3_s0', 8), 4: ('ir_tg_t_gray4_f4_s0', 8)},
    'C3e': {1: ('ir_c3e_foldA', 12), 2: ('ir_c3e_foldB', 12), 3: ('ir_c3e_gray4_f3_s0', 12), 4: ('ir_c3e_gray4_f4_s0', 12)},
}
VLM = {'VLM_none': 'none', 'VLM_entity': 'entity'}
RATES = (0.001, 0.002, 0.005)
PRIMARY = 0.002
MARGIN, ALPHA = 0.10, 0.025


def sign_test(a, b):
    plus = sum(1 for e in a if a[e] > b[e] + 1e-9)
    minus = sum(1 for e in a if a[e] < b[e] - 1e-9)
    n = plus + minus
    p = sum(math.comb(n, i) for i in range(plus, n + 1)) / 2 ** n if n else 1.0
    return plus, minus, p


def readout(s, mods, ent, rate):
    import numpy as np
    keys = sorted(mods)
    norm = np.array([s[k] for k in keys if mods[k][0] == 0], np.float64)
    b = int(round(rate * len(norm)))
    t = float(np.sort(norm)[::-1][b - 1])
    above = int((norm > t).sum()); at = int((norm == t).sum()); frac = (b - above) / at

    def caught(v):
        return 1.0 if v > t else (frac if v == t else 0.0)
    obs = {k: caught(s[k]) for k in keys if mods[k][0] == 1}
    by_e = defaultdict(list); by_e_fold = {}
    for k, c in obs.items():
        by_e[ent[k]].append(c); by_e_fold[ent[k]] = mods[k][1]
    er = {e: float(np.mean(v)) for e, v in by_e.items()}
    fold_er = defaultdict(list)
    for e, v in er.items():
        fold_er[by_e_fold[e]].append(v)
    fp = Counter()
    for k in keys:
        if mods[k][0] == 0:
            c = caught(s[k])
            if c:
                fp[mods[k][2]] += c
    return {'b': b, 'thr': t, 'normals_at_thr': at, 'obs_recall': round(float(np.mean(list(obs.values()))), 4),
            'entity_recall': round(float(np.mean(list(er.values()))), 4), 'entities_half': int(sum(v >= 0.5 for v in er.values())),
            'n_entities': len(er), 'entity_recall_by_fold': {f: [round(float(np.mean(v)), 3), len(v)] for f, v in sorted(fold_er.items())},
            'fp_by_flight': {g: round(v, 2) for g, v in sorted(fp.items())}, 'entity_caught': er}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow-missing', action='store_true')
    a = ap.parse_args()
    out = R/a.out
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    sys.path.insert(0, a.code)
    import cv2
    import numpy as np
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    gt = load_train_gt(str(R/'data/train/9_16_train_set/train'), modalities=('IR',))
    split = {k: int(v) for k, v in json.loads((R/'data/derived/split_gray4.json').read_text(encoding='utf-8')).items()}
    groups = load_groups(str(R/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    ent = json.loads((R/'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
    mods, by_frame = {}, defaultdict(list)
    for k, objs in gt.items():
        st = Path(k).stem
        for j, o in enumerate(objs):
            if len(o['points']) >= 3 and o['label'] in ('hotspot', 'solar_panel'):
                p = np.array(o['points'], np.float32)
                mods[f'{st}|{j}'] = (int(o['label'] == 'hotspot'), split[st], groups.get(st, '?'), p.mean(0),
                                     math.sqrt(max(1.0, abs(cv2.contourArea(p)))))
                by_frame[st].append(j)
    hot = [m for m, v in mods.items() if v[0] == 1]
    if any(m not in ent for m in hot):
        raise SystemExit(f'{sum(m not in ent for m in hot)} hot modules have no entity')
    scores, diag, missing = {}, {}, []
    for name, folds in CNN.items():
        s, d = {}, {'fallback': 0, 'label_mismatch': 0}
        for f, (run, ep) in folds.items():
            dd = R/'runs/cls'/run
            pf = dd/f'val_probs_cls_ep{ep}.npy'
            if not pf.exists():
                missing.append(f'{name} fold {f} ({run} ep{ep})'); continue
            rows = json.loads((dd/'val_rows.json').read_text(encoding='utf-8'))['rows']
            pc = np.load(pf)[:, 1].astype(np.float64)
            if len(rows) != len(pc):
                raise SystemExit(f'{run}: {len(rows)} rows vs {len(pc)} probabilities')
            acc = defaultdict(list)
            for r, p in zip(rows, pc):
                st = Path(r['key']).stem
                if split.get(st) != f:
                    raise SystemExit(f'{run}: frame {st} is not in fold {f}')
                q = np.array([[float(v) for v in xy.split(',')] for xy in r['quad'].split(';')], np.float32).mean(0)
                key = f'{st}|{int(r["obj"]) // 2}'
                if key not in mods or np.linalg.norm(q - mods[key][3]) > 0.5 * mods[key][4]:
                    dist, jj = min((float(np.linalg.norm(q - mods[f'{st}|{j}'][3])), j) for j in by_frame[st])
                    if dist > 0.5 * mods[f'{st}|{jj}'][4]:
                        raise SystemExit(f'{run}: row {st} obj {r["obj"]} matches no GT module (nearest {dist:.1f} px)')
                    key = f'{st}|{jj}'; d['fallback'] += 1
                if int(r['label'] == 'hotspot') != mods[key][0]:
                    d['label_mismatch'] += 1
                acc[key].append(float(p))
            want = {m for m, v in mods.items() if v[1] == f}
            if set(acc) != want:
                raise SystemExit(f'{run}: covers {len(acc)} modules, fold {f} has {len(want)} (missing {len(want - set(acc))})')
            d[f'rows_per_module_f{f}'] = dict(Counter(len(v) for v in acc.values()))
            s.update({k: float(np.mean(v)) for k, v in acc.items()})
        if d['label_mismatch']:
            raise SystemExit(f'{name}: {d["label_mismatch"]} label mismatches')
        scores[name], diag[name] = s, d
    for name, arm in VLM.items():
        s = {}
        for f in (1, 2, 3, 4):
            p = R/f'runs/research_20261202/vlm_gray4/{arm}_f{f}_s0/result.json'
            if not p.exists():
                missing.append(f'{name} fold {f}'); continue
            res = json.loads(p.read_text(encoding='utf-8'))
            if int(res['args']['fold']) != f:
                raise SystemExit(f'{p}: fold {res["args"]["fold"]}')
            for iid, h, z in res['held']:
                k, j = iid.rsplit('|', 1); key = f'{Path(k).stem}|{j}'
                if mods[key][0] != int(h) or mods[key][1] != f:
                    raise SystemExit(f'{p}: {key} label/fold mismatch')
                s[key] = float(z)
            want = {m for m, v in mods.items() if v[1] == f}
            got = {key for key in s if mods[key][1] == f}
            if got != want:
                raise SystemExit(f'{p}: covers {len(got)} of {len(want)} fold-{f} modules')
        scores[name] = s
        diag[name] = {'train_seconds': None}
    if missing and not a.allow_missing:
        raise SystemExit('missing scorers: ' + '; '.join(missing))
    complete = [n for n, s in scores.items() if len(s) == len(mods)]
    res = {'n_modules': len(mods), 'n_hot': len(hot), 'n_normal': len(mods) - len(hot), 'n_entities': len(set(ent[m] for m in hot)),
           'missing': missing, 'decidable': not missing, 'diag': diag, 'readout': {}}
    for n in complete:
        res['readout'][n] = {str(r): readout(scores[n], mods, ent, r) for r in RATES}
    prim = str(PRIMARY)
    cnns = [n for n in CNN if n in complete]
    verdict = {}
    if cnns:
        best = max(cnns, key=lambda n: res['readout'][n][prim]['entity_recall'])
        for n in VLM:
            if n not in complete:
                continue
            A = res['readout'][n][prim]; Bst = res['readout'][best][prim]
            plus, minus, p = sign_test(A['entity_caught'], Bst['entity_caught'])
            diff = A['entity_recall'] - Bst['entity_recall']
            vb = A['entity_caught']; bb = res['readout']['B'][prim]['entity_caught'] if 'B' in complete else {}
            verdict[n] = {'best_cnn': best, 'diff': round(diff, 4), 'plus': plus, 'minus': minus, 'p_one_sided': round(p, 5),
                          'clearly_ahead': bool(diff >= MARGIN and p <= ALPHA and not missing),
                          'vlm_only_half': sum(1 for e in vb if vb[e] >= 0.5 and bb.get(e, 0) < 0.5),
                          'b_only_half': sum(1 for e in vb if vb[e] < 0.5 and bb.get(e, 0) >= 0.5)}
    res['verdict'] = verdict
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding='utf-8')
    show = {n: {r: {k: v for k, v in res['readout'][n][r].items() if k != 'entity_caught'} for r in res['readout'][n]} for n in res['readout']}
    print(json.dumps({'missing': missing, 'diag': diag, 'readout': show, 'verdict': verdict}, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
