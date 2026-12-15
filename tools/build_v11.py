"""本機組裝下一版（v11）：讀 11/10 三份的公開分項，照 docs/ops/submissions.md「2026-11-11 下一版的產製規則」決定組合，
只用集合運算組裝，逐項核對並跑官方檢查。也可以先把所有組合都組過一次（--dry-run-all），確認每個分支都產得出來。

用法：
  python3 -I tools/build_v11.py --upload-dir <上傳資料夾> --kit-dir <官方評分套件> --results <results.json>
  python3 -I tools/build_v11.py --upload-dir <上傳資料夾> --kit-dir <官方評分套件> --dry-run-all <暫存資料夾>
results.json：{"v10_crackA": {"total": …, "f1_tiou": …, "f1_text": …, "hotspot": …, "normal": …, "crack": …}, …}（三份）
上傳資料夾要有 v5c、v9a、v9b、v9d 與 11/10 三份的 submission.json，MD5 必須等於登記值。
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.v11_plan import (CRACK_ORDER, FILES, SIZES, check_results, choose_crack, choose_hotspot, compose,  # noqa: E402
                            diff_positions, hotspot_menu, sensitivity, solve_bands)

KNOWN = dict(G=1215, base_pred=545, base_score=0.42939, v9b_score=0.50301, v9d_score=0.47073)
CRACK_BASE = 0.53727
MD5 = {'v5c': 'a979faa6136919ce1daebede5cd9d4fa', 'v9a': '1fb50dcfe6fd533470428a13361139ae',
       'v9b': 'ec4970fcd29c57a200a8029e658d7d8c', 'v9d': '9e4782c3f694eaac115f3d465fd8fe9d',
       'v10_crackA': 'e0ad7865447fc1fc13d96a940d450738', 'v10_vlm2_crackB': 'd073c462c4df98999e165fbb7fb79391',
       'v10_vlm_gate_cnn_crackC': '18637278fad5b21f8289080c14b06c1f'}
CRACK_SOURCE = {'none': 'v5c', 'A': FILES[0], 'B': FILES[1], 'C': FILES[2]}
CRACK_SIZES = {'A': 22, 'B': 30, 'C': 75}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf-8')


def part(sub, mod):
    return {k: v for k, v in sub.items() if k.startswith(f'test/{mod}/')}


def require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def flips(a, b, positions, before, after, what):
    for k, i in positions:
        x, y = a[k][i], b[k][i]
        require(x['label'] == before and y['label'] == after and x['points'] == y['points'],
                f'{what}: {k}:{i} is not a clean {before} -> {after} change')


class Sources:
    """讀入並核對所有來源檔，推出各集合：v9a／v9b／v9d、vlm2、dis、裂縫 A／B／C。"""

    def __init__(self, up):
        self.src = {}
        for name, md5 in MD5.items():
            blob = (up/name/'submission.json').read_bytes()
            require(hashlib.md5(blob).hexdigest() == md5, f'{name}: MD5 is not the registered one')
            self.src[name] = json.loads(blob.decode('utf-8'))
        v5c = self.v5c = self.src['v5c']; f1, f2, f3 = (self.src[f] for f in FILES)
        keys = set(v5c)
        require(all(set(s) == keys for s in self.src.values()), 'image keys differ between sources')
        require(set(part(v5c, 'EO')) | set(part(v5c, 'IR')) == keys, 'keys are not all EO or IR')
        ir, eo = (lambda s: part(s, 'IR')), (lambda s: part(s, 'EO'))
        self.bands = {}
        for b in ('v9a', 'v9b', 'v9d'):
            pos = diff_positions(ir(v5c), ir(self.src[b]))
            require(len(pos) == SIZES[b] and not diff_positions(eo(v5c), eo(self.src[b])), f'{b}: unexpected changes')
            flips(v5c, self.src[b], pos, 'solar_panel', 'hotspot', b)
            require(all(f1[k][i] == self.src[b][k][i] for k, i in pos), f'{b}: v10 objects differ from the band file')
            self.bands[b] = pos
        union = self.bands['v9a'] | self.bands['v9b'] | self.bands['v9d']
        require(len(union) == SIZES['v9a'] + SIZES['v9b'] + SIZES['v9d'], 'v9 bands overlap')
        require(diff_positions(ir(v5c), ir(f1)) == union, 'v10 IR is not v5c plus the three bands')
        self.vlm2 = diff_positions(ir(f1), ir(f2))
        require(len(self.vlm2) == SIZES['vlm2'] and not (self.vlm2 & union), 'vlm2 set is wrong')
        flips(f1, f2, self.vlm2, 'solar_panel', 'hotspot', 'vlm2')
        self.dis = diff_positions(ir(f1), ir(f3))
        require(len(self.dis) == SIZES['dis'] and self.dis <= self.bands['v9a'] | self.bands['v9b'], 'dis set is wrong')
        require(len(self.dis & self.bands['v9a']) == SIZES['dis_v9a'] and len(self.dis & self.bands['v9b']) == SIZES['dis_v9b'],
                'dis split between v9a and v9b is not 38/90')
        flips(f1, f3, self.dis, 'hotspot', 'solar_panel', 'dis')
        require(all(f3[k][i] == v5c[k][i] for k, i in self.dis), 'removed objects differ from v5c')
        self.cracks = {}
        for c in ('A', 'B', 'C'):
            s = self.src[CRACK_SOURCE[c]]
            pos = diff_positions(eo(v5c), eo(s))
            require(len(pos) == CRACK_SIZES[c], f'crack set {c} has {len(pos)} changes')
            flips(v5c, s, pos, 'solar_panel', 'crack', f'crack {c}')
            self.cracks[c] = pos
        require(self.cracks['A'] <= self.cracks['B'] <= self.cracks['C'], 'crack sets are not nested')

    def build(self, ops, crack):
        """回傳 (新提交, 預期的 IR 變動集合)。以第 1 份（v10＋A）為底。"""
        v5c, f1, f2 = self.v5c, self.src[FILES[0]], self.src[FILES[1]]
        over, removed = {}, set()
        if '-v9a' in ops:
            removed |= self.bands['v9a']
        if '-dis' in ops:
            removed |= self.dis
        over.update({(k, i): v5c[k][i] for k, i in removed})
        if '+vlm2' in ops:
            over.update({(k, i): f2[k][i] for k, i in self.vlm2})
        eo_src = self.src[CRACK_SOURCE[crack]]
        eo_diff = diff_positions(part(f1, 'EO'), part(eo_src, 'EO'))
        over.update({(k, i): eo_src[k][i] for k, i in eo_diff})
        new = compose(f1, over)
        expected_ir = removed | (self.vlm2 if '+vlm2' in ops else set())
        require(diff_positions(part(f1, 'IR'), part(new, 'IR')) == expected_ir, f'{ops}: IR changes are not the expected sets')
        flips(f1, new, removed, 'hotspot', 'solar_panel', f'{ops} removal')
        if '+vlm2' in ops:
            flips(f1, new, self.vlm2, 'solar_panel', 'hotspot', f'{ops} vlm2')
        require(part(new, 'EO') == part(eo_src, 'EO'), f'crack {crack}: EO is not the chosen source')
        return new


def official_check(path, kit):
    chk = subprocess.run([sys.executable, '-I', str(kit/'make_submission.py'), '--check', str(path),
                          '--test-images', str(kit/'test_images.csv')], capture_output=True, text=True)
    require(chk.returncode == 0, f'official check failed for {path}\n{chk.stdout}{chk.stderr}')


def counts(sub):
    labels = [o['label'] for objs in sub.values() for o in objs]
    return {'hotspot': labels.count('hotspot'), 'crack': labels.count('crack')}


def dry_run_all(srcs, kit, tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    dummy = {'P10': 1354, 'T10': 600.0, 'v9a': 50.0, 'vlm2': 100.0, 'dis': 40.0}  # 只用來取得組合清單，命中數不影響組裝
    rows = []
    for opt in hotspot_menu(dummy, G=KNOWN['G']):
        for crack in CRACK_ORDER:
            new = srcs.build(opt['ops'], crack)
            c = counts(new)
            require(c['hotspot'] == opt['pred'], f"{opt['name']}: {c['hotspot']} hotspots, expected {opt['pred']}")
            require(c['crack'] == 56 + CRACK_SIZES.get(crack, 0), f'crack {crack}: {c["crack"]} cracks')
            path = tmp/f"dry_{opt['name']}_{crack}.json"
            path.write_bytes(dump(new)); official_check(path, kit)
            rows.append({'hotspot_option': opt['name'], 'crack_option': crack, 'n_hotspot': c['hotspot'], 'n_crack': c['crack'],
                         'md5': hashlib.md5(path.read_bytes()).hexdigest()})
            path.unlink()
    return rows


def decide_and_build(srcs, kit, results, up):
    check_results(results)
    s = solve_bands(results, **KNOWN)
    menu = hotspot_menu(s, G=KNOWN['G'])
    hot = choose_hotspot(menu)
    crack, crack_values = choose_crack(results, base=CRACK_BASE)
    sens = sensitivity(results, KNOWN)  # 寫檔之前把所有決策都算完
    new = srcs.build(hot['ops'], crack)
    c = counts(new)
    require(c['hotspot'] == hot['pred'], 'hotspot count does not match the chosen option')
    dest = up/'v11'/'submission.json'
    require(not dest.exists(), f'refusing to overwrite {dest}')
    dest.parent.mkdir(parents=True)
    staged = dest.with_suffix('.staged.json')
    staged.write_bytes(dump(new))
    try:
        official_check(staged, kit)
    except SystemExit:
        staged.unlink(); dest.parent.rmdir(); raise
    staged.rename(dest)
    data = dest.read_bytes()
    normal = results[FILES[0]]['normal']
    total = 0.7 * (hot['score'] + normal + crack_values[crack]) / 3 + 0.3
    return {'hits': {b: round(s[b], 1) for b in ('v9a', 'vlm2', 'dis')},
            'hit_rates': {b: round(s[b] / SIZES[b], 3) for b in ('v9a', 'vlm2', 'dis')},
            'break_even_at_v10': round(results[FILES[0]]['hotspot'] / 2, 3),
            'menu': [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items() if k != 'ops'}
                     for o in sorted(menu, key=lambda o: -o['score'])],
            'hotspot_choice': hot['name'], 'sensitivity_G±10%': sens,
            'stable_under_G±10%': all(r['choice'] == hot['name'] for r in sens),
            'crack_values': crack_values, 'crack_choice': crack, 'counts': c,
            'predicted': {'hotspot': round(hot['score'], 5), 'crack': crack_values[crack], 'normal≈v10': normal,
                          'total': round(total, 5)},
            'path': str(dest), 'bytes': len(data), 'md5': hashlib.md5(data).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upload-dir', type=pathlib.Path, required=True)
    ap.add_argument('--kit-dir', type=pathlib.Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--results', type=pathlib.Path)
    g.add_argument('--dry-run-all', type=pathlib.Path)
    a = ap.parse_args()
    srcs = Sources(a.upload_dir)
    if a.dry_run_all:
        out = dry_run_all(srcs, a.kit_dir, a.dry_run_all)
    else:
        out = decide_and_build(srcs, a.kit_dir, json.loads(a.results.read_text(encoding='utf-8')), a.upload_dir)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
