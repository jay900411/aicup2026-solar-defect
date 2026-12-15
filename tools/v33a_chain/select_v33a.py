# v33a 的挑選規則（11/27 上傳、公開 0.8945678）：v17_a 群（bags_f0055.json 的 v17_a 拿掉名單）裡、現在仍是 v25 段 0 熱點的旗標中，
# 「2f 全航次三種子名次平均 <0.8」且「暗環分數 <8」的改成正常；其餘留下。輸出 v33a_sets.json（remove／keep，鍵＝影格|v5c 物件編號）。
import json, os, pathlib
WORK = pathlib.Path(os.environ.get('AICUP_WORK', str(pathlib.Path(__file__).resolve().parent.parent)))   # 含 v20/ 的工作根目錄
D = WORK / 'v20'; J = D / 'hn_r1'
rk = json.loads((J / 'arm2f_flag_rank.json').read_text(encoding='utf-8'))        # arm2f_seg0_uses.py：2f 三種子名次平均（1,052 個旗標內）
ring = json.loads((J / 'darkframe_out.json').read_text(encoding='utf-8'))['ring']  # darkframe_remote.py：暗環分數
objs = json.loads((J / 'seg0_objs_min.json').read_text(encoding='utf-8'))         # [影格, v5c 物件編號, 是否 v25 熱點]
flag = {f'{s}|{o}' for s, o, f in objs if f}


def norm(x):
    fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1]))
    return f'{pathlib.Path(fr).stem}|{int(o)}'


bags = {b['name']: b for b in json.loads((D / 'bags_f0055.json').read_text(encoding='utf-8'))['bags']}
v17a = [norm(x) for x in bags['v17_a']['remove']]
S = [k for k in v17a if k in flag]
remove = [k for k in S if rk[k] < 0.8 and ring[k]['score'] < 8]
keep = [k for k in S if k not in set(remove)]
assert len(S) == 124 and len(remove) == 70 and len(keep) == 54, (len(S), len(remove), len(keep))
out = J / os.environ.get('V33A_OUT', 'v33a_sets.check.json')
out.write_text(json.dumps({'remove': remove, 'keep': keep}), encoding='utf-8')
print('remove', len(remove), 'keep', len(keep), '->', out)
