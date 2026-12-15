"""v39a → v49b 的「67 → 29」（12/03 灰階 VLM 補熱點；規則見 submissions.md「2026-12-03 組好：v49b」一節：排除先前 Public 量測判定多半是錯的候選）。

67 個＝灰階 VLM 全量模型（`aicup_solar_gray_examples_v1`）在 v39a 上「是 > 否」的只新增候選
（5090：runs/research_20261203/gray_vlm_field/aicup_solar_gray_examples_v1/delivery_add_only/submission.json）。從中拿掉：
  (a) 和 v19_reshoot35 相對 v17_geoEO 新增的 35 個熱點同一個模組的（11/19 公開實測 h≈0）——預期 31 個；
  (b) 和 v20_gray7_irfrag 相對 v17_geoEO 改回正常的 7 個熱點同一個模組的（同一片模組、同一取景的其他視角）——預期 7 個。
「同一個模組」＝同一張影像、框中心距離 ≤ 0.5 × 框的短邊（同 tools/color_vlm_newboards.py 的 same_module）。剩下 29 個寫成
tools/compose_additions.py 的物件檔（{note, positions, objects}，物件取自 67 個的檔，含成因句）。

  python3 -I -B tools/final_chain/v49b_filter_67.py --upload <UPLOAD> --cand67 <67 個的 submission.json> --out <物件檔>
  python3 -I tools/compose_additions.py --base <UPLOAD>/v39a_v35d_plus_v38c_seg0boxes/submission.json \
      --base-md5 175588b7494a20e66cf10364f2b77a5b --objects <物件檔> --label hotspot --kit-dir $AICUP_WORK/kit --out <新資料夾>/submission.json
  # 輸出 MD5 應為 54894c119b7405580ecb40de7500961f（v49b_v39a_plus_gray_vlm_add29）
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from color_vlm_newboards import additions, need, same_module  # noqa: E402

MD5 = {'v39a_v35d_plus_v38c_seg0boxes': '175588b7494a20e66cf10364f2b77a5b', 'v17_geoEO': '993a193efdaebf443183b94a7eef814a',
       'v19_reshoot35': '7030ee1dad0a2a36709dfdbc9f01a16b', 'v20_gray7_irfrag': '0aec9fa424b3f897080803534f69157c'}
CAND67_SHA256 = 'c064bfd2472af53aef42db196bf312fc98b8cf2b8560b5fb5247df0360c37eae'


def load(path, md5=None, sha256=None):
    raw = Path(path).read_bytes()
    if md5: need(hashlib.md5(raw).hexdigest() == md5, f'MD5 mismatch: {path}')
    if sha256: need(hashlib.sha256(raw).hexdigest() == sha256, f'SHA-256 mismatch: {path}')
    return json.loads(raw)


def hot(o): return o.get('label') == 'hotspot' and len(o.get('points', [])) >= 2


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--upload', type=Path, required=True); ap.add_argument('--cand67', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    need(not a.out.exists(), 'output exists; never overwrite')
    doc = {k: load(a.upload/k/'submission.json', md5=v) for k, v in MD5.items()}
    base, v17, v19, v20 = (doc[k] for k in MD5)
    cand = load(a.cand67, sha256=CAND67_SHA256)
    add = additions(base, cand)
    need(len(add) == 67, f'expected 67 additions, got {len(add)}')
    # (a) v19 相對 v17 新增的熱點（兩份物件清單逐項對齊）
    need(set(v17) == set(v19) and all(len(v17[k]) == len(v19[k]) for k in v17), 'v17 / v19 object lists are not aligned')
    rs = [(k, o) for k in v19 for o17, o in zip(v17[k], v19[k]) if hot(o) and not hot(o17)]
    need(len(rs) == 35, f'expected 35 v19 additions, got {len(rs)}')
    # (b) v17 的熱點在 v20 改回正常：v20 同模組只有正常框、沒有熱點（v20 另刪了 IR 碎框，所以用位置比對、不用編號）
    back = [(k, o) for k in v17 for o in v17[k] if hot(o) and not any(hot(p) and same_module(o, p) for p in v20.get(k, []))
            and any(p.get('label') == 'solar_panel' and same_module(o, p) for p in v20.get(k, []))]
    need(len(back) == 7, f'expected 7 boxes changed back in v20, got {len(back)}')
    def hits(ref):
        return {(k, i) for k, i in add for rk, ro in ref if rk == k and same_module(base[k][i], ro)}
    ha, hb = hits(rs), hits(back)
    need(len(ha) == 31 and len(hb) == 7 and not (ha & hb), f'expected 31 + 7 disjoint exclusions, got {len(ha)} + {len(hb)} (overlap {len(ha & hb)})')
    keep = [p for p in add if p not in ha | hb]
    need(len(keep) == 29, f'expected 29 kept, got {len(keep)}')
    objs = {}
    for k, i in keep: objs.setdefault(k, {})[str(i)] = cand[k][i]
    out = dict(note='v49b：灰階 VLM（aicup_solar_gray_examples_v1）在 v39a 上「是 > 否」的 67 個，拿掉和 v19_reshoot35 新增 35 個同模組的 31 個、'
                    '和 v20_gray7_irfrag 改回正常 7 個同模組的 7 個，剩 29 個（tools/final_chain/v49b_filter_67.py）',
               positions=[[k, i] for k, i in keep], objects=objs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(additions=len(add), excluded_reshoot=len(ha), excluded_changed_back=len(hb), kept=len(keep), frames=len(objs), out=str(a.out))))


if __name__ == '__main__':
    main()
