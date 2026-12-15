"""灰階同尺比較用的四折切分（12/02 登記，docs/ops/experiments.md）：寫出 {影格: 折}，給 train_cls.py --protocol json
與 tools/vlm_train_ir_gray.py 共用。

- 折 1＝G04、折 2＝G02＋G03：和舊的 A、B 折相同，那兩折既有的 CNN 模型直接沿用。
- 舊 C 折（G01 與 8 個安靜航次）只用 3 個航次訓練；11/19 查到這種模型在沒看過的安靜航次上假警報多很多
  （B：G10 每千片 62 對 0），會偏袒預訓練過的 VLM。所以拆成兩半，每折的模型都用其餘 10 個以上航次訓練：
  折 3＝G01、G07、G10、G12；折 4＝G05、G06、G08、G09、G11。
已存在且內容相同就不動；內容不同就停（不覆寫）。

用法：python -I -B -X utf8 tools/make_split_gray4.py --groups <train_groups.csv> --out <split_gray4.json>
"""
import argparse
import csv
import json
from pathlib import Path

FOLD = {'G04': 1, 'G02': 2, 'G03': 2, 'G01': 3, 'G07': 3, 'G10': 3, 'G12': 3, 'G05': 4, 'G06': 4, 'G08': 4, 'G09': 4, 'G11': 4}


def build(groups_csv):
    with open(groups_csv, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        g = r['group'].strip()
        if g not in FOLD:
            raise SystemExit(f'unknown group {g!r}')
        fr = r['frame_id'].strip()
        if fr in out:
            raise SystemExit(f'duplicate frame {fr}')
        out[fr] = FOLD[g]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    m = build(a.groups)
    counts = {k: sum(1 for v in m.values() if v == k) for k in sorted(set(FOLD.values()))}
    out = Path(a.out)
    if out.exists():
        if json.loads(out.read_text(encoding='utf-8')) != m:
            raise SystemExit(f'{out} exists with different content; refusing to overwrite')
        print('split exists, identical', len(m), counts)
        return
    out.write_text(json.dumps(m, sort_keys=True), encoding='utf-8')
    print('wrote', out, len(m), counts)


if __name__ == '__main__':
    main()
