"""比較兩份提交檔的航段覆蓋（2026-11-25）：改動前有異常預測、改動後整段變 0 的「航段型態／大航段 × 模態 × 標籤」會讓本程式以 1 結束。

用法：
  python3 -I tools/coverage_check.py --before <底版 submission.json> --after <新 submission.json> \
      [--segments docs/ops/test_segments.json] [--allow type:G07:EO:crack ...] [--big 10]
--allow 的格式：type:<型態>:<模態>:<標籤> 或 seg:<航段編號>:<模態>:<標籤>，用在刻意拿光某一段的量測檔。
減少超過八成但沒歸零的，只列警告。說明見 src/spkit/coverage_guard.py。
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from spkit.coverage_guard import Segments, big_drops, check  # noqa: E402


def parse_key(s):
    kind, a, mod, lab = s.split(':')
    return (kind, int(a) if kind == 'seg' else a, mod, lab)


def fmt(k):
    return ':'.join(map(str, k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--before', type=pathlib.Path, required=True)
    ap.add_argument('--after', type=pathlib.Path, required=True)
    ap.add_argument('--segments', type=pathlib.Path, default=ROOT/'docs/ops/test_segments.json')
    ap.add_argument('--allow', nargs='*', default=[])
    ap.add_argument('--big', type=int, default=10)
    a = ap.parse_args()
    segs = Segments.from_file(a.segments)
    before = json.loads(a.before.read_text(encoding='utf-8'))
    after = json.loads(a.after.read_text(encoding='utf-8'))
    lost, table = check(before, after, segs, allow=[parse_key(x) for x in a.allow], big=a.big)
    print(json.dumps({'lost': [fmt(k) for k in lost], 'big_drop_warnings': [fmt(k) for k in big_drops(table)],
                      'changes': {fmt(k): v for k, v in table.items()}}, ensure_ascii=False))
    sys.exit(1 if lost else 0)


if __name__ == '__main__':
    main()
