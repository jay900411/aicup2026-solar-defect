"""文字斷崖檢查：數一份提交檔裡每個成因類別有幾個物件，分偽彩色 IR／灰階 IR／EO（可再分航段）。

為什麼要這支：F1_TEXT 占總分 0.3。kit 第 7 節（`kit_metric.text_score`）對正確答案裡出現的每個成因類別，
算我們「位置配對到」該類物件的成因句平均相似度，再取調和平均；只要一類沒有任何配對、或平均相似度 ≤0，
文字分就整個歸零（「文字斷崖」）。類別以正確答案為準：我們的句子屬於哪類不決定有沒有配對，但決定相似度——
某類句子我們幾乎不寫，配對到那類答案時用的就是別類的句子，相似度可能很低。所以這裡的計數是間接指標：
上傳前看每類句子有多少、集中在哪些影像，避免最終檔某一類太少或整類消失。
這支工具只讀提交檔與測試影像的像素，不讀答案、不改提交檔。

用法：
  python tools/check_text_cliff.py --sub v16_b=<ROOT>/handover_20261116/uploads/v16_b/submission.json \
      [--compare v16_a=<ROOT>/handover_20261116/uploads/v16_a/submission.json] \
      [--root <ROOT>] [--segments <ROOT>/runs/explore/test_segments.json] [--min-per-cat 15] \
      --out <ROOT>/outputs/text_cliff/v16_b.md [--force]
  - 成因類別：spkit.text.reason_rules.reason_category(label, reason)，六類順序 = ALL_CATS（和 assemble.py 相同）。
  - 偽彩色／灰階：spkit.data.ironbow.is_colored。沒給 --root 也沒有 SP_ROOT 時跳過判斷，IR 只出一欄，表照樣印。
  - 航段：只讀全隊用的 test_segments.json（[{seg, frames: [影格名 test_001, ...]}]），不自己定義段，沒給就不分段。
  - 標紅：適用欄（熱點四類看偽彩色 IR 與灰階 IR，裂縫兩類看 EO）物件數 < --min-per-cat。
  - 明細：適用欄物件數 1～--min-per-cat（含）的，列出全部物件（影像 key、物件序號、偽彩色／灰階／EO、航段）。
對應：behavior-spec B18；backlog「私有集風險清單」；submissions.md 11/16 v16_a／v16_b。
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from spkit.assemble import frame_of  # noqa: E402
from spkit.text.reason_rules import ALL_CATS, CRACK_CATS, HOTSPOT_CATS, reason_category  # noqa: E402

ANOMALY = ('hotspot', 'crack')
MOD_NAME = {'IR_color': '偽彩色 IR', 'IR_gray': '灰階 IR', 'IR': 'IR（未判色）', 'EO': 'EO'}
TEST_IMAGE_DIR = pathlib.Path('data/test/9_30_test_set')  # 相對 <ROOT>；key 形如 test/IR/image/test_001.jpg


def load_json_strict(path: pathlib.Path):
    """讀 JSON；重複 key、NaN／Infinity 一律拒絕（不靜默補值）。"""
    def no_dup(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f'{path}: 重複 key {k!r}')
            d[k] = v
        return d

    def no_const(c):
        raise ValueError(f'{path}: 非有限值 {c}')
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8'), object_pairs_hook=no_dup, parse_constant=no_const)


def check_submission(sub, name: str) -> Dict[str, List[dict]]:
    """sub: {key: [{label, points, reason?}]}。異常物件（hotspot／crack）必須有非空白 reason，否則拒絕。"""
    if not isinstance(sub, dict):
        raise ValueError(f'{name}: 提交檔最外層要是 dict')
    for k, objs in sub.items():
        if not isinstance(objs, list):
            raise ValueError(f'{name}: {k} 的值不是 list')
        for i, o in enumerate(objs):
            if o.get('label') in ANOMALY and not str(o.get('reason') or '').strip():
                raise ValueError(f'{name}: {k} 第 {i} 個物件（{o.get("label")}）沒有 reason')
    return sub


def modality(key: str) -> str:
    """'EO' 或 'IR'，由 key 的路徑段判斷（test/IR/image/... 或 test/EO/image/...）。"""
    parts = key.split('/')
    if 'IR' in parts:
        return 'IR'
    if 'EO' in parts:
        return 'EO'
    raise ValueError(f'看不出模態：{key}')


def detect_colored(root: pathlib.Path, keys, image_dir: Optional[pathlib.Path] = None) -> Dict[str, bool]:
    """對每個 IR key 讀影像跑 is_colored。回傳 {key: True=偽彩色}。影像不存在就報錯（不猜）。"""
    import cv2
    from spkit.data.ironbow import is_colored
    base = image_dir if image_dir is not None else root / TEST_IMAGE_DIR
    out = {}
    for k in sorted(keys):
        p = base / k
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # (H, W, 3) uint8 BGR
        if img is None:
            raise FileNotFoundError(f'讀不到 IR 影像：{p}')
        out[k] = bool(is_colored(img))
    return out


def load_segments(path: pathlib.Path) -> Dict[str, str]:
    """全隊用的 test_segments.json：[{seg, frames: [影格名]}] → {影格名: 段名字串}。同一影格出現在兩段就拒絕。"""
    seg_of = {}
    for sg in load_json_strict(path):
        for f in sg['frames']:
            if f in seg_of:
                raise ValueError(f'{path}: 影格 {f} 同時在段 {seg_of[f]} 和段 {sg["seg"]}')
            seg_of[f] = str(sg['seg'])
    return seg_of


def collect(sub: Dict[str, List[dict]], colored: Optional[Dict[str, bool]] = None,
            seg_of: Optional[Dict[str, str]] = None) -> List[dict]:
    """把每個異常物件攤成一列：{key, idx（該影像 list 內的序號，從 0 起）, label, cat, col, seg}。
    col：EO／IR_color／IR_gray（colored 為 None 時 IR 一律記 'IR'）。seg：seg_of 為 None 時是 None，查不到是 '未分段'。"""
    rows = []
    for k in sorted(sub):
        m = modality(k)
        if m == 'IR' and colored is not None:
            if k not in colored:
                raise ValueError(f'沒有判色結果：{k}')
            m = 'IR_color' if colored[k] else 'IR_gray'
        seg = None if seg_of is None else seg_of.get(frame_of(k), '未分段')
        for i, o in enumerate(sub[k]):
            if o.get('label') not in ANOMALY:
                continue
            rows.append({'key': k, 'idx': i, 'label': o['label'], 'cat': reason_category(o['label'], o['reason']),
                         'col': m, 'seg': seg})
    return rows


def columns(has_color: bool) -> Tuple[str, ...]:
    return ('IR_color', 'IR_gray', 'EO') if has_color else ('IR', 'EO')


def applicable(cat: str, col: str) -> bool:
    """熱點類只在 IR 欄有意義、裂縫類只在 EO 欄（kit 的熱點標在 IR、裂縫標在 EO）。"""
    return (cat in HOTSPOT_CATS and col != 'EO') or (cat in CRACK_CATS and col == 'EO')


def count(rows: List[dict], field: str) -> collections.Counter:
    """Counter[(cat, rows[i][field])] → 物件數。"""
    return collections.Counter((r['cat'], r[field]) for r in rows)


def seg_names(rows_list: List[List[dict]]) -> List[str]:
    """出現過的段名，數字段依數值排序，'未分段' 放最後。"""
    names = {r['seg'] for rows in rows_list for r in rows if r['seg'] is not None}

    def key(s):
        return (1, math.inf, s) if s == '未分段' else ((0, int(s), s) if s.lstrip('-').isdigit() else (0, math.inf, s))
    return sorted(names, key=key)


def _cell(n: int, flag: bool) -> str:
    return f'🔴 **{n}**' if flag else str(n)


def table(rows: List[dict], has_color: bool, min_per_cat: int) -> Tuple[str, List[Tuple[str, str, int]]]:
    """回傳（Markdown 表, 標紅清單 [(cat, col, n)]）。不適用的格子若是 0 印「—」。"""
    cols = columns(has_color)
    c = count(rows, 'col')
    lines = ['| 成因類別 | ' + ' | '.join(MOD_NAME[x] for x in cols) + ' | 合計 |',
             '|---|' + '---:|' * (len(cols) + 1)]
    flags = []
    for cat in ALL_CATS:
        cells = []
        for col in cols:
            n = c[(cat, col)]
            if applicable(cat, col):
                f = n < min_per_cat
                if f:
                    flags.append((cat, col, n))
                cells.append(_cell(n, f))
            else:
                cells.append(str(n) if n else '—')
        total = sum(c[(cat, col)] for col in cols)
        lines.append(f'| {cat} | ' + ' | '.join(cells) + f' | {_cell(total, total == 0)} |')
    tot = [sum(c[(cat, col)] for cat in ALL_CATS) for col in cols]
    lines.append('| **合計** | ' + ' | '.join(map(str, tot)) + f' | {sum(tot)} |')
    return '\n'.join(lines), flags


def seg_table(rows: List[dict], segs: List[str]) -> str:
    """成因類別 × 航段的物件數（各段的 IR、EO 合計）。"""
    c = count(rows, 'seg')
    lines = ['| 成因類別 | ' + ' | '.join(f'段 {s}' if s != '未分段' else s for s in segs) + ' |',
             '|---|' + '---:|' * len(segs)]
    for cat in ALL_CATS:
        lines.append(f'| {cat} | ' + ' | '.join(str(c[(cat, s)]) for s in segs) + ' |')
    return '\n'.join(lines)


def detail(rows: List[dict], has_color: bool, min_per_cat: int) -> str:
    """適用欄物件數在 1～min_per_cat（含）的 (類別, 欄)：列出全部物件。"""
    c = count(rows, 'col')
    out = []
    for cat in ALL_CATS:
        for col in columns(has_color):
            n = c[(cat, col)]
            if not applicable(cat, col) or not (0 < n <= min_per_cat):
                continue
            out.append(f'\n**{cat} × {MOD_NAME[col]}：{n} 個**\n')
            seg_col = any(r['seg'] is not None for r in rows)
            out.append('| 影像 key | 物件序號 | 欄 |' + (' 段 |' if seg_col else ''))
            out.append('|---|---:|---|' + ('---|' if seg_col else ''))
            for r in sorted((r for r in rows if r['cat'] == cat and r['col'] == col), key=lambda r: (r['key'], r['idx'])):
                out.append(f"| `{r['key']}` | {r['idx']} | {MOD_NAME[r['col']]} |" + (f" {r['seg']} |" if seg_col else ''))
    return '\n'.join(out) if out else '（沒有物件數在 1～門檻之間的類別）'


def diff_table(rows_a: List[dict], rows_b: List[dict], name_a: str, name_b: str, has_color: bool,
               segs: Optional[List[str]]) -> str:
    """name_b 減 name_a 的物件數差（每類 × 欄，有航段時再加每類 × 段）。"""
    cols = columns(has_color)
    ca, cb = count(rows_a, 'col'), count(rows_b, 'col')
    sign = lambda d: f'+{d}' if d > 0 else str(d)  # noqa: E731
    lines = [f'| 成因類別（{name_b} − {name_a}） | ' + ' | '.join(MOD_NAME[x] for x in cols) + ' | 合計 |',
             '|---|' + '---:|' * (len(cols) + 1)]
    for cat in ALL_CATS:
        ds = [cb[(cat, col)] - ca[(cat, col)] for col in cols]
        lines.append(f'| {cat} | ' + ' | '.join(map(sign, ds)) + f' | {sign(sum(ds))} |')
    if segs:
        sa, sb = count(rows_a, 'seg'), count(rows_b, 'seg')
        lines += ['', f'| 成因類別（{name_b} − {name_a}） | ' + ' | '.join(f'段 {s}' if s != '未分段' else s for s in segs) + ' |',
                  '|---|' + '---:|' * len(segs)]
        for cat in ALL_CATS:
            lines.append(f'| {cat} | ' + ' | '.join(sign(sb[(cat, s)] - sa[(cat, s)]) for s in segs) + ' |')
    return '\n'.join(lines)


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def parse_named(s: str) -> Tuple[str, pathlib.Path]:
    """'名稱=路徑' → (名稱, 路徑)；沒有 '=' 時名稱取上一層資料夾名。"""
    if '=' in s:
        n, p = s.split('=', 1)
        return n, pathlib.Path(p)
    p = pathlib.Path(s)
    return p.parent.name or p.stem, p


def run(subs: List[Tuple[str, pathlib.Path]], root: Optional[pathlib.Path], out: pathlib.Path,
        segments: Optional[pathlib.Path] = None, min_per_cat: int = 15, force: bool = False,
        image_dir: Optional[pathlib.Path] = None) -> dict:
    """主函式。subs[0] 是主要檔，subs[1]（若有）是對照檔，差異 = subs[0] − subs[1]。
    回傳 {'out', 'md5', 'n_objects': {名稱: 異常物件數}, 'flags': {名稱: [(cat, col, n)]}, 'colored': bool, 'segmented': bool}。"""
    out = pathlib.Path(out)
    if out.exists() and not force:
        raise SystemExit(f'輸出已存在：{out}（要覆寫加 --force）')
    docs = {n: check_submission(load_json_strict(p), n) for n, p in subs}
    colored = None
    if root is not None:
        ir_keys = {k for d in docs.values() for k in d if modality(k) == 'IR'}
        colored = detect_colored(pathlib.Path(root), ir_keys, image_dir)
    seg_of = load_segments(segments) if segments else None
    rows = {n: collect(docs[n], colored, seg_of) for n, _ in subs}
    segs = seg_names(list(rows.values())) if seg_of is not None else None
    has_color = colored is not None

    md = ['# 文字斷崖檢查', '',
          f'- 門檻 `--min-per-cat {min_per_cat}`：熱點四類看偽彩色 IR 與灰階 IR，裂縫兩類看 EO；< 門檻標 🔴，合計 0 也標 🔴。',
          '- 成因類別：`reason_category(label, reason)`，六類順序 = `ALL_CATS`。'
          + ('偽彩色判斷：`is_colored`。' if has_color else '**沒有 --root：沒判偽彩色／灰階，IR 只出一欄。**'),
          '- 航段：' + (f'`{segments.name}`（段定義）。' if seg_of is not None else '沒給 `--segments`，不分段。')]
    for n, p in subs:
        md.append(f'- `{n}`：SHA-256 前 8 碼 `{sha256_file(p)[:8]}`，異常物件 {len(rows[n])} 個')
    flags = {}
    for n, _ in subs:
        t, flags[n] = table(rows[n], has_color, min_per_cat)
        md += ['', f'## {n}', '', t]
        if segs:
            md += ['', f'### {n}：成因類別 × 航段', '', seg_table(rows[n], segs)]
        md += ['', f'### {n}：物件數 ≤ {min_per_cat} 的類別，全部物件', detail(rows[n], has_color, min_per_cat)]
    if len(subs) >= 2:
        (na, _), (nb, _) = subs[1], subs[0]
        md += ['', f'## 差異：{nb} − {na}', '', diff_table(rows[na], rows[nb], na, nb, has_color, segs)]
    text = '\n'.join(md) + '\n'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return {'out': str(out), 'md5': hashlib.md5(text.encode('utf-8')).hexdigest(),
            'n_objects': {n: len(r) for n, r in rows.items()}, 'flags': flags,
            'colored': has_color, 'segmented': seg_of is not None,
            'sha8': {n: sha256_file(p)[:8] for n, p in subs}}


def main(argv=None):
    ap = argparse.ArgumentParser(description='文字斷崖檢查（behavior-spec B18）')
    ap.add_argument('--sub', required=True, help='主要提交檔，名稱=路徑')
    ap.add_argument('--compare', help='對照提交檔，名稱=路徑；差異 = --sub − --compare')
    ap.add_argument('--root', type=pathlib.Path, default=None, help='<ROOT>；不給就讀 SP_ROOT，兩者都沒有就不判偽彩色')
    ap.add_argument('--image-dir', type=pathlib.Path, default=None, help='影像根目錄（預設 <ROOT>/data/test/9_30_test_set）')
    ap.add_argument('--segments', type=pathlib.Path, default=None, help='全隊用的 test_segments.json')
    ap.add_argument('--min-per-cat', type=int, default=15)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    root = a.root or (pathlib.Path(os.environ['SP_ROOT']) if os.environ.get('SP_ROOT') else None)
    subs = [parse_named(a.sub)] + ([parse_named(a.compare)] if a.compare else [])
    r = run(subs, root, a.out, a.segments, a.min_per_cat, a.force, a.image_dir)
    fl = '；'.join(f'{n} 標紅 {len(f)} 格' for n, f in r['flags'].items())
    ins = '、'.join(f'{n}({r["sha8"][n]}) {r["n_objects"][n]} 個' for n in r['n_objects'])
    print(f'text_cliff：{ins}；判色={"是" if r["colored"] else "否"}、分段={"是" if r["segmented"] else "否"}；'
          f'{fl}；輸出 {r["out"]} MD5 {r["md5"]}')
    return r


if __name__ == '__main__':
    main()
