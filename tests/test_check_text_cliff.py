"""tools/check_text_cliff.py 的單元測試（不需資料；判色那條需要 cv2，沒有就跳過）。
驗證 behavior-spec B18：每個成因類別分偽彩色 IR／灰階 IR／EO 計數、低於門檻標紅、少量類別列出全部物件、
可依全隊用的段檔案拆分、兩份檔的差異、沒有 --root 時仍出表、輸出已存在時不覆寫（除非 --force）。
執行：python -m pytest tests/test_check_text_cliff.py -q 或 python tests/test_check_text_cliff.py"""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
_spec = importlib.util.spec_from_file_location('check_text_cliff', HERE.parent / 'tools' / 'check_text_cliff.py')
ctc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ctc)

from spkit.text.reason_rules import ALL_CATS, reason_category  # noqa: E402

# 每類一句會被 reason_category 分到該類的句子（先在下面的測試確認分類正確，其他測試才有意義）
SENT = {'crack_deep': '裂縫深及導電結構', 'crack_surface': '表層局部破損',
        'hot_diode_string': '旁路二極體導通', 'hot_cell_crack': '單一電池片出現裂紋',
        'hot_hidden_electrical': '隱裂造成電性異常', 'hot_panel_broken': '模組板破裂'}
SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]
IR1, IR2, EO1 = 'test/IR/image/f1.jpg', 'test/IR/image/f2.jpg', 'test/EO/image/f1.jpg'


def obj(cat):
    label = 'crack' if cat.startswith('crack') else 'hotspot'
    return {'label': label, 'points': SQ, 'reason': SENT[cat]}


def panel():
    return {'label': 'solar_panel', 'points': SQ}


def synth():
    """3 張影像、每類 1～2 個物件。IR f1 = 偽彩色、IR f2 = 灰階（判色測試用合成影像對應）。
    偽彩色：diode 2、cell 1、hidden 1、broken 0；灰階：diode 0、cell 0、hidden 1、broken 2；EO：deep 2、surface 1。"""
    return {
        IR1: [panel(), obj('hot_diode_string'), obj('hot_diode_string'), obj('hot_cell_crack'), obj('hot_hidden_electrical')],
        IR2: [obj('hot_hidden_electrical'), panel(), obj('hot_panel_broken'), obj('hot_panel_broken')],
        EO1: [obj('crack_deep'), obj('crack_deep'), panel(), obj('crack_surface')],
    }


def write(d, name, data):
    p = pathlib.Path(d) / name
    p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    return p


def test_sentences_map_to_intended_category():
    for cat, s in SENT.items():
        label = 'crack' if cat.startswith('crack') else 'hotspot'
        assert reason_category(label, s) == cat, (cat, s)


def test_no_root_still_prints_table_ir_single_column():
    with tempfile.TemporaryDirectory() as d:
        p = write(d, 's.json', synth())
        r = ctc.run([('s', p)], root=None, out=pathlib.Path(d) / 'o.md', min_per_cat=2)
        text = (pathlib.Path(d) / 'o.md').read_text(encoding='utf-8')
        assert r['colored'] is False and r['segmented'] is False
        assert r['n_objects'] == {'s': 10}
        assert 'IR（未判色）' in text and '偽彩色 IR' not in text.split('## s')[1].split('###')[0]
        # IR 欄：diode 2、cell 1、hidden 2、broken 2；EO：deep 2、surface 1；門檻 2 → 標紅 cell（IR）、surface（EO）
        assert sorted(r['flags']['s']) == [('crack_surface', 'EO', 1), ('hot_cell_crack', 'IR', 1)]
        assert '| hot_hidden_electrical | 2 | — | 2 |' in text
        assert '| hot_cell_crack | 🔴 **1** | — | 1 |' in text


def test_rows_columns_and_object_index():
    rows = ctc.collect(synth(), colored={IR1: True, IR2: False})
    got = {(r['key'], r['idx']): (r['cat'], r['col']) for r in rows}
    assert got[(IR1, 3)] == ('hot_cell_crack', 'IR_color')       # 序號是該影像 list 內的位置（含 solar_panel）
    assert got[(IR2, 0)] == ('hot_hidden_electrical', 'IR_gray')
    assert got[(EO1, 3)] == ('crack_surface', 'EO')
    assert len(rows) == 10 and all(r['seg'] is None for r in rows)


def test_colored_split_flags_and_detail():
    """用 colored 字典直接測表格（判色本身在下一個測試用合成影像測）。"""
    rows = ctc.collect(synth(), colored={IR1: True, IR2: False})
    t, flags = ctc.table(rows, has_color=True, min_per_cat=2)
    assert '| hot_diode_string | 2 | 🔴 **0** | — | 2 |' in t
    assert '| hot_panel_broken | 🔴 **0** | 2 | — | 2 |' in t
    assert '| crack_deep | — | — | 2 | 2 |' in t
    assert ('hot_cell_crack', 'IR_gray', 0) in flags and ('hot_diode_string', 'IR_color', 2) not in flags
    det = ctc.detail(rows, has_color=True, min_per_cat=1)   # 只列 1～1 個的
    assert 'hot_cell_crack × 偽彩色 IR：1 個' in det and f'| `{IR1}` | 3 | 偽彩色 IR |' in det
    assert 'hot_hidden_electrical × 灰階 IR：1 個' in det and f'| `{IR2}` | 0 | 灰階 IR |' in det
    assert 'hot_diode_string' not in det                      # 2 個 > 門檻 1，不列
    assert 'hot_panel_broken × 偽彩色' not in det             # 0 個不列（表裡已標紅）


def test_detect_colored_with_synthetic_images():
    try:
        import cv2
        import numpy as np
    except ImportError:
        _skip('需要 cv2')
        return
    with tempfile.TemporaryDirectory() as d:
        img_dir = pathlib.Path(d) / 'img'
        (img_dir / 'test/IR/image').mkdir(parents=True)
        color = np.zeros((20, 20, 3), np.uint8)
        color[...] = (40, 80, 220)                            # BGR，通道差大 → 偽彩色
        gray = np.full((20, 20, 3), 150, np.uint8)            # 三通道相同 → 灰階
        cv2.imwrite(str(img_dir / IR1), color)
        cv2.imwrite(str(img_dir / IR2), gray)
        p = write(d, 's.json', synth())
        r = ctc.run([('s', p)], root=pathlib.Path(d), out=pathlib.Path(d) / 'o.md', min_per_cat=1, image_dir=img_dir)
        assert r['colored'] is True
        text = (pathlib.Path(d) / 'o.md').read_text(encoding='utf-8')
        assert '| hot_diode_string | 2 | 🔴 **0** | — | 2 |' in text


def test_missing_ir_image_is_an_error():
    with tempfile.TemporaryDirectory() as d:
        p = write(d, 's.json', synth())
        try:
            ctc.run([('s', p)], root=pathlib.Path(d), out=pathlib.Path(d) / 'o.md', image_dir=pathlib.Path(d) / 'none')
        except (FileNotFoundError, ImportError):
            return
        raise AssertionError('影像不存在時應報錯，不應猜')


def test_segments_split_and_unassigned():
    """段檔案用合成的：f1（IR 與 EO 同影格）在段 0；f2 不在檔裡 → 未分段。"""
    with tempfile.TemporaryDirectory() as d:
        p = write(d, 's.json', synth())
        sg = write(d, 'segs.json', [{'seg': 0, 'frames': ['f1']}, {'seg': 3, 'frames': ['f9']}])
        r = ctc.run([('s', p)], root=None, out=pathlib.Path(d) / 'o.md', segments=sg, min_per_cat=2)
        text = (pathlib.Path(d) / 'o.md').read_text(encoding='utf-8')
        assert r['segmented'] is True
        assert '| 成因類別 | 段 0 | 段 3 | 未分段 |' not in text  # 段 3 沒有物件，不出欄
        assert '| 成因類別 | 段 0 | 未分段 |' in text
        assert '| hot_diode_string | 2 | 0 |' in text and '| hot_panel_broken | 0 | 2 |' in text
        assert '| crack_deep | 2 | 0 |' in text
        rows = ctc.collect(synth(), seg_of=ctc.load_segments(sg))
        assert {r['seg'] for r in rows if r['key'] == IR2} == {'未分段'}


def test_segments_order_numeric():
    rows = [{'seg': s} for s in ('10', '未分段', '2', '0')]
    assert ctc.seg_names([rows]) == ['0', '2', '10', '未分段']


def test_segments_duplicate_frame_rejected():
    with tempfile.TemporaryDirectory() as d:
        sg = write(d, 'segs.json', [{'seg': 0, 'frames': ['f1']}, {'seg': 1, 'frames': ['f1']}])
        try:
            ctc.load_segments(sg)
        except ValueError:
            return
        raise AssertionError('同一影格在兩段應拒絕')


def test_diff_between_two_submissions():
    with tempfile.TemporaryDirectory() as d:
        a = synth()
        b = synth()
        b[IR2].append(obj('hot_panel_broken'))
        b[EO1].pop(0)                                         # 少一個 crack_deep
        pa, pb = write(d, 'a.json', a), write(d, 'b.json', b)
        sg = write(d, 'segs.json', [{'seg': 0, 'frames': ['f1']}, {'seg': 1, 'frames': ['f2']}])
        r = ctc.run([('b', pb), ('a', pa)], root=None, out=pathlib.Path(d) / 'o.md', segments=sg)
        text = (pathlib.Path(d) / 'o.md').read_text(encoding='utf-8')
        assert '## 差異：b − a' in text
        assert '| hot_panel_broken | +1 | 0 | +1 |' in text
        assert '| crack_deep | 0 | -1 | -1 |' in text
        assert '| hot_panel_broken | 0 | +1 |' in text        # 段 0、段 1
        assert r['n_objects'] == {'b': 10, 'a': 10}


def test_force_protection():
    with tempfile.TemporaryDirectory() as d:
        p = write(d, 's.json', synth())
        out = pathlib.Path(d) / 'o.md'
        ctc.run([('s', p)], root=None, out=out)
        try:
            ctc.run([('s', p)], root=None, out=out)
        except SystemExit:
            pass
        else:
            raise AssertionError('輸出已存在時應拒絕')
        r = ctc.run([('s', p)], root=None, out=out, force=True)
        assert r['out'] == str(out)


def test_strict_input():
    with tempfile.TemporaryDirectory() as d:
        bad = synth()
        bad[IR1][1]['reason'] = '  '
        for name, content in [('noreason.json', json.dumps(bad, ensure_ascii=False)),
                              ('dup.json', '{"test/IR/image/f1.jpg": [], "test/IR/image/f1.jpg": []}'),
                              ('nan.json', '{"test/IR/image/f1.jpg": [{"label": "solar_panel", "points": [[NaN, 0]]}]}')]:
            p = pathlib.Path(d) / name
            p.write_text(content, encoding='utf-8')
            try:
                ctc.run([('s', p)], root=None, out=pathlib.Path(d) / (name + '.md'))
            except ValueError:
                continue
            raise AssertionError(f'{name} 應拒絕')


def test_cli_main_without_root_env():
    with tempfile.TemporaryDirectory() as d:
        p = write(d, 's.json', synth())
        old = os.environ.pop('SP_ROOT', None)
        try:
            r = ctc.main(['--sub', f'v={p}', '--out', str(pathlib.Path(d) / 'o.md')])
        finally:
            if old is not None:
                os.environ['SP_ROOT'] = old
        assert r['colored'] is False and r['n_objects'] == {'v': 10}
        assert list(ALL_CATS)[0] in (pathlib.Path(d) / 'o.md').read_text(encoding='utf-8')


def _skip(msg):
    try:
        import pytest
    except ImportError:
        print('跳過：' + msg)
        return
    pytest.skip(msg)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
    print('all check_text_cliff tests passed')
