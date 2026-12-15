"""scripts/colab/*.ipynb 的靜態檢查（不需資料、不需 Colab）。對應 B10（Colab 重現）。
- 每個程式格都能編譯（語法正確）；
- 第一格是說明：寫明 Drive 資料夾與要上傳的 3 個 zip；最後一格比對 v16_a／v16_b 的 MD5；
- 不含任何 token、密碼、個人路徑字樣（private repo 不在筆記本裡驗證身分，改用 Drive 上傳的快照）。
執行：python -m pytest tests/test_colab_notebook.py -q 或 python tests/test_colab_notebook.py"""
import json
import pathlib
import re

NB_DIR = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'colab'
FORBIDDEN = re.compile(r'ghp_|github_pat_|gho_|token\s*=|password|passwd|getpass|userdata\.get|C:\\Users|/Users/|.edu.tw|ssh ', re.I)


def notebooks():
    return sorted(NB_DIR.glob('*.ipynb'))


def cells(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]


def test_rebuild_notebook_exists():
    assert (NB_DIR / 'rebuild_v16_colab.ipynb').is_file()


def test_code_cells_compile():
    for p in notebooks():
        for i, (kind, src) in enumerate(cells(p)):
            if kind == 'code':
                compile(src, f'{p.name}[{i}]', 'exec')


def test_no_credentials_or_personal_paths():
    for p in notebooks():
        text = p.read_text(encoding='utf-8')
        m = FORBIDDEN.search(text)
        assert m is None, (p.name, m.group(0) if m else None)


def test_rebuild_notebook_first_and_last_cell():
    cs = cells(NB_DIR / 'rebuild_v16_colab.ipynb')
    kind, first = cs[0]
    assert kind == 'markdown'
    for s in ('aicup2026_colab', 'aicup2026-solar_dev.zip', 'chain_v16.zip', 'author-kit_1012.zip', 'core.autocrlf=false'):
        assert s in first, s
    assert any('scripts/handover/rebuild_v16.sh' in src for _, src in cs)
    _, last = cs[-1]
    assert '7d17c0efee45560dd1bed534f6b3a157' in last and '9683b78a4a669ba9718b6aaaddb0b52e' in last


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
    print('all colab notebook tests passed')
