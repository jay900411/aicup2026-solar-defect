"""tools/final_chain/chain_guard.py 的測試（2026-12-01，任務 #198 C4：組檔程式讀輸入先核 MD5、寫輸出不覆寫不同內容）。"""
import hashlib
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools/final_chain'))
from chain_guard import load, save  # noqa: E402


def _md5(b):
    return hashlib.md5(b).hexdigest()


def test_load_returns_parsed_json_when_md5_matches(tmp_path):
    b = json.dumps({'a': [1, 2]}).encode('utf-8')
    p = tmp_path / 'in.json'; p.write_bytes(b)
    assert load(p, _md5(b)) == {'a': [1, 2]}


def test_load_stops_when_input_md5_differs(tmp_path):
    p = tmp_path / 'in.json'; p.write_bytes(b'{}')
    with pytest.raises(SystemExit, match='輸入 MD5 不符'):
        load(p, '0' * 32)


def test_save_writes_new_file_and_returns_md5(tmp_path):
    b = b'{"x":1}'
    p = tmp_path / 'out.json'
    assert save(p, b, _md5(b)) == _md5(b)
    assert p.read_bytes() == b


def test_save_refuses_when_output_md5_differs_from_record(tmp_path):
    p = tmp_path / 'out.json'
    with pytest.raises(SystemExit, match='和紀錄'):
        save(p, b'{"x":1}', '0' * 32)
    assert not p.exists()


def test_save_leaves_identical_existing_file_untouched(tmp_path):
    b = b'{"x":1}'
    p = tmp_path / 'out.json'; p.write_bytes(b)
    before = p.stat().st_mtime_ns
    assert save(p, b, None) == _md5(b)
    assert p.stat().st_mtime_ns == before


def test_save_refuses_to_overwrite_different_existing_file(tmp_path, monkeypatch):
    monkeypatch.delenv('CHAIN_FORCE', raising=False)
    p = tmp_path / 'out.json'; p.write_bytes(b'{"old":1}')
    with pytest.raises(SystemExit, match='不覆寫'):
        save(p, b'{"new":1}', None)
    assert p.read_bytes() == b'{"old":1}'


def test_save_overwrites_different_existing_file_only_with_force(tmp_path, monkeypatch):
    monkeypatch.setenv('CHAIN_FORCE', '1')
    p = tmp_path / 'out.json'; p.write_bytes(b'{"old":1}')
    save(p, b'{"new":1}', None)
    assert p.read_bytes() == b'{"new":1}'
