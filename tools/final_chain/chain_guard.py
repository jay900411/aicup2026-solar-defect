"""最終檔組檔鏈的防呆（2026-12-01，任務 #198 的 C4）。

- load(path, expect)：讀輸入前先核 MD5，不符就停（避免拿到被原地換掉的檔案還照樣組）。
- save(path, b, expect)：
  - expect 不是 None 時，輸出的 MD5 必須等於紀錄，否則不寫入。
  - 檔案已存在且逐位元相同：不重寫。
  - 已存在但內容不同：不覆寫，除非環境變數 CHAIN_FORCE=1（刻意重做某一步時）。
測試：tests/test_chain_guard.py。
"""
import hashlib
import json
import os
import pathlib


def _md5(b):
    return hashlib.md5(b).hexdigest()


def load(path, expect):
    b = pathlib.Path(path).read_bytes()
    h = _md5(b)
    if h != expect:
        raise SystemExit(f'輸入 MD5 不符：{path} 是 {h}，預期 {expect}')
    return json.loads(b.decode('utf-8'))


def save(path, b, expect):
    path = pathlib.Path(path)
    h = _md5(b)
    if expect is not None and h != expect:
        raise SystemExit(f'輸出 MD5 {h} 和紀錄 {expect} 不同：不寫入 {path}')
    if path.exists():
        old = _md5(path.read_bytes())
        if old == h:
            print('已存在、逐位元相同，不重寫：', path.parent.name)
            return h
        if os.environ.get('CHAIN_FORCE') != '1':
            raise SystemExit(f'{path} 已存在且內容不同（{old}），不覆寫；確定要覆寫請設 CHAIN_FORCE=1')
    path.write_bytes(b)
    return h
