"""外部模組影像 → crops_rect 格式（IR），再和訓練切片合併成新的切片資料夾（在 5090 上執行）。

用法：python -B -X utf8 tools/build_ext_crops.py --code <src 目錄> --index <index.json> --base <訓練切片資料夾> --out <新資料夾> [--lut <ironbow.json>]
index.json：[{"id": 唯一字串, "path": 影像路徑, "label": "hotspot" 或 "solar_panel", "quad": [[x,y]×4]（可省略＝整張影像）}]
- 每張外部影像的四邊形預設是整張影像的四個角（外部資料多半已切成單片模組）；有框的資料集給 quad。
- 偽彩色影像（is_colored）在 build_crops 裡會用 --lut 的 Ironbow 反查表轉回灰階；不是 Ironbow 色盤的資料集不能用這條路。
- 外部列：group＝EXT、frame＝ext_<id>、key＝ext/<id>、cat 空白（不訓練成因頭）、eo_crack_count 0；相對溫度特徵照算但訓練時用 --no-feat 一律歸零。
- 合併：新的 crops_IR.npy＝訓練切片（idx 不變）＋外部切片（idx 接在後面）；manifest 同樣串接。
- 安全：--out 已存在就拒絕；寫完逐項核對列數、形狀、外部列的 idx 範圍與標籤數。
"""
import argparse
import collections
import csv
import json
import os
import shutil
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="含 spkit 套件的 src 目錄")
    ap.add_argument("--index", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lut", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import cv2
    from spkit.data.crops import build_crops
    lut = None
    if a.lut:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.lut)
    if os.path.exists(a.out):
        raise SystemExit(f"refusing: {a.out} exists")
    idx = json.load(open(a.index, encoding="utf-8"))
    assert len({r["id"] for r in idx}) == len(idx), "index ids must be unique"
    # 兩種索引列：單片（label＋可省略的 quad）或整張影像多片（quads＋labels，同一張影像共用 key，norm=image 依整張影像正規化）
    assert all((r["label"] in ("hotspot", "solar_panel")) if "label" in r else (len(r["quads"]) == len(r["labels"]) and
               all(l in ("hotspot", "solar_panel") for l in r["labels"])) for r in idx), "labels must be hotspot or solar_panel"
    items = []
    for r in idx:
        if "quads" in r:
            items.append({"key": f"ext/{r['id']}", "image_path": r["path"], "quads": [np.asarray(q, np.float64) for q in r["quads"]],
                          "labels": list(r["labels"]), "cats": [""] * len(r["quads"]), "frame": f"ext_{r['id']}", "group": "EXT", "eo_crack_count": 0})
            continue
        q = r.get("quad")
        if q is None:
            im = cv2.imread(r["path"], cv2.IMREAD_COLOR)
            if im is None:
                raise SystemExit(f"cannot read {r['path']}")
            h, w = im.shape[:2]
            q = [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]]
        items.append({"key": f"ext/{r['id']}", "image_path": r["path"], "quads": [np.asarray(q, np.float64)], "labels": [r["label"]],
                      "cats": [""], "frame": f"ext_{r['id']}", "group": "EXT", "eo_crack_count": 0})
    tmp = a.out + "_ext_only"
    if os.path.exists(tmp):
        raise SystemExit(f"refusing: {tmp} exists")
    build_crops(items, tmp, "IR", lut=lut)
    base_arr = np.load(os.path.join(a.base, "crops_IR.npy"), mmap_mode="r")
    ext_arr = np.load(os.path.join(tmp, "crops_IR.npy"), mmap_mode="r")
    assert base_arr.shape[1:] == ext_arr.shape[1:], (base_arr.shape, ext_arr.shape)
    nb, ne = len(base_arr), len(ext_arr)
    os.makedirs(a.out)
    out = np.lib.format.open_memmap(os.path.join(a.out, "crops_IR.npy"), mode="w+", dtype=np.uint8, shape=(nb + ne,) + base_arr.shape[1:])
    for s in range(0, nb, 4096):
        e = min(s + 4096, nb)
        out[s:e] = base_arr[s:e]
    for s in range(0, ne, 4096):
        e = min(s + 4096, ne)
        out[nb + s:nb + e] = ext_arr[s:e]
    out.flush()
    with open(os.path.join(a.base, "manifest_IR.csv"), encoding="utf-8") as f:
        brows = list(csv.DictReader(f))
    with open(os.path.join(tmp, "manifest_IR.csv"), encoding="utf-8") as f:
        erows = list(csv.DictReader(f))
    assert len(brows) == nb and len(erows) == ne
    fields = list(brows[0].keys())
    for r in erows:
        r["idx"] = str(int(r["idx"]) + nb)
    with open(os.path.join(a.out, "manifest_IR.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(brows); w.writerows({k: r.get(k, "") for k in fields} for r in erows)
    chk = np.load(os.path.join(a.out, "crops_IR.npy"), mmap_mode="r")
    assert chk.shape[0] == nb + ne
    assert np.array_equal(chk[nb], ext_arr[0]) and np.array_equal(chk[nb - 1], base_arr[nb - 1])
    rng = np.random.default_rng(0)
    for i in rng.integers(0, nb, 50):
        assert np.array_equal(chk[i], base_arr[i]), i
    for i in rng.integers(0, ne, 50):
        assert np.array_equal(chk[nb + i], ext_arr[i]), i
    assert np.array_equal(chk[nb + ne - 1], ext_arr[ne - 1])
    shape = list(chk.shape)
    del chk, out, ext_arr, base_arr  # Windows 上記憶體映射開著時不能刪檔，先釋放再清暫存
    import gc
    gc.collect()
    shutil.rmtree(tmp)
    print(json.dumps({"out": a.out, "base_rows": nb, "ext_rows": ne, "ext_labels": dict(collections.Counter(r["label"] for r in erows)),
                      "shape": shape}, ensure_ascii=False))


if __name__ == "__main__":
    main()
