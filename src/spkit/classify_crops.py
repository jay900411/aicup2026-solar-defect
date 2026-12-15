"""用訓練好的分類器對預測模式切片推論，輸出 {key: [{obj, p_cls, p_cat}]}。
用法：python -X utf8 src/spkit/classify_crops.py --weights <best.pt> --crops <dir> --mod IR --out <cls_ir.json>"""
import argparse, csv, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spkit.train_cls import Net, CropDS, load_manifest, attach_norm, check_color_crops
import torch.nn.functional as F


def make_record(obj, pc_row, pk_row, lp_row):
    """一筆輸出：p_cls／p_cat 照舊捨入到 5 位小數（下游相容）；lp_cls＝各類 log 機率（log_softmax，log 空間取 6 位小數）。
    11/19：崩塌的航次與段 0 熱點機率常在 1e-6～1e-5，機率捨入後同分，排序會退回影格順序；排序請用 lp_cls。"""
    return {"obj": int(obj), "p_cls": [round(float(v), 5) for v in pc_row], "p_cat": [round(float(v), 5) for v in pk_row],
            "lp_cls": [round(float(v), 6) for v in lp_row]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--crops", required=True); ap.add_argument("--mod", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.weights, map_location="cuda", weights_only=False)
    model = Net(ck["arch"], ck["in_chans"]).cuda(); model.load_state_dict(ck["model"]); model.eval()
    arr = os.path.join(a.crops, f"crops_{a.mod}.npy")
    rows = load_manifest(os.path.join(a.crops, f"manifest_{a.mod}.csv"))
    hw = tuple(int(v) for v in np.load(arr, mmap_mode="r").shape[2:4])
    check_color_crops(np.load(arr, mmap_mode="r").ndim, a.mod, bool(ck.get("color", False)))  # 原色／灰階切片要和權重一致
    if "crop_hw" in ck and tuple(ck["crop_hw"]) != hw:  # ConvNeXt 吃任何尺寸都不報錯，尺寸不符會靜默變差，必須擋下
        raise SystemExit(f"[classify] 切片大小 {hw} 與分類器訓練時的 {tuple(ck['crop_hw'])} 不符：建切片時請用對應的 --size")
    norm = ck.get("norm", "none")
    if norm == "image":
        attach_norm(rows, arr, a.mod)
    dl = torch.utils.data.DataLoader(CropDS(arr, rows, a.mod, False, no_context=ck.get("no_context", False), norm=norm, no_feat=ck.get("no_feat", False)), batch_size=256, shuffle=False, num_workers=2)
    pc_all, pk_all, lp_all = [], [], []
    with torch.no_grad():
        for x, f, _, _ in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc, lk = model(x.cuda(), f.cuda())
            pc_all.append(F.softmax(lc.float(), 1).cpu().numpy()); pk_all.append(F.softmax(lk.float(), 1).cpu().numpy())
            lp_all.append(F.log_softmax(lc.float(), 1).cpu().numpy())
    pc, pk, lp = np.concatenate(pc_all), np.concatenate(pk_all), np.concatenate(lp_all)
    out = {}
    for r, c, k, l in zip(rows, pc, pk, lp):
        out.setdefault(r["key"], []).append(make_record(r["obj"], c, k, l))
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[classify] {a.out} images={len(out)} objects={len(rows)} anomaly(argmax)={int((pc.argmax(1) > 0).sum())}")


if __name__ == "__main__":
    main()
