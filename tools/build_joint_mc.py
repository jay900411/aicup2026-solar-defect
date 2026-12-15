#!/usr/bin/env python3
"""EO＋IR 合併的三類偵測資料集（比照官方 baseline：單一模型、solar_panel／crack／hotspot）。
從 obb_EO_all_mc（0 panel、1 crack）與 obb_IR_all_mc（0 panel、1 hotspot，含 Ironbow 副本）建立：影像用硬連結（不複製），
EO 標註照抄，IR 標註把類別 1 改成 2。檔名加上模態前綴避免重名。
用法: python -X utf8 tools/build_joint_mc.py --derived <ROOT>/data/derived --out <ROOT>/data/derived/obb_ALL_mc3"""
import argparse, os, shutil


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--derived", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    n = {}
    for mod, remap in (("EO", {"0": "0", "1": "1"}), ("IR", {"0": "0", "1": "2"})):
        src = os.path.join(a.derived, f"obb_{mod}_all_mc")
        for split in ("train", "val"):
            di, dl = os.path.join(a.out, "images", split), os.path.join(a.out, "labels", split)
            os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
            for f in sorted(os.listdir(os.path.join(src, "images", split))):
                stem, ext = os.path.splitext(f)
                os.link(os.path.join(src, "images", split, f), os.path.join(di, f"{mod}_{stem}{ext}"))
                lab = os.path.join(src, "labels", split, stem + ".txt")
                lines = open(lab, encoding="utf-8").read().splitlines() if os.path.exists(lab) else []
                out = [" ".join([remap[l.split()[0]]] + l.split()[1:]) for l in lines if l.strip()]
                open(os.path.join(dl, f"{mod}_{stem}.txt"), "w", encoding="utf-8").write("\n".join(out) + ("\n" if out else ""))
                n[(mod, split)] = n.get((mod, split), 0) + 1
    open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8").write(
        f"path: {a.out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: crack\n  2: hotspot\n")
    print("[joint_mc]", n, "->", a.out)


if __name__ == "__main__":
    main()
