#!/usr/bin/env python3
"""跨航次分類基準（G-CV）：對 IR、EO 各在群組保留折 A/B/C 訓練分類器（矩形＋抖動切片），回報每折異常類的 P/R/F1（最佳與最後一個 epoch）。
用法: python -X utf8 tools/gcv_cls.py --root <vision 根> --tag gcv_v1 [--epochs 12] [--extra "--p-resample;0.5"] [--mods IR,EO] [--folds A,B,C]"""
import argparse, os, re, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--extra", default=""); ap.add_argument("--mods", default="IR,EO"); ap.add_argument("--folds", default="A,B,C"); ap.add_argument("--crops", default=None)
    ap.add_argument("--protocol", default="group", choices=("group", "json")); ap.add_argument("--split-json", default=None)
    ap.add_argument("--aug", default="basic", choices=("basic", "strong")); ap.add_argument("--bs", type=int, default=0, help="0＝IR 128／EO 96"); ap.add_argument("--no-context", action="store_true"); ap.add_argument("--norm", default="none", choices=("none", "image")); ap.add_argument("--save-val-every-epoch", action="store_true"); ap.add_argument("--sim-crops", default=""); ap.add_argument("--p-sim", type=float, default=0.5)
    a = ap.parse_args()
    R = a.root; py = sys.executable
    crops = a.crops or os.path.join(R, "data", "derived", "crops_rect")
    G = os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv")
    summary = []
    for mod in a.mods.split(","):
        for fold in a.folds.split(","):
            out = os.path.join(R, "runs", "gcv", a.tag, f"{mod}_{fold}")
            cmd = [py, "-X", "utf8", os.path.join(R, "code", "src", "spkit", "train_cls.py"), "--crops", crops, "--mod", mod, "--groups", G, "--fold", fold,
                   "--protocol", a.protocol, "--out", out, "--epochs", str(a.epochs), "--bs", str(a.bs) if a.bs else ("128" if mod == "IR" else "96")] + ["--aug", a.aug] + (["--no-context"] if a.no_context else []) + (["--norm", a.norm] if a.norm != "none" else []) + (["--save-val-every-epoch"] if a.save_val_every_epoch else []) + (["--sim-crops", a.sim_crops, "--p-sim", str(a.p_sim)] if a.sim_crops else []) + (["--split-json", a.split_json] if a.split_json else []) + ([x for x in a.extra.split(";") if x] if a.extra else [])
            print("[run]", mod, fold, flush=True)
            r = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
            lines = [l for l in (r.stdout or "").splitlines() if l.startswith("[ep ")]
            if r.returncode != 0 or not lines:
                print((r.stderr or "")[-2000:], flush=True); summary.append((mod, fold, "FAILED", "")); continue
            anom = "hotspot" if mod == "IR" else "crack"
            def parse(l):
                m = re.search(anom + r":P([\d.]+)/R([\d.]+)/F([\d.]+)\(tp(\d+),fp(\d+),fn(\d+)\)", l)
                return tuple(float(x) for x in m.groups()) if m else None
            vals = [(i + 1, parse(l)) for i, l in enumerate(lines)]
            vals = [(e, v) for e, v in vals if v]
            best = max(vals, key=lambda ev: ev[1][2]); last = vals[-1]
            fmt = lambda ev: f"ep{ev[0]} P{ev[1][0]:.3f} R{ev[1][1]:.3f} F{ev[1][2]:.3f} (tp{int(ev[1][3])} fp{int(ev[1][4])} fn{int(ev[1][5])})"
            summary.append((mod, fold, fmt(best), fmt(last)))
            print(f"[{mod} fold {fold}] best {fmt(best)} | last {fmt(last)}", flush=True)
    print("\n===== G-CV summary (" + a.tag + ") =====")
    for mod, fold, b, l in summary:
        print(f" {mod} {fold}: best {b} | last {l}")


if __name__ == "__main__":
    main()
