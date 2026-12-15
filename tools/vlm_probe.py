#!/usr/bin/env python3
"""VLM 探測（只用訓練資料、跨航次 FOLDS；判準見 docs/ops/experiments.md 2026-11-07 00:05）。模型：Qwen/Qwen3-VL-8B-Instruct（Apache-2.0）。
輸入：從原圖切「模組＋周圍一圈」的正方形（邊長＝模組外接框長邊 × --ctx），縮放到 --size（預設 448），模組四邊形畫紅框。
--mode feat：凍結視覺編碼器，每張圖取 [全圖 token 平均, 中央模組區 token 平均]，存 feats.npy；之後 --mode eval-feat 以邏輯迴歸做跨航次評估。
--mode zeroshot：問「紅框模組是否有裂紋／破損／白斑」，分數＝P(是)/(P(是)+P(否))（下一個 token 的 logits），存 zs.npy。
--mode eval-zs：評估零樣本分數。所有模式共用同一份列（manifest 原圖列，obj 偶數）與同一個 FOLDS。
用法: python -X utf8 tools/vlm_probe.py --root <ROOT> --mod EO --mode feat --out <ROOT>/runs/vlm_probe/EO [--limit N]"""
import argparse, collections, csv, json, os, random, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import FOLDS

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = {
    "EO": "這是一張無人機拍攝的太陽能板陣列可見光照片的局部。紅框框住的是一片太陽能模組。請判斷紅框內的模組表面是否有裂紋、破裂、碎裂或異常白斑等損傷。只回答「是」或「否」。",
    "IR": "這是一張無人機拍攝的太陽能板陣列熱影像的局部，越亮代表越熱。紅框框住的是一片太陽能模組。請判斷紅框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。",
}
ANOM = {"EO": "crack", "IR": "hotspot"}


def load_rows(root, mod):
    man = os.path.join(root, "data", "derived", "crops_rect", f"manifest_{mod}.csv")
    rows = [r for r in csv.DictReader(open(man, encoding="utf-8")) if int(r["obj"]) % 2 == 0]
    return rows


def fold_of(group):
    for f, gs in FOLDS.items():
        if group in gs:
            return f
    return None


def crop(img, quad, ctx, size):
    q = np.array([[float(v) for v in p.split(",")] for p in quad.split(";")], np.float32) if isinstance(quad, str) else np.asarray(quad, np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = max(x1 - x0, y1 - y0, 8.0) * ctx
    X0, Y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); S = int(round(side))
    H, W = img.shape[:2]
    pad = np.zeros((S, S, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, W), min(Y0 + S, H)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    out = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA if S > size else cv2.INTER_CUBIC)
    qq = ((q - [X0, Y0]) * (size / S)).round().astype(np.int32)
    cv2.polylines(out, [qq], True, (0, 0, 255), 2)
    return out


def iter_images(root, mod, rows, ctx, size, lut=None):
    """依影格讀原圖一次，依序產出 (row_index, BGR 切片)。訓練列用 frame 找 train 影像；測試列（有 "pts"）用 key 找 test 影像。"""
    train = os.path.join(root, "data", "train", "9_16_train_set", "train")
    test_root = os.path.join(root, "data", "test", "9_30_test_set")
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r["frame"]].append(i)
    for fr in sorted(by):
        is_test = "pts" in rows[by[fr][0]]
        path = os.path.join(test_root, fr.replace("/", os.sep)) if is_test else os.path.join(train, mod, "image", fr + ".jpg")
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if mod == "IR" and lut is not None:
            from spkit.data.ironbow import is_colored
            if is_colored(img):
                img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        for i in by[fr]:
            yield i, crop(img, rows[i]["pts"] if "pts" in rows[i] else rows[i]["quad"], ctx, size)


def load_model(dtype="bf16"):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    return proc, model


def run_feat(a, rows):
    import torch
    from PIL import Image
    proc, model = load_model()
    n = len(rows); feats = None; t0 = time.time(); batch = []
    def flush(batch):
        nonlocal feats
        idx = [i for i, _ in batch]; ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for _, c in batch]
        enc = proc.image_processor(images=ims, return_tensors="pt")
        with torch.no_grad():
            embs, _ = model.model.get_image_features(enc["pixel_values"].cuda(), enc["image_grid_thw"].cuda())
        for j, (e, thw) in zip(idx, zip(embs, enc["image_grid_thw"].tolist())):
            h, w = thw[1] // 2, thw[2] // 2
            g = e.float().reshape(h, w, -1)
            c0, c1, r0, r1 = w // 4, w - w // 4, h // 4, h - h // 4
            v = torch.cat([g.mean((0, 1)), g[r0:r1, c0:c1].mean((0, 1))]).cpu().numpy().astype(np.float32)
            if feats is None:
                feats = np.zeros((n, v.shape[0]), np.float32)
            feats[j] = v
    done = 0
    for i, c in iter_images(a.root, a.mod, rows, a.ctx, a.size, a.lut):
        batch.append((i, c))
        if len(batch) == a.bs:
            flush(batch); done += len(batch); batch = []
            if done % (a.bs * 50) == 0:
                print(f"[feat] {done}/{n} {time.time() - t0:.0f}s", flush=True)
    if batch:
        flush(batch)
    np.save(os.path.join(a.out, "feats.npy"), feats)
    print(f"[feat] done {n} rows dim {feats.shape[1]} in {time.time() - t0:.0f}s", flush=True)


def run_zs(a, rows):
    import torch
    from PIL import Image
    proc, model = load_model()
    tok = proc.tokenizer
    yes, no = tok.encode("是", add_special_tokens=False), tok.encode("否", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    tok.padding_side = "left"
    n = len(rows); score = np.full(n, np.nan, np.float32); t0 = time.time(); batch = []; done = 0
    def flush(batch):
        idx = [i for i, _ in batch]; ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for _, c in batch]
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT[a.mod]}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        two = torch.stack([logits[:, yes[0]], logits[:, no[0]]], 1).softmax(1)[:, 0].cpu().numpy()
        for j, s in zip(idx, two):
            score[j] = s
    for i, c in iter_images(a.root, a.mod, rows, a.ctx, a.size, a.lut):
        batch.append((i, c))
        if len(batch) == a.bs:
            flush(batch); done += len(batch); batch = []
            if done % (a.bs * 50) == 0:
                print(f"[zs] {done}/{n} {time.time() - t0:.0f}s", flush=True)
    if batch:
        flush(batch)
    np.save(os.path.join(a.out, "zs.npy"), score)
    lab = np.array([r["label"] == ANOM[a.mod] for r in rows])
    print(f"[zs] done {n} rows in {time.time() - t0:.0f}s" + (f"; mean score anomaly {np.nanmean(score[lab]):.3f} normal {np.nanmean(score[~lab]):.3f}" if lab.any() else ""), flush=True)


def report(name, y, s, groups):
    from sklearn.metrics import roc_auc_score, average_precision_score
    out = {}
    for f in ("A", "B", "C"):
        m = np.array([fold_of(g) == f for g in groups])
        if m.sum() == 0:
            continue
        yy, ss = y[m], s[m]
        if yy.sum() == 0:
            out[f] = f"no {name}; FP@0.5 {int((ss >= 0.5).sum())}/{m.sum()}"
            continue
        auc = roc_auc_score(yy, ss); ap = average_precision_score(yy, ss)
        best = max(((2 * ((ss >= t) & yy).sum() / ((ss >= t).sum() + yy.sum()), t) for t in np.unique(np.quantile(ss, np.linspace(0, 1, 201)))), key=lambda x: x[0])
        tp = int(((ss >= 0.5) & yy).sum()); fp = int(((ss >= 0.5) & ~yy).sum())
        out[f] = f"n={m.sum()} pos={int(yy.sum())} AUC {auc:.3f} AP {ap:.3f} | @0.5 tp {tp} fp {fp} F1 {2 * tp / ((ss >= 0.5).sum() + yy.sum()):.3f} | bestF1 {best[0]:.3f}@{best[1]:.3g}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--mod", default="EO", choices=("EO", "IR")); ap.add_argument("--mode", required=True, choices=("feat", "zeroshot", "eval-feat", "eval-zs", "eval-cnn", "zs-test"))
    ap.add_argument("--out", required=True); ap.add_argument("--ctx", type=float, default=2.0); ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--n-normal", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cnn-tag", default="gcv_noctx")
    ap.add_argument("--det", default=None, help="zs-test：測試集偵測結果（det_eo.json／det_ir.json）；輸出 pdet 格式 {key: [{obj, p_det}]}")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.lut = None
    if a.mod == "IR":
        from spkit.data.ironbow import IronbowLUT
        a.lut = IronbowLUT.load(os.path.join(a.root, "data", "derived", "ironbow_lut.json"))
    anom = ANOM[a.mod]
    if a.mode == "zs-test":  # 測試集：每個偵測模組問一次，輸出 pdet 格式
        det = json.load(open(a.det, encoding="utf-8"))["pred"]
        rows = [{"key": k, "obj": i, "frame": k, "group": "test", "label": "", "pts": o["points"]} for k, objs in det.items() for i, o in enumerate(objs)]
        if a.limit:
            rows = rows[:a.limit]
        print(f"[probe] {a.mod} mode=zs-test rows={len(rows)} from {a.det}", flush=True)
        run_zs(a, rows)
        sc = np.load(os.path.join(a.out, "zs.npy"))
        out = collections.defaultdict(list)
        for r, v in zip(rows, sc):
            out[r["key"]].append({"obj": int(r["obj"]), "p_det": round(float(v), 6)})
        json.dump(out, open(os.path.join(a.out, f"pdet_{a.mod.lower()}_vlm.json"), "w", encoding="utf-8"))
        qs = np.quantile(sc, [0.5, 0.9, 0.99, 0.999])
        print(f"[zs-test] wrote pdet; score quantiles p50/p90/p99/p99.9 {qs.round(4).tolist()}; count >=0.02 {int((sc >= 0.02).sum())} >=0.05 {int((sc >= 0.05).sum())} >=0.1 {int((sc >= 0.1).sum())} >=0.2 {int((sc >= 0.2).sum())} >=0.5 {int((sc >= 0.5).sum())}", flush=True)
        return
    rows = load_rows(a.root, a.mod)
    if a.mode in ("zeroshot", "eval-zs"):  # 抽樣：各折全部異常列＋每折 n_normal 個正常列
        rng = random.Random(a.seed); keep = []
        for f in ("A", "B", "C"):
            fr = [i for i, r in enumerate(rows) if fold_of(r["group"]) == f]
            pos = [i for i in fr if rows[i]["label"] == anom]; neg = [i for i in fr if rows[i]["label"] != anom]
            keep += pos + rng.sample(neg, min(a.n_normal, len(neg)))
        rows = [rows[i] for i in sorted(keep)]
    if a.limit:
        rows = rows[:a.limit]
    json.dump([{k: r[k] for k in ("key", "obj", "frame", "group", "label")} for r in rows], open(os.path.join(a.out, f"rows_{a.mode.split('-')[-1]}.json"), "w", encoding="utf-8"))
    y = np.array([r["label"] == anom for r in rows]); groups = [r["group"] for r in rows]
    print(f"[probe] {a.mod} mode={a.mode} rows={len(rows)} {anom}={int(y.sum())}", flush=True)
    if a.mode == "feat":
        run_feat(a, rows)
    elif a.mode == "zeroshot":
        run_zs(a, rows)
    elif a.mode == "eval-zs":
        s = np.load(os.path.join(a.out, "zs.npy"))
        for f, v in report(anom, y, s, groups).items():
            print(f"  zero-shot fold {f}: {v}")
    elif a.mode == "eval-feat":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        X = np.load(os.path.join(a.out, "feats.npy")); s = np.zeros(len(rows), np.float32)
        folds = np.array([fold_of(g) for g in groups])
        for f in ("A", "B", "C"):
            te = folds == f
            clf = make_pipeline(StandardScaler(), PCA(256, random_state=0), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
            clf.fit(X[~te], y[~te]); s[te] = clf.predict_proba(X[te])[:, 1]
        np.save(os.path.join(a.out, "feat_cv_scores.npy"), s)
        for f, v in report(anom, y, s, groups).items():
            print(f"  frozen-feature + logreg fold {f}: {v}")
    elif a.mode == "eval-cnn":  # 對照：只看模組 CNN 的跨航次驗證機率（最佳 epoch），限原圖列
        for f in ("A", "B", "C"):
            d = os.path.join(a.root, "runs", "gcv", a.cnn_tag, f"{a.mod}_{f}")
            if not os.path.exists(os.path.join(d, "val_rows.json")):
                continue
            vr = json.load(open(os.path.join(d, "val_rows.json"), encoding="utf-8"))["rows"]
            pc = np.load(os.path.join(d, "val_probs_cls.npy"))[:, 1 if a.mod == "IR" else 2]
            m = np.array([int(r["obj"]) % 2 == 0 for r in vr])
            yy = np.array([r["label"] == anom for r in vr])[m]; gg = [f] * int(m.sum())
            gmap = {f: FOLDS[f][0]}
            for ff, v in report(anom, yy, pc[m], [gmap[f]] * int(m.sum())).items():
                print(f"  CNN ({a.cnn_tag}) fold {ff}: {v}")


if __name__ == "__main__":
    main()
