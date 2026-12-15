"""模組分類器（最終模型）：ConvNeXt 骨幹，輸入 = 模組切片 + 環境切片（IR 2 通道、EO 6 通道）＋ 標量特徵（相對溫度、EO 裂縫數），
兩個頭：類別（normal/hotspot/crack）與成因類別（6 類，只對異常算 loss）。群組保留驗證，回報逐類 P/R/F1 與「GT 框＋預測類別」的 kit F1_c。
用法：python -X utf8 src/spkit/train_cls.py --crops <derived/crops> --mod IR --groups <csv> --fold A --out <runs/cls_ir_foldA> [--epochs 30] [--bs 128] [--arch convnext_tiny]
      [--protocol group|within] [--train-all]（最終：用全部影格訓練）
"""
import argparse, csv, json, math, os, sys, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spkit.text.reason_rules import ALL_CATS

CLASSES = ("solar_panel", "hotspot", "crack")
CAT_INDEX = {c: i for i, c in enumerate(ALL_CATS)}


def restrict_positive_cats(rows, pos_cats):
    """--pos-cats（11/18）：只把這些成因類型的熱點當正例；其他類型的熱點改標正常並清掉類型（類型頭不學它們）。
    回傳（新清單, 改標列數）；不改到輸入的列。空清單時原樣回傳。"""
    keep = {c.strip() for c in pos_cats if c and c.strip()}
    if not keep:
        return rows, 0
    unknown = keep - set(ALL_CATS)
    if unknown:
        raise ValueError(f"unknown cats in --pos-cats: {sorted(unknown)}")
    out, n = [], 0
    for r in rows:
        if r["label"] == "hotspot" and r["cat"] not in keep:
            rr = dict(r); rr["label"] = "solar_panel"; rr["cat"] = ""
            out.append(rr); n += 1
        else:
            out.append(r)
    return out, n


def load_manifest(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def apply_row_weights(sampler_w, ytr, rows, loss_class_w):
    """帶 w 的列不套類別放大（11/17 03:58 更正）：取樣權重＝w÷該類別的損失權重，取樣×損失＝w，一對軟標籤列的有效目標＝s。
    沒有 w 的列（訓練集真標註）維持傳入的取樣權重（類別加權或實體平分）。
    sampler_w：(N,) 原本的取樣權重；ytr：(N,) 類別編號；rows：N 列清單；loss_class_w：損失的類別權重（依類別編號）。"""
    sampler_w = np.asarray(sampler_w, dtype=np.float64)
    ytr = np.asarray(ytr)
    if not (len(sampler_w) == len(ytr) == len(rows)):
        raise ValueError(f"length mismatch: sampler {len(sampler_w)}, labels {len(ytr)}, rows {len(rows)}")
    has = np.array([r.get("w") not in (None, "") for r in rows], bool)
    out = sampler_w.copy()
    if has.any():
        cw = np.asarray(loss_class_w, dtype=np.float64)[ytr]
        out[has] = row_weight_multiplier(rows)[has] / cw[has]
    return out


def input_channels(mod, no_context, color=False):
    """模型輸入通道（11/17 加原色 IR）：灰階 IR 每個平面 1 個通道，原色（EO，或 --color 的 IR）每個平面 3 個；
    只看模組時 1 個平面，否則模組＋環境 2 個平面。"""
    per = 3 if (mod == "EO" or color) else 1
    return per if no_context else 2 * per


def check_color_crops(ndim, mod, color):
    """切片陣列維度要和模態／--color 一致：EO 一定是原色 (n,2,H,W,3)、不收 --color；
    IR 灰階是 (n,2,H,W)，--color 的 IR 是 (n,2,H,W,3)（build_crops --keep-color）。不一致就報錯，避免靜默餵錯通道。"""
    if mod == "EO":
        if color:
            raise ValueError("--color is only for IR (EO crops are always color)")
        want = 5
    else:
        want = 5 if color else 4
    if ndim != want:
        raise ValueError(f"{mod} crops have ndim {ndim}, expected {want} (color={color}); "
                         "IR color crops come from build_crops --keep-color and need train_cls --color")


def row_weight_multiplier(rows):
    """清單欄位 w（列權重，11/17 VLM 老師蒸餾用，見 spkit.distill）：沒有這欄或空字串＝1；負數或非有限值報錯。
    回傳 (len(rows),) float64，乘在取樣權重上；舊清單沒有 w 欄，結果全為 1，行為不變。"""
    out = np.ones(len(rows), np.float64)
    for i, r in enumerate(rows):
        v = r.get("w", "")
        if v is None or v == "":
            continue
        f = float(v)
        if not math.isfinite(f) or f < 0:
            raise ValueError(f"bad row weight {v!r} at row {i}")
        out[i] = f
    return out


def strong_photometric(x, mod):
    """強化光度擴增：EO 做色相／飽和度／亮度／對比／gamma（模組與環境同一組參數，維持相對關係）；IR 做亮度／對比／gamma。另加雜訊與 JPEG。"""
    import cv2
    C, H, W = x.shape
    gamma = random.uniform(0.6, 1.6); contrast = random.uniform(0.6, 1.5); bright = random.uniform(-0.15, 0.15)
    if mod == "EO":
        dh = random.uniform(-12, 12); ds = random.uniform(0.6, 1.4)
        for c0 in (0, 3):
            img = (np.clip(x[c0:c0 + 3].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + dh) % 180; hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0, 255)
            x[c0:c0 + 3] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).transpose(2, 0, 1).astype(np.float32) / 255.0
    m = x.mean()
    x = np.clip((x - m) * contrast + m + bright, 0, 1) ** gamma
    if random.random() < 0.5:
        x = x + np.random.normal(0, random.uniform(0.005, 0.03), x.shape).astype(np.float32)
    if random.random() < 0.3:
        q = random.randint(30, 80)
        for c in range(C):
            ok, buf = cv2.imencode(".jpg", (np.clip(x[c], 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
            x[c] = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    return np.clip(x, 0, 1).astype(np.float32)


def shift_scale(x):
    """小幅縮放與位移（±8% 尺度、±6% 位移），模擬偵測框不準與拍攝距離變化。"""
    import cv2
    C, H, W = x.shape
    s = random.uniform(0.92, 1.08); tx = random.uniform(-0.06, 0.06) * W; ty = random.uniform(-0.06, 0.06) * H
    M = np.array([[s, 0, (1 - s) * W / 2 + tx], [0, s, (1 - s) * H / 2 + ty]], np.float32)
    out = np.empty_like(x)
    for c in range(C):
        out[c] = cv2.warpAffine(x[c], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def resample_aug(x):
    """模擬不同拍攝距離：把 (C,H,W) 隨機縮小 2–6 倍再放大回來（模糊、鋸齒），再選擇性加高斯模糊。"""
    import cv2
    C, H, W = x.shape
    f = random.uniform(2.0, 6.0)
    out = np.empty_like(x)
    for c in range(C):
        small = cv2.resize(x[c], (max(int(W / f), 4), max(int(H / f), 6)), interpolation=cv2.INTER_AREA)
        out[c] = cv2.resize(small, (W, H), interpolation=random.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST)))
    if random.random() < 0.3:
        k = random.choice((3, 5))
        for c in range(C):
            out[c] = cv2.GaussianBlur(out[c], (k, k), 0)
    return out


NORM_BLACK = 8  # 與 crops.BLACK_T 相同：透視攤平的黑邊不列入統計


def image_norm_stats(arr, rows, mod):
    """每張影像（key）一組穩健統計：該影像所有模組切片的「模組通道」非黑像素，逐色彩通道取中位數與 1.4826·MAD（下限 2 灰階）。
    回傳 (len(rows), C, 2)，C＝IR 1／EO 3；同一 key 的列共用同一組。測試時對該影像的所有偵測模組算，與訓練一致。"""
    a = np.load(arr, mmap_mode="r") if isinstance(arr, str) else arr
    C = 1 if mod == "IR" else 3
    by_key = {}
    for i, r in enumerate(rows):
        by_key.setdefault(r["key"], []).append(i)
    out = np.zeros((len(rows), C, 2), np.float32)
    for ii in by_key.values():
        idx = np.sort(np.array([int(rows[i]["idx"]) for i in ii]))
        m = np.asarray(a[idx, 0][:, ::2, ::2]).astype(np.float32).reshape(-1, C)  # 隔點取樣，中位數幾乎不變、快 4 倍
        v = m[m.max(1) > NORM_BLACK]
        if len(v) < 100:
            v = m
        med = np.median(v, 0); mad = np.median(np.abs(v - med), 0) * 1.4826
        out[ii, :, 0] = med; out[ii, :, 1] = np.maximum(mad, 2.0)
    return out


def attach_norm(rows, arr, mod):
    """把影像內正規化統計掛到每一列（r["_norm"]＝(中位數, 尺度)），dataset 依此正規化。"""
    st = image_norm_stats(arr, rows, mod)
    for r, sv in zip(rows, st):
        r["_norm"] = (sv[:, 0].tolist(), sv[:, 1].tolist())


def attach_sim_norm(rows, sim_arr, sim_rows, mod):
    """模擬上色切片（和 --crops 逐列對齊）的影像內正規化統計，依 --sim-crops 的順序追加到 r["_norm_sim"]。
    統計必須從模擬切片本身算：模擬改變了每張影像的亮度分布（例如每張自動拉伸），借用原生切片的統計會正規化錯。"""
    st = image_norm_stats(sim_arr, sim_rows, mod)
    for r, sv in zip(rows, st):
        r.setdefault("_norm_sim", []).append((sv[:, 0].tolist(), sv[:, 1].tolist()))


def pick_norm(r, src, norm):
    """norm＝image 時這一列要用的統計：取到第 src 份模擬切片就用那份的統計，否則用原生的；norm 不是 image 時不正規化。"""
    if norm != "image":
        return None
    if src is not None:
        return r["_norm_sim"][src]
    return r.get("_norm")


class CropDS(torch.utils.data.Dataset):
    """arr 可以是 memmap 陣列或 .npy 路徑；路徑模式下每個 worker 自己開 memmap（Windows 的 worker 用 pickle 傳遞 dataset，整個 memmap 會被序列化）。"""

    def __init__(self, arr, rows, mod, train, p_resample=0.5, aug="basic", no_context=False, norm="none", sim=None, p_sim=0.0, no_feat=False,
                 hflip=True, vflip=True):
        self.rows, self.mod, self.train, self.p_resample, self.aug, self.no_context = rows, mod, train, p_resample, aug, no_context
        # 11/18：標註慣例有方向性（熱在模組左側幾乎從不是熱點），翻轉讓模型學成對稱；可分別關掉。亂數照樣抽，預設配方可重現
        self.hflip, self.vflip = hflip, vflip
        self.norm = norm
        # no_feat：四個特徵（相對溫度 3 個＋EO 裂縫數）一律歸零。外部切片沒有整張影像，算不出這些特徵；
        # 全部歸零才不會讓模型學到「特徵是 0 就是外部資料」的捷徑。
        self.no_feat = no_feat
        # sim：[(切片 .npy 路徑, 相對溫度特徵 (N,3))]，與 arr 逐列對齊的模擬上色版本；訓練時以 p_sim 機率隨機換成其中一份
        self.sim, self.p_sim, self._sim_arrs = (sim or []), p_sim, {}
        if isinstance(arr, str):
            self.arr_path, self._arr = arr, None
        else:
            self.arr_path, self._arr = None, arr

    def __len__(self):
        return len(self.rows)

    def _get_arr(self):
        a = getattr(self, "_arr", None)
        if a is None:
            a = np.load(self.arr_path, mmap_mode="r")
            self._arr = a
        return a

    def _get_sim_arr(self, k):
        d = self.__dict__.setdefault("_sim_arrs", {})
        if k not in d:
            d[k] = np.load(self.sim[k][0], mmap_mode="r")
        return d[k]

    def __getitem__(self, i):
        r = self.rows[i]
        sim = getattr(self, "sim", None)  # getattr：訓練中更新程式時舊物件沒有這個屬性
        src = random.randrange(len(sim)) if (self.train and sim and random.random() < getattr(self, "p_sim", 0.0)) else None
        x = (self._get_sim_arr(src) if src is not None else self._get_arr())[int(r["idx"])]
        if x.ndim == 3:  # 灰階 IR：(2,H,W)
            x = x.astype(np.float32)[:, None]  # (2,1,H,W)
            x = x.reshape(2, x.shape[2], x.shape[3])
        else:  # 原色：EO，或 --color 的 IR，(2,H,W,3) → (6,H,W)
            x = x.astype(np.float32).transpose(0, 3, 1, 2).reshape(6, x.shape[1], x.shape[2])
        nrm = pick_norm(r, src, getattr(self, "norm", "none"))  # getattr：訓練中更新程式時舊物件沒有這個屬性
        if nrm is not None:
            reps = x.shape[0] // len(nrm[0])  # 模組＋環境兩組通道
            med = np.tile(np.asarray(nrm[0], np.float32), reps)[:, None, None]
            sc = np.tile(np.asarray(nrm[1], np.float32), reps)[:, None, None]
            z = (x - med) / sc
            # IR 只在乎「比同影像的模組熱」：中位數對到 0.25、+12 個尺度飽和；EO 亮斑與暗弧都要：中位數對到 0.5、±4 個尺度飽和
            x = np.clip(z / 16.0 + 0.25, 0.0, 1.0) if self.mod == "IR" else np.clip(z / 8.0 + 0.5, 0.0, 1.0)
        else:
            x = x / 255.0
        if self.train:
            if random.random() < 0.5 and getattr(self, "hflip", True):
                x = x[:, :, ::-1]
            if random.random() < 0.5 and getattr(self, "vflip", True):
                x = x[:, ::-1, :]
            x = np.ascontiguousarray(x, dtype=np.float32)
            if self.aug == "strong":
                x = strong_photometric(x, self.mod)
            else:
                x = x * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08)
            if random.random() < self.p_resample:
                x = resample_aug(x)
            if self.aug == "strong":
                x = shift_scale(x)
        # eo_crack_count 只給 IR 用（跨模態線索）；對 EO 它來自同一張影像的 GT，是標籤洩漏，必須歸零
        eo_feat = float(r["eo_crack_count"]) if self.mod == "IR" else 0.0
        if src is not None:
            rm, rp, im = (float(v) for v in sim[src][1][int(r["idx"])])
        else:
            rm, rp, im = float(r["rel_mean"]), float(r["rel_p95"]), float(r["intra_max"])
        feat = np.array([rm / 50.0, rp / 50.0, im / 50.0, eo_feat], np.float32)
        if getattr(self, "no_feat", False):
            feat = np.zeros(4, np.float32)
        if getattr(self, "no_context", False):  # 只留模組本身的通道（原色前 3、灰階前 1）；getattr 讓訓練中被重新 import 的舊物件不出錯
            x = x[:3] if x.shape[0] == 6 else x[:1]
        y = CLASSES.index(r["label"]) if r["label"] in CLASSES else -1
        c = CAT_INDEX.get(r["cat"], -1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(feat), y, c


class Net(nn.Module):
    def __init__(self, arch, in_chans, n_feat=4, *, pretrained=True):
        super().__init__()
        import timm
        # 正式訓練預設不變；已有完整權重且 strict 載入的離線推論不必再下載初值。
        self.backbone = timm.create_model(arch, pretrained=pretrained, in_chans=in_chans, num_classes=0)
        d = self.backbone.num_features
        self.feat = nn.Sequential(nn.Linear(n_feat, 32), nn.GELU())
        self.head_cls = nn.Linear(d + 32, len(CLASSES))
        self.head_cat = nn.Linear(d + 32, len(ALL_CATS))

    def forward(self, x, f):
        h = torch.cat([self.backbone(x), self.feat(f)], 1)
        return self.head_cls(h), self.head_cat(h)


def split_rows(rows, groups_csv, fold, protocol, train_all, split_json=None):
    from spkit.data.splits import load_groups, fold_frames, within_group_split, json_fold_split
    g = load_groups(groups_csv)
    if train_all:
        return rows, []
    if protocol == "json":
        tr, va = json_fold_split(split_json, fold)
    else:
        tr, va = fold_frames(g, fold) if protocol == "group" else within_group_split(g)
    trs, vas = set(tr), set(va)
    # 外部切片（group＝EXT）不屬於任何折：一律放進訓練集，從不進驗證
    return [r for r in rows if r["frame"] in trs or r.get("group") == "EXT"], [r for r in rows if r["frame"] in vas and r.get("group") != "EXT"]


def evaluate(model, dl, device):
    model.eval()
    P_cls, P_cat, Y, C = [], [], [], []
    with torch.no_grad():
        for x, f, y, c in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc, lk = model(x.to(device), f.to(device))
            P_cls.append(F.softmax(lc.float(), 1).cpu()); P_cat.append(F.softmax(lk.float(), 1).cpu()); Y.append(y); C.append(c)
    return torch.cat(P_cls).numpy(), torch.cat(P_cat).numpy(), torch.cat(Y).numpy(), torch.cat(C).numpy()


def prf(pred, y, k):
    tp = int(((pred == k) & (y == k)).sum()); fp = int(((pred == k) & (y != k)).sum()); fn = int(((pred != k) & (y == k)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--mod", required=True, choices=("EO", "IR")); ap.add_argument("--groups", required=True)
    ap.add_argument("--fold", default="A"); ap.add_argument("--protocol", default="group"); ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--split-json", default=None, help="protocol=json 時的 {frame: fold} 檔"); ap.add_argument("--aug", default="basic", choices=("basic", "strong"))
    ap.add_argument("--no-context", action="store_true", help="不用環境切片，只看模組本身")
    ap.add_argument("--norm", default="none", choices=("none", "image"), help="image：以同影像所有模組的中位數／MAD 正規化輸入")
    ap.add_argument("--save-epochs", default="", help="逗號分隔的 epoch：存 ep{N}.pt；有驗證集時另存該 epoch 的驗證機率 val_probs_cls_ep{N}.npy（用來挑 epoch 數與門檻）")
    ap.add_argument("--save-val-every-epoch", action="store_true", help="每個 epoch 都存驗證機率 val_probs_cls_ep{N}.npy")
    ap.add_argument("--sim-crops", default="", help="逗號分隔：與 --crops 逐列對齊的模擬上色切片資料夾（build_crops --simulate-ironbow）；訓練時以 --p-sim 機率隨機換成其中一份（含其相對溫度特徵）；驗證只用 --crops")
    ap.add_argument("--p-sim", type=float, default=0.5)
    ap.add_argument("--no-feat", action="store_true", help="四個特徵一律歸零（外部切片沒有整張影像時用；推論時由權重裡的 no_feat 自動套用）")
    ap.add_argument("--pos-cats", default="", help="逗號分隔的成因類型：只把這些類型的熱點當正例，其他類型熱點改標正常（11/18：檢驗段 0 只報特定型態）")
    ap.add_argument("--no-hflip", action="store_true", help="訓練不做左右翻轉（11/18：熱在模組左右哪一側是標註慣例的一部分）")
    ap.add_argument("--no-vflip", action="store_true", help="訓練不做上下翻轉")
    ap.add_argument("--color", action="store_true", help="IR 切片是原色（build_crops --keep-color，形狀 (n,2,H,W,3)）；存進權重檔，推論時核對")
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--arch", default="convnext_tiny"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--anomaly-weight", type=float, default=8.0); ap.add_argument("--p-resample", type=float, default=0.5)
    ap.add_argument("--hardneg-json", default="", help="困難負例清單（JSON：frame|obj 的 list 或 dict 的鍵）：這些正常列的取樣權重乘 --hardneg-factor，正常列總權重不變（spkit.entity_weights.hardneg_sampler_weights）")
    ap.add_argument("--hardneg-factor", type=float, default=1.0)
    ap.add_argument("--ckpt", default="all", choices=("all", "last", "none"),
                    help="權重存檔：all＝原行為（最佳、--save-epochs、最後各存）；last＝只存最後一個；none＝都不存（只留驗證機率，D: 空間不足時用）")
    ap.add_argument("--entity-json", default="", help="{\"frame|obj\": 實體編號} 的 JSON：有編號的異常列按實體平分取樣權重、這些列的總權重不變（spkit.entity_weights）；沒列到的異常列（如外部資料）維持 --anomaly-weight")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda"
    arr = os.path.join(a.crops, f"crops_{a.mod}.npy")
    crop_hw = tuple(int(v) for v in np.load(arr, mmap_mode="r").shape[2:4])  # (H, W)，存進權重，推論時核對
    check_color_crops(np.load(arr, mmap_mode="r").ndim, a.mod, a.color)
    if a.color and a.norm == "image":
        raise SystemExit("[cls] --color 不支援 --norm image（影像內正規化統計是灰階做的）")
    rows = load_manifest(os.path.join(a.crops, f"manifest_{a.mod}.csv"))
    rows, n_relab = restrict_positive_cats(rows, a.pos_cats.split(","))
    if n_relab:
        print(f"[cls] --pos-cats {a.pos_cats}：{n_relab} 個其他類型熱點列改標正常", flush=True)
    if a.norm == "image":
        attach_norm(rows, arr, a.mod)
    sim = []
    for d in [x for x in a.sim_crops.split(",") if x.strip()]:
        srows = load_manifest(os.path.join(d, f"manifest_{a.mod}.csv"))
        ok = len(srows) == len(rows) and all(s_["key"] == r_["key"] and s_["obj"] == r_["obj"] and s_["idx"] == r_["idx"] for s_, r_ in zip(srows, rows))
        if not ok:
            raise SystemExit(f"[cls] {d} 的切片列與 --crops 不對齊")
        sarr = os.path.join(d, f"crops_{a.mod}.npy")
        if np.load(sarr, mmap_mode="r").shape != np.load(arr, mmap_mode="r").shape:
            raise SystemExit(f"[cls] {d} 的切片陣列形狀與 --crops 不同")
        feats = np.zeros((len(srows), 3), np.float32)
        for s_ in srows:
            feats[int(s_["idx"])] = (float(s_["rel_mean"]), float(s_["rel_p95"]), float(s_["intra_max"]))
        sim.append((sarr, feats))
        if a.norm == "image":
            attach_sim_norm(rows, sarr, srows, a.mod)  # 逐列對齊已在上面核對
    if sim:
        print(f"[cls] 模擬上色替換：{len(sim)} 份，p_sim={a.p_sim}", flush=True)
    tr, va = split_rows(rows, a.groups, a.fold, a.protocol, a.train_all, a.split_json)
    print(f"[cls] {a.mod} fold={a.fold} protocol={a.protocol} train={len(tr)} val={len(va)} arch={a.arch}", flush=True)
    in_chans = input_channels(a.mod, a.no_context, a.color)
    model = Net(a.arch, in_chans).to(device)
    # 類別權重：異常稀少
    ytr = np.array([CLASSES.index(r["label"]) for r in tr])
    w = torch.tensor([1.0, a.anomaly_weight, a.anomaly_weight], device=device)
    sampler_w = np.where(ytr == 0, 1.0, a.anomaly_weight)
    if a.entity_json:
        from spkit.entity_weights import balanced_sampler_weights
        with open(a.entity_json, encoding="utf-8") as f:
            ent_map = json.load(f)
        ents = [ent_map.get(f"{r['frame']}|{r['obj']}") for r in tr]
        sampler_w = np.asarray(balanced_sampler_weights([int(y) for y in ytr], ents, a.anomaly_weight), dtype=np.float64)
        hot = [e for e, y in zip(ents, ytr) if y != 0]
        print(f"[cls] 實體平分：異常列 {len(hot)}、有實體編號 {sum(e is not None for e in hot)}、有編號的實體 {len({e for e in hot if e is not None})}；"
              f"異常權重 最小 {sampler_w[ytr != 0].min():.3f}／最大 {sampler_w[ytr != 0].max():.3f}", flush=True)
    if a.hardneg_json:
        from spkit.entity_weights import hardneg_sampler_weights
        with open(a.hardneg_json, encoding="utf-8") as f:
            hard_keys = set(json.load(f))
        keys = [f"{r['frame']}|{r['obj']}" for r in tr]
        sampler_w, n_hit = hardneg_sampler_weights(list(sampler_w), [int(y) for y in ytr], keys, hard_keys, a.hardneg_factor)
        sampler_w = np.asarray(sampler_w, dtype=np.float64)
        if n_hit == 0:
            raise SystemExit(f"--hardneg-json 給了 {len(hard_keys)} 個鍵，但訓練列裡一個正常列都沒對上（鍵格式應為 frame|obj）")
        print(f"[cls] 困難負例：清單 {len(hard_keys)} 個、對上的正常列 {n_hit}、加權 ×{a.hardneg_factor}（正常列總權重不變）", flush=True)
    n_w = sum(r.get("w") not in (None, "") for r in tr)
    if n_w:
        print(f"[cls] 清單列權重 w：{n_w} 列帶 w（不套類別放大，取樣×損失＝w），w 總和 {row_weight_multiplier(tr).sum() - (len(tr) - n_w):.1f}", flush=True)
    sampler_w = apply_row_weights(sampler_w, ytr, tr, w.tolist())
    sampler =torch.utils.data.WeightedRandomSampler(torch.tensor(sampler_w, dtype=torch.double), num_samples=len(tr), replacement=True)
    dl_tr = torch.utils.data.DataLoader(CropDS(arr, tr, a.mod, True, a.p_resample, a.aug, a.no_context, a.norm, sim=sim, p_sim=a.p_sim, no_feat=a.no_feat,
                                                       hflip=not a.no_hflip, vflip=not a.no_vflip), batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    dl_va = torch.utils.data.DataLoader(CropDS(arr, va, a.mod, False, no_context=a.no_context, norm=a.norm, no_feat=a.no_feat), batch_size=256, shuffle=False, num_workers=a.workers) if va else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.1)
    best = (-1.0, None)
    for ep in range(a.epochs):
        model.train(); t = time.time(); tot = 0.0; nb = 0
        for x, f, y, c in dl_tr:
            x, f, y, c = x.to(device), f.to(device), y.to(device), c.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc, lk = model(x, f)
            loss = F.cross_entropy(lc.float(), y, weight=w)
            m = c >= 0
            if m.any():
                loss = loss + F.cross_entropy(lk.float()[m], c[m])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        msg = f"[ep {ep + 1}/{a.epochs}] loss={tot / max(nb, 1):.4f} {time.time() - t:.0f}s"
        if dl_va:
            pc, pk, y, c = evaluate(model, dl_va, device)
            pred = pc.argmax(1)
            parts = []
            f1s = []
            for k, name in enumerate(CLASSES):
                p, r, f1, tp, fp, fn = prf(pred, y, k); f1s.append(f1); parts.append(f"{name}:P{p:.3f}/R{r:.3f}/F{f1:.3f}(tp{tp},fp{fp},fn{fn})")
            m = c >= 0
            cat_acc = float((pk[m].argmax(1) == c[m]).mean()) if m.any() else float("nan")
            score = float(np.mean(f1s))
            msg += f" | {' '.join(parts)} | cat_acc={cat_acc:.3f} | macroF1={score:.4f}"
            if score > best[0]:
                best = (score, ep + 1)
                if a.ckpt == "all":
                    torch.save({"model": model.state_dict(), "arch": a.arch, "in_chans": in_chans, "epoch": ep + 1, "score": score, "no_context": a.no_context, "crop_hw": crop_hw, "norm": a.norm, "sim_crops": a.sim_crops, "p_sim": a.p_sim if sim else 0.0, "no_feat": a.no_feat, "color": a.color, "hflip": not a.no_hflip, "vflip": not a.no_vflip, "pos_cats": a.pos_cats}, os.path.join(a.out, "best.pt"))
                np.save(os.path.join(a.out, "val_probs_cls.npy"), pc); np.save(os.path.join(a.out, "val_probs_cat.npy"), pk)
                json.dump({"rows": [{"key": r["key"], "obj": r["obj"], "label": r["label"], "cat": r["cat"], "quad": r["quad"]} for r in va]}, open(os.path.join(a.out, "val_rows.json"), "w", encoding="utf-8"), ensure_ascii=False)
        save_eps = {int(v) for v in a.save_epochs.split(",") if v.strip()}
        if (ep + 1) in save_eps and a.ckpt == "all":
            torch.save({"model": model.state_dict(), "arch": a.arch, "in_chans": in_chans, "epoch": ep + 1, "no_context": a.no_context, "crop_hw": crop_hw, "norm": a.norm, "sim_crops": a.sim_crops, "p_sim": a.p_sim if sim else 0.0, "no_feat": a.no_feat, "color": a.color, "hflip": not a.no_hflip, "vflip": not a.no_vflip, "pos_cats": a.pos_cats}, os.path.join(a.out, f"ep{ep + 1}.pt"))
        if dl_va and (a.save_val_every_epoch or (ep + 1) in save_eps):
            np.save(os.path.join(a.out, f"val_probs_cls_ep{ep + 1}.npy"), pc)
            if not os.path.exists(os.path.join(a.out, "val_rows.json")):
                json.dump({"rows": [{"key": r["key"], "obj": r["obj"], "label": r["label"], "cat": r["cat"], "quad": r["quad"]} for r in va]}, open(os.path.join(a.out, "val_rows.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(msg, flush=True)
    if a.ckpt != "none":
        torch.save({"model": model.state_dict(), "arch": a.arch, "in_chans": in_chans, "epoch": a.epochs, "no_context": a.no_context, "crop_hw": crop_hw, "norm": a.norm, "sim_crops": a.sim_crops, "p_sim": a.p_sim if sim else 0.0, "no_feat": a.no_feat, "color": a.color, "hflip": not a.no_hflip, "vflip": not a.no_vflip, "pos_cats": a.pos_cats}, os.path.join(a.out, "last.pt"))
    print(f"[cls] done best macroF1={best[0]:.4f} at epoch {best[1]}", flush=True)


if __name__ == "__main__":
    main()
