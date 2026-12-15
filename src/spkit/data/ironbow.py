"""Ironbow 偽彩色 IR 的查表：從測試集彩色影像建立 256 階色盤（依亮度排序），反查（最近色 → 階數），
再以直方圖匹配把階數對應到灰階影像的強度分布。正向（灰階 → 彩色 → JPEG 往返）用於訓練擴增。"""
from __future__ import annotations
import json
import numpy as np
import cv2

BLACK_T = 8


def is_colored(img_bgr: np.ndarray, thresh: float = 2.0) -> bool:
    b, g, r = [img_bgr[..., i].astype(np.int32) for i in range(3)]
    nb = img_bgr.max(2) > BLACK_T
    if not nb.any():
        return False
    d = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b))[nb].mean() / 3
    return bool(d > thresh)


def fit_palette(pixels_bgr: np.ndarray, n: int = 256) -> np.ndarray:
    """pixels_bgr: (N,3) 非黑像素。依亮度分位數分成 n 階，每階取中位數顏色，再平滑。回傳 (n,3) BGR float。"""
    lum = 0.299 * pixels_bgr[:, 2] + 0.587 * pixels_bgr[:, 1] + 0.114 * pixels_bgr[:, 0]
    order = np.argsort(lum, kind="stable")
    px = pixels_bgr[order]
    bins = np.linspace(0, len(px), n + 1).astype(int)
    pal = np.zeros((n, 3), np.float32)
    for i in range(n):
        seg = px[bins[i]:bins[i + 1]]
        pal[i] = np.median(seg, axis=0) if len(seg) else pal[i - 1]
    for c in range(3):
        pal[:, c] = np.convolve(np.pad(pal[:, c], 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return pal


def nearest_index(img_bgr: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """每個像素找最近的色盤階數（0..n-1）；黑色像素回傳 0。"""
    h, w = img_bgr.shape[:2]
    px = img_bgr.reshape(-1, 3).astype(np.float32)
    out = np.zeros(len(px), np.int32)
    pal = palette.astype(np.float32)
    step = 65536
    for s in range(0, len(px), step):
        d = ((px[s:s + step, None, :] - pal[None, :, :]) ** 2).sum(2)
        out[s:s + step] = d.argmin(1)
    out = out.reshape(h, w)
    # 黑色（塗黑背景與其 JPEG 光暈）也是一個候選色：離黑色比離最近色盤色近者標為 -1
    d_black = (img_bgr.astype(np.float32) ** 2).sum(2)
    d_pal = ((img_bgr.reshape(-1, 1, 3).astype(np.float32)[:, :, :] - pal[out.reshape(-1)][:, None, :]) ** 2).sum(-1).reshape(h, w)
    out[d_black < d_pal] = -1
    out[img_bgr.max(2) <= BLACK_T] = -1
    return out


def equalize_frame(gray: np.ndarray) -> np.ndarray:
    """每張影格的直方圖等化：只算非黑像素（>BLACK_T），每個灰階值對到它在這張影格的中位排名（同值取中點），
    攤到 BLACK_T+1..255；黑色維持 0。11/17：真實段 0 偽彩色是直方圖等化型自動增益（每張色階分布近乎平坦），
    訓練灰階是線性增益；訓練與測試都先做這一步，讓兩邊同一個家族。"""
    g = np.asarray(gray)
    out = np.zeros(g.shape, np.uint8)
    m = g > BLACK_T
    if not m.any():
        return out
    h = np.bincount(g[m].ravel().astype(np.int64), minlength=256)[:256].astype(np.float64)
    cdf = np.cumsum(h)
    mid = (cdf - h / 2.0) / cdf[-1]
    lut = np.clip(np.round(BLACK_T + 1 + mid * (255 - BLACK_T - 1)), BLACK_T + 1, 255).astype(np.uint8)
    out[m] = lut[g[m].astype(np.int64)]
    return out


def chroma_down_bgr(col: np.ndarray, factor: int) -> np.ndarray:
    """把 BGR 影像的色度（YCrCb 的 Cr、Cb）降到 1/factor 解析度再放大回原尺寸，亮度不動；factor=1 原樣回傳。
    col：(H, W, 3) uint8 BGR；回傳同形狀 uint8。"""
    if factor <= 1:
        return col
    h, w = col.shape[:2]
    y, cr, cb = cv2.split(cv2.cvtColor(col, cv2.COLOR_BGR2YCrCb))
    small = (max(1, w // factor), max(1, h // factor))
    cr = cv2.resize(cv2.resize(cr, small, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    cb = cv2.resize(cv2.resize(cb, small, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def render_he_pseudocolor(gray: np.ndarray, palette: np.ndarray, jpeg_quality=95, chroma_down: int = 4) -> np.ndarray:
    """段 0 式成像（11/17）：每張直方圖等化（equalize_frame）→ 等化值線性攤到色盤階數 0..len(palette)-1 → 色盤顏色；黑色維持黑；
    再（選用）色度降到 1/chroma_down 解析度（亮度不動）、JPEG 4:4:4（jpeg_quality=None 不壓縮）。
    gray：(H, W) uint8 灰階（線性增益的訓練影像）；palette：(N, 3) BGR（IronbowLUT.palette）；回傳 (H, W, 3) uint8 BGR。
    依據：真實段 0 每張色盤階數分布近乎平坦（熵 0.985），色度在邊緣被平均（最接近色度降到 1/4）。"""
    pal = np.asarray(palette, np.float32)
    eq = equalize_frame(gray)
    m = eq > BLACK_T
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8)  # 四捨五入到最近的整數色（不截斷）
    col[~m] = 0
    col = chroma_down_bgr(col, int(chroma_down))
    if jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality),
                                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        col = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return col


def fit_index_to_gray(index_hist: np.ndarray, gray_hist: np.ndarray) -> np.ndarray:
    """直方圖匹配：階數分布 → 灰階分布，回傳 256 長的單調映射（兩個直方圖都只含非黑像素）。"""
    ci = np.cumsum(index_hist) / max(index_hist.sum(), 1)
    cg = np.cumsum(gray_hist) / max(gray_hist.sum(), 1)
    lut = np.zeros(256, np.uint8)
    for i in range(256):
        lut[i] = int(min(max(np.searchsorted(cg, ci[i], side="left"), 0), 255))
    return np.maximum.accumulate(lut)


def build_rgb_index_table(palette: np.ndarray) -> np.ndarray:
    """完整 256^3 的「BGR 顏色 → 最近色盤階數」表（uint8，16.7 MB），結果與 nearest_index 相同（平方歐氏距離）。有 CUDA 就用 GPU。"""
    pal = np.asarray(palette, np.float32)
    table = np.empty((256, 256, 256), np.int16)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        P = torch.tensor(pal, device=dev)
        gg, rr = torch.meshgrid(torch.arange(256, device=dev), torch.arange(256, device=dev), indexing="ij")
        for b in range(256):
            c = torch.stack([torch.full_like(gg, b), gg, rr], -1).reshape(-1, 3).float()
            d = ((c[:, None, :] - P[None, :, :]) ** 2).sum(-1)
            dmin, idx = d.min(1)
            idx = idx.to(torch.int16)
            idx[(c ** 2).sum(1) < dmin] = -1
            table[b] = idx.reshape(256, 256).cpu().numpy()
    except Exception:
        g, r = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        for b in range(256):
            c = np.stack([np.full_like(g, b), g, r], -1).reshape(-1, 3).astype(np.float32)
            d = ((c[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
            idx = d.argmin(1).astype(np.int16)
            idx[(c ** 2).sum(1) < d.min(1)] = -1
            table[b] = idx.reshape(256, 256)
    # 最大通道 <= BLACK_T 一律為黑
    b, g, r = np.meshgrid(np.arange(BLACK_T + 1), np.arange(BLACK_T + 1), np.arange(BLACK_T + 1), indexing="ij")
    table[b, g, r] = -1
    return table


QUANTILE_TARGETS = (54.0, 150.0)  # 測試集 200 張偽彩色影像反轉後，每張非黑像素 p1、p50 的中位數（只用影像統計，未用任何標註）


def stretch_for_palette(gray: np.ndarray, clip_frac: float = 0.009, lo_pct: float = 1.0, top: int = 254,
                        mode: str = "linear", targets=QUANTILE_TARGETS) -> np.ndarray:
    """模擬相機偽彩色的「每張影像自動調整溫度範圍」：非黑像素的 lo_pct 百分位保持不動，(100−clip_frac×100) 百分位拉到色盤頂端，
    更熱的被削平。依據：測試偽彩色影像反轉後每張最大值都是 254、約 0.9% 像素 ≥250、p99.9＝254，而原生灰階 p99.9 只有 216–233。
    塗黑區（≤BLACK_T）維持黑色。"""
    m = gray > BLACK_T
    v = gray[m]
    if v.size < 100:
        return gray.copy()
    lo = float(np.percentile(v, lo_pct)); hi = float(np.percentile(v, 100.0 - 100.0 * clip_frac))
    if hi - lo < 5:
        return gray.copy()
    g = gray.astype(np.float32)
    if mode == "quantile":  # 分段線性：p1→targets[0]、p50→targets[1]、(100−clip)%→top（形狀對齊測試偽彩色）
        mid = float(np.percentile(v, 50.0))
        if not (lo < mid < hi):
            return gray.copy()
        out = np.where(g <= mid, targets[0] + (g - lo) * (targets[1] - targets[0]) / (mid - lo),
                       targets[1] + (g - mid) * (top - targets[1]) / (hi - mid))
    else:  # linear：p1 不動、(100−clip)% 拉到頂端
        out = lo + (g - lo) * (top - lo) / (hi - lo)
    out = np.clip(out, BLACK_T + 1, top).round().astype(np.uint8)
    out[~m] = gray[~m]
    return out


class IronbowLUT:
    def __init__(self, palette: np.ndarray, index_to_gray: np.ndarray, rgb_table: np.ndarray = None):
        self.palette = np.asarray(palette, np.float32)
        self.index_to_gray = np.asarray(index_to_gray, np.uint8)
        self.rgb_table = rgb_table
        g2i = np.zeros(256, np.int32)
        last = 0
        for g in range(256):
            idxs = np.where(self.index_to_gray == g)[0]
            if len(idxs):
                last = int(np.median(idxs))
            g2i[g] = last
        self.gray_to_index = np.maximum.accumulate(g2i)
        # 亮度反查用：色盤每階的 BT.601 亮度（BGR 順序，和 cv2 的灰階轉換一致），強制沿階數嚴格遞增
        pl = 0.114 * self.palette[:, 0] + 0.587 * self.palette[:, 1] + 0.299 * self.palette[:, 2]
        self._pal_luma = np.maximum.accumulate(pl) + np.arange(len(pl)) * 1e-4
        self.mode = "nearest"  # "luma"：to_gray 改用亮度反查（11/17：段 0 偽彩色的色度在邊緣被平均）

    def to_gray_luma(self, img_bgr: np.ndarray) -> np.ndarray:
        """只用亮度反查：色度被平均或偏移時（影片 4:2:0、先存過 4:2:0 的 JPEG），亮度仍保留全解析度、沿色盤單調。"""
        y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        idx = np.interp(y, self._pal_luma, np.arange(len(self._pal_luma))).round().astype(np.int32)
        g = self.index_to_gray[np.clip(idx, 0, 255)].astype(np.uint8)
        g[(img_bgr.max(2) <= BLACK_T) | (y < 0.5 * self._pal_luma[0])] = 0
        return g

    def to_gray(self, img_bgr: np.ndarray) -> np.ndarray:
        if getattr(self, "mode", "nearest") == "luma":
            return self.to_gray_luma(img_bgr)
        if self.rgb_table is not None:
            idx = self.rgb_table[img_bgr[..., 0], img_bgr[..., 1], img_bgr[..., 2]].astype(np.int32)
        else:
            idx = nearest_index(img_bgr, self.palette)
        g = self.index_to_gray[np.clip(idx, 0, 255)].astype(np.uint8)
        g[idx < 0] = 0
        return g

    def colorize(self, gray: np.ndarray, jpeg_quality=90, sampling=None, chroma_down: int = 1) -> np.ndarray:
        """sampling：None／'420'＝OpenCV 預設（4:2:0）；'444'＝不做色度子取樣（測試集偽彩色是 q95、4:4:4，11/16 查證）。
        chroma_down：上色後、壓縮前把色度（YCrCb 的 Cr、Cb）降到 1/chroma_down 解析度再放大，亮度不動；
        1＝不處理。11/17：真實段 0 約 20% 像素偏離色盤、集中在邊緣，最接近色度被降解析度。"""
        if sampling not in (None, "420", "444"):
            raise ValueError(f"unknown JPEG chroma sampling {sampling!r}")
        if not isinstance(chroma_down, (int, np.integer)) or chroma_down < 1:
            raise ValueError(f"chroma_down must be an integer >= 1, got {chroma_down!r}")
        idx = self.gray_to_index[gray]
        col = self.palette[idx].clip(0, 255).astype(np.uint8)
        col[gray <= BLACK_T] = 0
        if chroma_down > 1:
            col = chroma_down_bgr(col, int(chroma_down))
        if jpeg_quality is not None:
            params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
            if sampling == "444":
                params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
            ok, buf = cv2.imencode(".jpg", col, params)
            col = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return col

    def save(self, path: str) -> None:
        json.dump({"palette_bgr": self.palette.tolist(), "index_to_gray": self.index_to_gray.tolist()}, open(path, "w"))

    @classmethod
    def load(cls, path: str, fast: bool = True) -> "IronbowLUT":
        """fast=True 時載入（或第一次建立並快取）256^3 顏色表，to_gray 變成查表。"""
        import os
        d = json.load(open(path))
        pal = np.array(d["palette_bgr"], np.float32)
        table = None
        if fast:
            tpath = os.path.splitext(path)[0] + "_rgb2idx_v2.npy"  # v2：含「黑色」候選（-1）
            if os.path.exists(tpath):
                table = np.load(tpath)
            else:
                table = build_rgb_index_table(pal)
                try:
                    np.save(tpath, table)
                except OSError:
                    pass
        return cls(pal, np.array(d["index_to_gray"], np.uint8), table)
