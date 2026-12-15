# 經 stdin 送到 5090（寫 C: 暫存 aicup_synth；不訓練）：做兩套「加上成像模糊」的段 0 尺度模擬切片（σ＝1.3 切片像素，11/28 用真實段 0 沒旗標模組的暗環分數與高頻／中頻比校準）。
#   merged2gsxb_s61＝merged2gsx_s61 全部列加模糊（訓練用的 --sim-crops）；simhe_s61b＝data/derived/crops_rect_simhe_s61 全部列加模糊（留出評分用）。
# 模糊：整張切片（含黑）做高斯模糊後四捨五入、截到 9～254，原本是黑（≤8）的像素維持原值；第二個通道（若有）原樣複製。已存在就拒絕。
import csv, json, pathlib, shutil, sys, tempfile
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
SB = 1.3
jobs = [(A / 'merged2gsx_s61', A / 'merged2gsxb_s61'), (ROOT / 'data/derived/crops_rect_simhe_s61', A / 'simhe_s61b')]
for src, dst in jobs:
    if dst.exists():
        raise SystemExit('exists: ' + dst.name)
info = {}
for src, dst in jobs:
    a = np.load(src / 'crops_IR.npy', mmap_mode='r')
    dst.mkdir(parents=True)
    out = np.lib.format.open_memmap(str(dst / 'crops_IR.npy'), mode='w+', dtype=a.dtype, shape=a.shape)
    chg = 0.0
    for i in range(a.shape[0]):
        c = np.asarray(a[i]); g = c[0]
        x = cv2.GaussianBlur(g.astype(np.float32), (0, 0), SB)
        x = np.clip(np.rint(x), 9, 254).astype(a.dtype); x[g <= 8] = g[g <= 8]
        out[i, 0] = x
        for ch in range(1, c.shape[0]):
            out[i, ch] = c[ch]
        if i % 5000 == 0:
            chg += float(np.abs(x.astype(np.float32) - g.astype(np.float32)).mean())
    out.flush(); del out
    shutil.copyfile(src / 'manifest_IR.csv', dst / 'manifest_IR.csv')
    info[dst.name] = {'rows': int(a.shape[0]), 'shape': list(a.shape[1:]), 'mean_abs_change_sampled': round(chg / max(1, (a.shape[0] + 4999) // 5000), 2)}
(A / 'DONE_SYNTH_2gsxb').write_text('merged2gsx_s61 blurred sigma 1.3; native shared with 2gsx', encoding='utf-8')
print(json.dumps(info))
