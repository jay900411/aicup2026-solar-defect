"""M11b：用東海 Drone 的熱斑框直接訓練熱斑偵測器（整張偽彩色影像，不轉灰階、不切模組）。在 5090 執行。

用法：python -B -X utf8 tools/train_tunghai_yolo.py --root <專案根目錄> [--model yolo11s.pt] [--epochs 40] [--name tunghai_yolo11s]
- 資料：raw/ext/tunghai_drone_v7/unstretched/<split>/images（拉回 640×512 的原圖）＋ extracted/<split>/labels（YOLO 正規化座標，不受拉伸影響）。
  先在 data/derived/tunghai_yolo_v7/ 建 images／labels 目錄（複製，不覆寫），寫絕對路徑的 data.yaml。
- 色彩擴增 hsv_h 0.02、hsv_s 0.6、hsv_v 0.4：吸收東海和段 0 的色盤差異（兩者都是 Ironbow 型、溫度順序一致）；空拍上下翻轉也開。
- 偵測器完全沒看過比賽資料，之後可直接用比賽訓練集的真標註當獨立檢驗。
"""
import argparse
import pathlib
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--model', default='yolo11s.pt'); ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--name', default='tunghai_yolo11s'); ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    R = pathlib.Path(a.root)
    src = R/'raw/ext/tunghai_drone_v7'
    dst = R/'data/derived/tunghai_yolo_v7'
    out = R/'runs/det'/a.name
    if out.exists():
        raise SystemExit(f'refusing: {out} exists')
    if not dst.exists():
        n = 0
        for split in ('train', 'valid', 'test'):
            (dst/split/'images').mkdir(parents=True); (dst/split/'labels').mkdir(parents=True)
            for p in sorted((src/'unstretched'/split/'images').glob('*.jpg')):
                shutil.copy2(p, dst/split/'images'/p.name)
                lab = src/'extracted'/split/'labels'/(p.stem + '.txt')
                shutil.copy2(lab, dst/split/'labels'/lab.name) if lab.exists() else (dst/split/'labels'/(p.stem + '.txt')).write_text('', encoding='utf-8')
                n += 1
        (dst/'data.yaml').write_text(f"path: {dst.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['fault']\n", encoding='utf-8')
        print(f'[data] copied {n} images to {dst}', flush=True)
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(dst/'data.yaml'), imgsz=640, epochs=a.epochs, batch=a.batch, workers=4, device=0, project=str(R/'runs/det'), name=a.name,
                hsv_h=0.02, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, seed=0, deterministic=False, plots=False, verbose=False)
    print('[train] done', flush=True)


if __name__ == '__main__':
    main()
