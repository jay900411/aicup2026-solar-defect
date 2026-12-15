# 低磁碟版 OBB 訓練（11/24）：Ultralytics 每輪存的 last.pt／best.pt 含優化器狀態，x 模型一次要好幾百 MB；
# 共用機 D: 只剩約 0.35 GB 時存檔會失敗（No space left on device）。這支把 trainer.save_model 換成只存 EMA 權重（半精度，約 110 MB）：
#   每輪直接覆寫 last_light.pt（不另存 best，尖峰只要約 110 MB）。訓練結束後 Ultralytics 找不到 best.pt 的例外會被接住。
# 用法：python -X utf8 tools/train_obb_lowdisk.py --data <yaml> --name <run> --model <start .pt> --project <dir> [--epochs 20 --imgsz 1280 --batch 4] [--kv k=v ...]
import argparse, copy, os, pathlib, sys, types


def parse_kv(items):
    out = {}
    for it in items:
        k, v = it.split('=', 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                v = {'true': True, 'false': False}.get(v.lower(), v)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--name', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--project', required=True); ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--kv', nargs='*', default=[])
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()
    out_dir = pathlib.Path(a.project)/a.name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f'refusing to overwrite {out_dir}')

    def light_save(trainer):
        ema = trainer.ema.ema if getattr(trainer, 'ema', None) else trainer.model
        ck = {'model': copy.deepcopy(ema).half(), 'train_args': vars(trainer.args), 'epoch': trainer.epoch,
              'best_fitness': trainer.best_fitness}
        wdir = pathlib.Path(trainer.save_dir)/'weights'; wdir.mkdir(parents=True, exist_ok=True)
        torch.save(ck, wdir/'last_light.pt')  # 直接覆寫一份（尖峰約 110 MB）；磁碟夠時才另存 best
        print(f'[lowdisk] epoch {trainer.epoch} saved; fitness {trainer.fitness} best {trainer.best_fitness}', flush=True)

    def hook(trainer):
        trainer.save_model = types.MethodType(light_save, trainer)

    model = YOLO(a.model)
    model.add_callback('on_pretrain_routine_end', hook)
    extra = parse_kv(a.kv)
    print(f'[lowdisk] data={a.data} model={a.model} epochs={a.epochs} imgsz={a.imgsz} batch={a.batch} extra={extra}', flush=True)
    try:
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=a.project, name=a.name, exist_ok=True,
                    workers=a.workers, plots=False, verbose=True, **extra)
    except Exception as e:  # 結束時找不到 best.pt／last.pt 會丟例外；輕量檔已經存好
        wdir = out_dir/'weights'
        if (wdir/'last_light.pt').exists():
            print(f'[lowdisk] post-train exception ignored (light weights present): {type(e).__name__}: {e}', flush=True)
        else:
            raise
    print('[lowdisk] done', flush=True)


if __name__ == '__main__':
    main()
