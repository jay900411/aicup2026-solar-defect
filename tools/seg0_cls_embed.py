# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論，約 1 分鐘；只寫新資料夾、不覆寫）。可加 MODELS、OUT_ROOT。
# 段 0 模組切片在「只用訓練集標註」的模組分類器裡的嵌入（骨幹池化後的特徵，ConvNeXt-Tiny 768 維），給 tools/seg0_normality_knn.py
# 的正常模型分支用（FEAT_DIR＝輸出資料夾、FEATS＝['emb']）。不用共同訓練模型：它用過量測群，評估會失去獨立性。
# 只用測試影像切片與我們自己的模型，不讀任何標註。
import json, os, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), TORCH_HOME=str(ROOT/'cache/torch'), HF_HUB_OFFLINE='1')
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
import torch  # noqa: E402
import timm  # noqa: E402
_create = timm.create_model


def _no_download(*a, **k):  # 權重隨後由 checkpoint 載入，不需要下載 ImageNet 預訓練權重
    k['pretrained'] = False
    return _create(*a, **k)


timm.create_model = _no_download
from spkit.train_cls import CropDS, Net, load_manifest, attach_norm  # noqa: E402

MODELS = globals().get('MODELS', [('normep8', 'runs/cls/ir_rect_noctx_norm_all/ep8.pt'), ('v3a', 'runs/cls/ir_rect_noctx_all/ep12.pt')])
OUT_ROOT = ROOT/globals().get('OUT_ROOT', 'runs/research_20261113')
tgt_dir = ROOT/'runs/submit/v5c/crops_ir'; arr = str(tgt_dir/'crops_IR.npy')
seg0 = {f for sg in json.loads((ROOT/'runs/explore/test_segments.json').read_text(encoding='utf-8')) if sg['seg'] == 0 for f in sg['frames']}
report = {}
for name, ck_path in MODELS:
    t0 = time.time()
    out = OUT_ROOT/f'cls_embed_{name}'
    if out.exists():
        report[name] = 'exists, skipped'; continue
    ck = torch.load(ROOT/ck_path, map_location='cpu', weights_only=False)
    if not (ck['arch'] == 'convnext_tiny' and ck['in_chans'] == 1 and ck['no_context'] and tuple(ck['crop_hw']) == (128, 80)):
        raise SystemExit(f'{ck_path}: not a module-only 128x80 ConvNeXt-Tiny')
    norm = ck.get('norm', 'none')
    rows = load_manifest(tgt_dir/'manifest_IR.csv')
    if norm == 'image':
        attach_norm(rows, arr, 'IR')
    rows = [r for r in rows if pathlib.Path(r['key']).stem in seg0]
    model = Net(ck['arch'], 1).cuda(); model.load_state_dict(ck['model']); model.eval()
    dl = torch.utils.data.DataLoader(CropDS(arr, rows, 'IR', False, no_context=True, norm=norm), batch_size=512, shuffle=False, num_workers=0)
    embs = []
    with torch.no_grad():
        for x, f, _, _ in dl:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.backbone(x.cuda(non_blocking=True))
            embs.append(h.float().cpu().numpy())
    E = np.concatenate(embs)
    if E.shape[0] != len(rows) or not np.isfinite(E).all():
        raise SystemExit(f'{name}: bad embeddings {E.shape}')
    out.mkdir(parents=True)
    np.save(out/'emb.npy', E.astype(np.float16))
    (out/'index.json').write_text(json.dumps([[r['key'], int(r['obj'])] for r in rows]), encoding='utf-8')
    report[name] = {'rows': int(E.shape[0]), 'dim': int(E.shape[1]), 'norm': norm, 'sec': round(time.time() - t0)}
    del model; torch.cuda.empty_cache()
print('CLS_EMBED', json.dumps(report, ensure_ascii=False))
