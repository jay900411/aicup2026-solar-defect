# 重現步驟（對應規則第 7 條：前處理、訓練、推論的原始碼與操作說明）

> **公開版說明（2026-12-12）**：這份是隊內重現紀錄的公開版，內容照原文，只改掉幾處內部紀錄。文中提到的 `docs/ops/submissions.md`、`docs/ops/experiments.md`、`docs/ops/backlog.md` 等是隊內研究紀錄，沒有公開，引用的行號只對隊內版本有效。最終答案用到的權重、合成資料與中間檔已在比賽結束後清除，下面的步驟無法原樣重跑，留作方法說明，需要時可依同一套程式重新訓練。做法說明見 `docs/disclosure.md`。


所有指令在專案根目錄的 `src/`、`tools/` 下；資料與權重放在 `<ROOT>`：工具用 `--root` 指定，遠端腳本用環境變數 `SP_ROOT` 指定。我們的 `<ROOT>` 在 GPU 主機的資料碟；Linux／Colab 可用 `/content/vision`。各機器的子目錄結構必須相同：

```
<ROOT>/data/train/9_16_train_set/train/{EO,IR}/{image,label}
<ROOT>/data/test/9_30_test_set/test/{EO,IR}/image
<ROOT>/data/evaluation_kit/author-kit_1012/{make_submission.py,test_images.csv}
<ROOT>/data/supplement/SolarDefectDataset_supplement/train_groups.csv
<ROOT>/data/derived/      （以下步驟產生）
<ROOT>/runs/              （訓練與推論輸出）
```
環境：`requirements/remote-windows.txt`（重建方式見 `requirements/README.md`）。所有 Python 指令加 `PYTHONPATH=<repo>/src`。

## 1. 前處理（一次性）
| 步驟 | 指令 | 產出 |
|---|---|---|
| Ironbow 查表 | `python tools/build_ironbow_lut.py --test-ir <test IR> --train-ir <train IR> --out <ROOT>/data/derived/ironbow_lut.json` | 偽彩色反查表（首次使用時另建 256³ 快取表） |
| 成因分群 | `python tools/verify_reason_clusters.py --train <train> --out <ROOT>/data/derived/reason_clusters.json` | 6 類成因與句子 |
| 標準句 | `python tools/text_score_check.py --clusters <ROOT>/data/derived/reason_clusters.json` | `canonical_sentences.json`（各類 medoid） |
| 偵測資料集 | `python tools/build_obb_dataset.py --train <train> --groups <groups.csv> --mod IR --protocol within --val-ratio 0.05 --out <ROOT>/data/derived/obb_IR_all --ironbow <lut>`（EO 同理，不加 --ironbow；多類別加 --multiclass） | YOLO-OBB 資料集 |
| 分類切片 | `python tools/build_crops.py --train <train> --groups <groups.csv> --mod IR --out <ROOT>/data/derived/crops_rect --rect --jitter 1`（EO 同理） | 矩形＋抖動模組切片 |
| 測試集分段（段 0、段 1…） | `python -X utf8 tools/test_flights.py --root <ROOT> --mod EO --thr 0.96 --probe-ir <ROOT>/runs/submit/v5c/cls_ir.json --out <新路徑>`：EO 的 ConvNeXt-T 特徵相似度 >0.96 相連，連通元件依大小排序。`--out` 會直接覆寫，先寫到新路徑再比對 | `runs/explore/test_segments.json`（138 段；repo 存一份 `docs/ops/test_segments.json`；11/17 重產逐一相同） |

## 2. 訓練
| 模型 | 指令 | 權重 |
|---|---|---|
| IR 偵測器 | `python src/spkit/train_obb.py --data <obb_IR_all>/data.yaml --name ir_all --model yolo11x-obb.pt --imgsz 1280 --epochs 60 --batch 4 --project <ROOT>/runs/det --kv hsv_h=0 hsv_s=0 flipud=0.5 close_mosaic=10` | `runs/det/ir_all/weights/best.pt` |
| EO 偵測器 | 同上，資料 `obb_EO_all`（或多類別 `obb_EO_all_mc`），不加 hsv 參數 | `runs/det/eo_all*/weights/best.pt` |
| 分類器 | `python src/spkit/train_cls.py --crops <ROOT>/data/derived/crops_rect --mod IR --groups <groups.csv> --train-all --out <ROOT>/runs/cls/ir_rect_all --epochs 14 --bs 128`（EO：--epochs 12 --bs 96） | `runs/cls/*_rect_all/last.pt` |

## 2b. 官方教學 baseline（v5 起為流程元件）
| 步驟 | 指令 | 產出 |
|---|---|---|
| 建環境 | `scripts/remote/setup_baseline_env.ps1`（conda-forge 建 `<ROOT>/envs/py312`，安裝官方 requirements） | `envs/py312` |
| 跑官方推論 | `scripts/remote/run_baseline.ps1`（官方 `aicup_tutorial code.zip` 的程式與權重，對測試集推論） | `runs/baseline_ref/submission.json` |
來源：AI CUP 2026 官方教學程式（PRB-FPN 偵測器＋Qwen2.5-0.5B 根因模型），依其授權使用並註明來源（規則第 8 條）。我們只用它的異常框位置，成因句仍用我們的規則與標準句。

## 3. 推論（產生 submission.json，全自動）
```
python src/spkit/run_test_pipeline.py --root <ROOT> --tag <名稱> \
  --det-eo <EO 偵測器> --det-ir <IR 偵測器> --cls-eo <EO 分類器> --cls-ir <IR 分類器> \
  --no-snap-colored --cat-mode rule --small-frac 0.2 [--mc-eo <EO 多類別> --mc-ir <IR 多類別> --thr-det-crack T --thr-det-hot T] \
  [--rule-thr-hot 0.5] [--thr-hotspot 0.05] [--base-sub <ROOT>/runs/baseline_ref/submission.json --base-labels crack,hotspot]
```
各版本的實際參數見 `scripts/remote/jobs/submit_*.ps1`（例如 v5＝`submit_v5.ps1`）。
```
```
輸出 `<ROOT>/runs/submit/<名稱>/submission.json`，最後一步自動跑官方 `make_submission.py --check`。

## 3b. v6 從已完成的模型輸出重組

程式版本 `c8fafc3` 已隔離部署到 5090 的 `<ROOT>\code_releases\v6-c8fafc3`。不覆寫既有 `code`，也不重跑偵測或 VLM。

從該程式版本執行以下指令。`<NEW_OUT>` 必須是 `<ROOT>/runs/submit/` 下不存在的新目錄；既有 v6 拒絕覆寫。

```bash
python -I tools/build_vlm_submission.py --root <ROOT> --out <NEW_OUT> --code-revision c8fafc3776c3cd7b2486e850ea16548605b23b04
```

- 輸入：v3a 的 det／cls／args／submission、EO_test 的 pdet 與原始 zs.npy、標準句、官方 test_images.csv、原推論 log。完整來源 SHA-256 寫入新目錄 manifest。
- 先重建不含 VLM 的基底並與 v3a 完整比較；缺列、重複 obj、非有限值或框不一致即停止。
- 固定 0.05、每圖 top-1；只有 VLM 分支受 top-1 限制，再與既有 CNN 裂縫取聯集。新 EO 裂縫可依舊規則改變 IR reason，但 IR 標籤及所有幾何不得改。
- 必須官方檢查 exit 0、來源指紋未變，才發布 submission.json 與 manifest.json；失敗只留 candidate 檔及檢查 log，不宣稱成功。
- 這是**快取重組重現**，不是從頭 GPU 推論或 Colab 重現。舊輸出缺推論當時的來源 hash，限制已寫在 manifest；不得以本次快取重組推稱全部交付條件已滿足。
- 本次全部測試已在遠端跑過：test_vlm_submission、test_assemble、test_kit_metric、test_ironbow_table、test_snap_equiv。最後一項對 EO／IR 各取 20 張。完整紀錄位於隔離程式目錄 regression.log。
- 已實際再次重組到 `runs/submit/v6_repro_check`，再次通過 kit，MD5 同為 `81ffbc47914a6c42ad72123be0f4f24e`，SHA-256 也完全一致。這驗證相同快取重組的確定性，不擴張為模型推論的跨平台重現結論。

## 3d. v8：v5c＋relhot 每張影像 top-1

在 `3ba063d97cea1f414cb561cf2964427ef254eec2` 版本執行（5090 隔離目錄 `code_releases/submit-3ba063d`）：

```bash
python -I tools/build_relhot_submission.py --root <ROOT> --out <NEW_OUT> --code-revision 3ba063d97cea1f414cb561cf2964427ef254eec2
```

- 鎖定 v5c、v3 的提交 MD5 與 v3 的 `relhot_ir.json` SHA-256；v3 與 v5c 的 det_ir／cls_ir／cls_eo 必須逐位元相同，參數只能在宣告的因素上不同。
- 先從快取模型輸出**逐字重組 v3 與 v5c**，任一不等即停止；候選再加 relhot 第一名 ≥0.3（同分保留 relhot 檔順序，等同 `tools/merge_relhot.py`），裂縫成因規則仍只看 CNN≥0.5。
- 差分檢查只允許 IR「正常→帶成因的熱點」；EO、框、物件數與既有異常不得變動。實際新增 319 個熱點。
- 實際產物 `runs/submit/v8_relhot` 與 `v8_relhot_repro`：兩次官方 checker exit 0、逐位元一致，MD5 `49410cc1c9ac36b7cf46fe83a992ddf3`。全部 14 支回歸測試在 5090 通過，log：`logs/relhot_3ba063d_regression.log`。

## 3c. v7 IR 整圖偵測器對照

來源與模型路線見 `docs/spec/v7-ir-detector.md`。在 `66b2f93fa58d51013889afb683999521b7231fd8` 版本執行：

```bash
python -I tools/build_ir_detector_submission.py --root <ROOT> --out <NEW_OUT> --code-revision 66b2f93fa58d51013889afb683999521b7231fd8
```

`<NEW_OUT>` 必須是遠端 `runs/submit` 內未存在的新目錄。程式鎖定已記錄的 v5/v5c/官方 baseline 指紋，重新播放 IoU 0.3 的映射；來源錯位、無法重建 v5 聯集、EO 或既有原因變動即停止。只保留 baseline 標記的 IR 異常，其他 CNN-only 熱點變正常；不改框、不新增文字、不上傳。

- 5090 隔離版本：`code_releases/submit-66b2f93`。
- 實際產物：`runs/submit/v7_ir_detector` 與 `v7_ir_detector_repro`，兩者 submission MD5 同為 `9303e4908d2a15cce12ce2b8dbd756a6`；兩次官方 checker exit 0。
- 全部既有測試與新增測試在 5090 跑過；log：`logs/ir_detector_66b2f93_regression.log`。幾何回歸使用訓練影像，查表回歸使用固定色盤 JPEG 測試圖，不當成模型品質驗證。
- 另在 `5fea11f` 執行 `python -I tests/test_ir_detector_recipe.py <ROOT>`，直接由 v5 的 det/cls/pdet 與標準句重播 v5 和 v7，均逐物件等值。
- 直接組裝配方沿用 v5：兩個 pdet 門檻 0.5、EO CNN 0.5、`rule_cls_ir=原IR CNN`、`rule_thr_hot=0.5`、round_coords=1；只有 IR 異常 CNN 來源停用（`thr_hot=1.1` sentinel，機率已驗證皆在 [0,1]）。因此仍保留原成因頭與高信心規則，不是把 CNN 的所有用途刪掉。
- 這仍是已固定模型輸出的重播，不等於跨平台從頭推論／Colab 驗收；這一限制不隱藏。

## 3e. v16_a／v16_b：從中間檔重產（2026-11-16 驗證，逐位元相同）

- 中間檔不進 repo，在 11/16 交接包的 `chain_v16/`，雜湊見 `docs/ops/artifacts.md`。
  - 12/05 起本機另有一份：`<UPLOAD>/_final_chain_work/chain_v16/`。8 個檔從工作暫存區複製過去，SHA-256 都和 artifacts.md 相同。用它跑本節指令（評分套件用 `<UPLOAD>/_final_chain_work/kit`），5 步 MD5 全部通過，v16_a、v16_b 和上傳檔逐位元相同。
- 指令：`bash scripts/handover/rebuild_v16.sh <chain_v16 資料夾> <官方評分套件資料夾> <輸出資料夾>`。
- 步驟：
  1. v12B 幾何前底版，加上補判 99 個熱點；
  2. 拿掉 10 個弱證據裂縫；
  3. 套新框，得到 v16_a；
  4. 回到第 2 步的檔，加 87 個熱點，再套新框，得到 v16_b。
- 每一步都核對 MD5（v16_a `7d17c0ef…`、v16_b `9683b78a…`）。
- **Colab 版**：`scripts/colab/rebuild_v16_colab.ipynb`。不需要 GPU、影像與 token；第一格寫明要上傳到 Drive `aicup2026_colab/` 的 3 個 zip（repo dev 快照用 `git -c core.autocrlf=false archive` 打包，否則 Windows 打出的 `.sh` 是 CRLF、bash 會失敗；`chain_v16`；官方套件的 `make_submission.py`、`test_images.csv`），最後一格比對兩份 MD5。2026-11-16 在本機用同一份筆記本模擬（不掛 Drive）通過；Colab 實跑待驗證。

## 3f. v16_b → v39a（最終檔候選）：組檔鏈（2026-11-30 整理）

- 最終檔候選是 `v39a_v35d_plus_v38c_seg0boxes`，MD5 `175588b7494a20e66cf10364f2b77a5b`（submissions.md:15）。**之後又接了兩步到最終答案 v53a，見 3g。**
- 起點是 3e 的 v16_b（MD5 `9683b78a4a669ba9718b6aaaddb0b52e`，submissions.md:2115）。中間共 15 步改到提交檔內容，分成一條主線、兩條支線。
- 15 步的組檔都是純 Python：只讀自家的提交檔、名單和框幾何檔，不讀影像、不讀標註。要用 GPU 的是更上游的框幾何檔和挑選名單（見本節最後一段）。
- 11/30 在本機記憶體裡把 15 步都重算了一次：停在寫檔前一行，或用 `--dry`，沒寫任何檔。15 個 MD5 都和紀錄相同。
- 這次重算用的是作業區存著的名單與 GPU 輸出檔，其中不少不在 repo，見「缺口」。
- **11/30 已處理**（主 session）：
  - 作業區原本放在一個背景工作的暫存資料夾裡，工作刪掉就會消失。重現要用的部分已複製到 `<UPLOAD>/_final_chain_work/`（結構同 `$AICUP_WORK`：`kit/`、`v17/`、`v20/`、`final/`，約 275 MB）。重現時設 `AICUP_WORK=<UPLOAD>/_final_chain_work`。
  - 12/05 又從暫存區補進兩樣，都核對過雜湊：
    - `chain_v16/`：3e 重產 v16 用的 8 個中間檔，重產已驗證。
    - `orgdocs/`：官方評分套件、baseline、資料集的 README，查評分套件版本時用。
    - 補完後用程式檢查：3e～3g 點名的 45 支程式裡，沒有任何直接寫出的檔名只存在暫存區（植入的正對照有抓到）。用變數組出的檔名這個檢查看不到。
  - 用這份副本實跑 `build_v34x.py`（取它組出的內容照寫檔方式序列化），v35c 的 MD5 `4008aa2c…` 相同；repo 版 `build_v25.py`、`build_v26.py`（不寫檔）的統計和紀錄相同（換框 36,550、27,451）。
  - A2～A6 與 A1 的兩支轉檔程式已收進 `tools/final_chain/`（只改寫死路徑那一行，逐行比對過）；C1 已修並實跑（產物逐位元相同）；D2 的雜湊已記在 artifacts.md；D3 已更正。

### 符號

- `<UPLOAD>`：上傳資料夾。每版一個子資料夾，裡面是 `submission.json`。
  - 本節的本機程式預設讀 `Path.home() / 'Downloads/aicup_upload'`（例如 `tools/seg0_blob/build_v39.py:5`、`tools/seg0_blob/build_v34x.py:7`）。12/05 起可用環境變數 `AICUP_UPLOAD` 指到別處：16 支程式都改了，沒設時行為不變。上傳檔放在 repo 根目錄下的 `aicup_upload/`（`.gitignore` 已排除）時，重現時設 `AICUP_UPLOAD=<repo>/aicup_upload`、`AICUP_WORK=<repo>/aicup_upload/_final_chain_work`。2026-12-09 起，作業區副本與中間版本已刪，只留最終答案 v53a；GPU 主機上整個專案資料夾（權重、合成資料、框幾何輸出、比賽資料、模型快取、環境）也已刪除。本文件的步驟從此無法原樣重跑，留作方法說明。
- `$AICUP_WORK`：作業根目錄（`tools/v33a_chain/README.md:7`），不在 repo。
  - 底下要有 `kit/`（官方評分套件的 `make_submission.py`、`test_images.csv`）、`v20/`、`v20/hn_r1/`。
  - 第 1～3 步另外用到 `v17/`、`final/`。
- `<ROOT>`（SP_ROOT）：GPU 主機上的資料根目錄，結構同本文件開頭。

### 依賴關係

```
主線      v16_b ─EO 框→ v17_geoEO ─標籤＋刪框→ f1_bundle ─EO 框＋1 個裂縫→ v25
          v25 ─段 0 熱點改正常→ v33a → v34i → v34k → v35c
灰階支線  v25 ─補回灰階 58 個→ v30a → v35a → v35b → v35d    （v35d＝v35c 的標籤＋灰階 58 個）
IR 框支線 v25 ─IR 框→ v26_ir_ens2flip ─套到 v35c→ v38 ─只取段 0→ v38c
最後      v35d 的標籤 ＋ v38c 的段 0 IR 框 → v39a
```

- v24a（submissions.md:1002）不在鏈上：v25 是疊在 f1_bundle 上（submissions.md:941、964）。
- v34i、v34k、v35c 都由 `build_v34x.py` 從 v25 直接重組（`tools/seg0_blob/build_v34x.py:27-37`），不讀前一版的檔。
  - 重組的內容是 v33a 的 70 個，加上一份累加名單。
- v35d 實際是灰階支線的三支搬移程式產生的（submissions.md:360、254、215），不是在 v35c 上直接補 58 個。
  - 兩種做法的結果逐位元相同（11/30 記憶體重算，見第 11 步）。

### 步驟表

| # | 輸出資料夾（`<UPLOAD>/`） | 改了什麼 | 組檔程式 | 預期 MD5（出處） | 11/30 重算 |
|---|---|---|---|---|---|
| 1 | `v17_geoEO` | **EO 框**：fold A＋fold D 兩個偵測器，各 4 個翻轉方向平均，再套現行混合。EO 35,281 個框座標改變；49 個新框沒過檢查，保留原框。IR、標籤不動（submissions.md:1955-1960） | GPU：`tools/geometry_v17.py`；轉檔不在 repo（A1）；組檔：`tools/compose_geometry.py --apply EO`（submissions.md:1978） | `993a193efdaebf443183b94a7eef814a`（submissions.md:1959） | 相符（a） |
| 2 | 不在 `<UPLOAD>`，在 `$AICUP_WORK/final/f1_bundle/` | **標籤**：26 個熱點改正常（段 3 灰階 7 個、VLM 否決名單 19 個）。**刪框**：IR 碎框 45 個、重複正常框 4 個（backlog.md:412-414） | `tools/final_chain/build_final.py`（11/30 收進 repo） | `2edfe9e57b0aecedb667ff434430ccfa`（backlog.md:411；submissions.md:1003 只寫前 8 碼） | 相符（b） |
| 3 | `v25_eoms_glob_crack1` | **EO 框**：兩個偵測器 × 1280／1600／1920 × 4 個翻轉平均，外緣邊再固定位移；換 36,550 個、保留 167 個。**裂縫**：`test_471:20` 正常改裂縫（submissions.md:944-964） | GPU：`tools/geometry_v25.py`；組檔：`tools/final_chain/build_v25.py`（11/30 收進 repo；submissions.md:959） | `300658af95cf1bae189b9925c3625e5e`（submissions.md:958） | 相符（b） |
| 4 | `v33a_v17a_2f_noframe70` | **標籤**：段 0 熱點 70 個改正常、拿掉成因（submissions.md:451） | `tools/v33a_chain/build_v33a.py`（tools/v33a_chain/README.md:17；submissions.md:450 寫的是作業區原檔） | `e19afa027f6d368109b118aebf383499`（submissions.md:450） | 相符（c） |
| 5 | `v34i_plus_2gsxb_low60_from226` | **標籤**：再 60 個熱點改正常（submissions.md:315） | `tools/seg0_blob/build_v34x.py`（submissions.md:314） | `60f35d8389924613419ab0fd6e45837d`（submissions.md:314） | 相符（c） |
| 6 | `v34k_v34i60_plus_leftband37` | **標籤**：再 37 個熱點改正常（submissions.md:281） | 同上（submissions.md:280） | `aaceec855cd3dc967a1350bc72a11c08`（submissions.md:280） | 相符（c） |
| 7 | `v35c_v34k_plus_rest103` | **標籤**：再 103 個熱點改正常；熱點 931、裂縫 57、正常 63,705（submissions.md:238） | 同上（submissions.md:239） | `4008aa2c306fcfdff4864c75b313e7c1`（submissions.md:238） | 相符（c） |
| 8 | `v30a_restore_gray58` | **標籤**：v25 的 58 個灰階模組正常改熱點。框用 v25 的，成因句用 v11 的原句（submissions.md:622-626） | `tools/select_restore_gray58.py` → `tools/compose_additions.py --label hotspot`（submissions.md:642） | `c20f43360c6ff2ef4e5cfd97c37ad7e0`（submissions.md:627） | 相符（d） |
| 9 | `v35a_v33a_restore_gray58` | **標籤**：v33a＋同一批 58 個（submissions.md:364） | `tools/v33a_chain/rebase_private_on_v33a.py`（submissions.md:360） | `c02a282c53c0def6b3dc8a96332981a1`（submissions.md:364） | 相符（d） |
| 10 | `v35b_v34k_restore_gray58` | **標籤**：v34k＋同一批 58 個（submissions.md:259） | `tools/v33a_chain/rebase_private_v33a_to_v34k.py`（submissions.md:254）；C1 已於 11/30 修好並實跑 | `56215c590620d19b7f46bdcf97348416`（submissions.md:259） | 相符（d） |
| 11 | `v35d_v35c_restore_gray58` | **標籤**：v35c＋同一批 58 個；熱點 989、裂縫 57、正常 63,647 | `tools/v33a_chain/rebase_private_v34k_to_v35c.py`（submissions.md:215） | `aa3d16c3ff6ace06ec4c504fe3bd1cb4`（submissions.md:221；35） | 相符（d）；捷徑也相符（e） |
| 12 | `v26_ir_ens2flip` | **IR 框**：主偵測器 3 個翻轉＋fold D 4 個方向平均；換 27,451 個、保留 210 個；標籤不動（submissions.md:900-907）。這份上傳已撤回（submissions.md:883），但 v38 用它的框 | GPU：`tools/geometry_v26_ir.py`；組檔：`tools/final_chain/build_v26.py`（11/30 收進 repo；submissions.md:905） | `69c3835f66d212e39c9f4883eacb8056`（submissions.md:904） | 相符（b） |
| 13 | `v38_v35c_irens_biascorr` | **IR 框**：用 v26 的框，偽彩色每條邊往內收約 0.1 px；換 27,449 個、保留 538 個。v35c 的標籤與 EO 框不動（submissions.md:73-77）。依登記沒上傳（submissions.md:55） | `tools/seg0_blob/build_v38_boxes.py`（submissions.md:74） | `8721d29d7d8ffd1f53f419a141b645bf`（submissions.md:77） | 相符（c） |
| 14 | `v38c_v35c_irens_seg0only` | **IR 框**：只有段 0 換成 v38 的框（14,417 個），其他同 v35c（submissions.md:59） | `tools/seg0_blob/build_v38c_boxes.py`（submissions.md:58） | `e1984887c30a6460353c9a98767a356f`（submissions.md:61） | 相符（c） |
| 15 | `v39a_v35d_plus_v38c_seg0boxes` | **標籤**用 v35d 的（和 v35c 差 58 個），**段 0 IR 框**用 v38c 的（14,417 個）；熱點 989、裂縫 57、正常 63,647 | `tools/seg0_blob/build_v39.py`（submissions.md:39 寫的是作業區原檔；repo 版只把 kit 路徑改成 `$AICUP_WORK/kit`） | `175588b7494a20e66cf10364f2b77a5b`（submissions.md:15、25、41） | 相符（c） |

11/30 重算的方式（都沒寫檔）：

- (a) 用 repo `tools/compose_geometry.py` 的函式，照它 `main()` 的流程套作業區的 `v17/compose_ens2flip_hyb_EO_final.json`。保留原框 49 個，和紀錄相同。
- (b) 執行作業區的組檔程式，不帶 `--out`，或停在寫檔前一行。第 3、12 步用作業區存的 GPU 輸出副本 `v20/geo25/EO.json`、`v20/geo26/IR.json`。
- (c) 執行 repo 程式，停在寫檔前一行；第 5～7 步用 `--dry`。
- (d) 照程式的同一套邏輯另寫一段在記憶體算，沒有直接執行程式。第 9～11 步接在重算出來的 v30a、v33a、v34k、v35c 後面算。
- (e) 捷徑：在 v35c 上用 `compose_additions.py` 的邏輯，補 `docs/ops/v30a_restore_gray58_objects.json` 的 58 個，MD5 也是 `aa3d16c3…`。
  - 這樣不必經過第 9、10 步，也不需要 pw 檔（C2）。
  - 這是照同樣邏輯另寫的；直接跑程式寫檔這一步沒實跑。
- repo 版和作業區原檔逐行比過（11/30）：`build_v33a.py`、`build_v34x.py`、`build_v38_boxes.py`、`build_v38c_boxes.py`、`build_v39.py`、`ens_bias.py`、`make_v35c_list.py` 都只差路徑寫法。`rebase_private_v33a_to_v34k.py` 除外，見 C1。

### 各步的輸入（上一步的檔以外；步驟編號同上表）

- **第 1 步 v17_geoEO**
   - GPU：`tools/geometry_v17.py` 前面加設定 `MODS = ('EO',); OUT_DIR = 'runs/geometry_v17b'; LIMIT = 0; SECOND = {'EO': 'runs/det/eo_foldD_b2/weights/best.pt'}`。
     - 輸出 `<ROOT>/runs/geometry_v17b/EO.json`，用其中的 `ens2flip/hyb`（experiments.md:9813）。
     - 送到 GPU 主機的程式＝這段設定＋repo 版，其餘逐字相同（11/30 比對）。設定本身不在 repo。
   - GPU 主機上還要有：
     - `code_releases/edgesnap-20261112b`、`code_releases/combo-b111890`（`tools/geometry_v17.py:14-15`）；
     - `runs/geometry_v13_raw`（:26）、`runs/selftrain_seg0_r2/summary.json`（:35）、`runs/submit/v5c/det_eo.json`（:123）；
     - fold D 權重（artifacts.md:70）。
   - 組檔：`<UPLOAD>/v16_b`，加上作業區的 `v17/compose_ens2flip_hyb_EO_final.json`（`old`＝v16_b 的現行框、`new`＝新框）和 parts 檔。
- **第 2 步 f1_bundle**
   - `<UPLOAD>/v17_geoEO`，程式會核對 MD5。
   - `$AICUP_WORK/v20/v20_positions.json`：灰階 7 個，以及用來核對的 IR 碎框 45 個。
   - `$AICUP_WORK/v20/bags.json`：兩份 VLM 否決名單（v10 的 128 個、v19 的 80 個）。取兩份的交集裡現在還是熱點的，共 19 個。
   - 碎框、重複框由程式依幾何規則重算：碎框是面積 <0.5 倍中位、而且 ≥30% 落在較大框內；重複框是同影像兩個正常框 IoU ≥0.9。
- **第 3 步 v25**
   - GPU：`tools/geometry_v25.py` 前面加設定 `OUT_DIR = 'runs/geometry_v25'; LIMIT = 0`。
     - 送出的程式＝設定＋repo 版，其餘逐字相同。
     - 輸出 `<ROOT>/runs/geometry_v25/EO.json`，用其中的 `ms_glob/hyb`。
   - GPU 主機上還要有：
     - `runs/geometry_v17b/EO.json`，重現檢查用（`tools/geometry_v25.py:7、24`）；
     - `runs/submit/v5c/det_eo.json`（:189）、兩個 code_releases（:15-16）；
     - EO fold A、fold D 權重（artifacts.md:7、70）。
   - 組檔：
     - 輸入 f1_bundle（程式核對 MD5）、`<UPLOAD>/v17_geoEO`、上面的 EO.json、kit。
     - 指令 `build_v25.py --geo <EO.json> --out <輸出>`。
- **第 4 步 v33a**
   - `<UPLOAD>` 的 v25（核對 MD5，`build_v33a.py:9`）與 v17_geoEO（用來對到 v5c 的物件編號）。
   - `$AICUP_WORK/v20/hn_r1/v33a_sets.json`：70 個名單，由 `select_v33a.py` 產生（`build_v33a.py:24`）。
   - `$AICUP_WORK/v20/coverage_guard.py`（`build_v33a.py:35`）。
   - `docs/ops/test_segments.json`：用環境變數 `AICUP_REPO` 找，預設是目前資料夾。
   - kit。
   - 估虛無用的檔：`v20/cells_20261121.json`、`v20/bags_f0055.json` 與 6 份 `v20/*_positions.json`（`build_v33a.py:39-48`）。
     - 它們不影響輸出，但缺了程式會在寫檔前中止。
   - 程式最後還會寫 `$AICUP_WORK/v20/v33a_positions.json`（:71）。
   - 名單的上游（要 GPU）見 `tools/v33a_chain/README.md:9-17`。
- **第 5～7 步 v34i、v34k、v35c**（同一支 `build_v34x.py`，用法見 `build_v34x.py:2`）
   - 三步共用的輸入：
     - `<UPLOAD>` 的 v25（核對 MD5）、v17_geoEO；
     - `<UPLOAD>` 的 v33a，用來核對差異只在名單上（`build_v34x.py:41-43`）；
     - `$AICUP_WORK/v20/hn_r1/v33a_sets.json`（:27）、`$AICUP_WORK/v20/coverage_guard.py`（:44）、kit。
   - 各步的名單：
     - v34i：`docs/ops/v34d_v34i_lists_20261128.json` 的 `v34i` 鍵（60 個）。要先抽成單獨的 JSON 清單：程式讀的是鍵的清單（:27），直接給合併檔會錯。
     - v34k：`docs/ops/v34k_list_20261128.json`（97 個＝v34i 的 60 個＋37 個）。
     - v35c：`docs/ops/v35c_list_20261129.json`（200 個＝97＋103）。由 `tools/seg0_blob/make_v35c_list.py` 產生，用 `tools/seg0_blob/diff_v35c.py` 核對。
   - 三份名單都和作業區當時用的那份逐項相同（11/30 比對）：`v20/hn_r1/v34i_list.json`、`v34k_list.json`、`v35c_list.json`。
- **第 8 步 v30a**
   - `<UPLOAD>/v25…`，加上 repo 內的物件清單 `docs/ops/v30a_restore_gray58_objects.json`。
   - 要重跑選取的話，`select_restore_gray58.py` 另外讀 `<UPLOAD>` 的 v11_drop10crack、v11_drop93gray、v17_geoEO、v19_reshoot35（`tools/select_restore_gray58.py:47-50`）。
   - 覆蓋檢查用 `tools/coverage_check.py`。
- **第 9～11 步 v35a、v35b、v35d**（三支搬移程式，每支一次處理三份檔：灰階 58、pw_A2、pw_A3）
   - 第 9 步讀 `<UPLOAD>` 的 v25、v33a、v30a、`pw_A2_v25_noseg1crack14`、`pw_A3_v25_f2gray9`（`rebase_private_on_v33a.py:9-10、20、25-26`）。
   - 第 10 步讀 v25、v33a、v34k、v35a、`pw_A2_v33a_noseg1crack14`、`pw_A3_v33a_f2gray9`（`rebase_private_v33a_to_v34k.py:9-10、19、25`）。
     - 後兩份是第 9 步一起寫出的。
   - 第 11 步讀 v34k、v35c、v35b、`pw_A2_v34k_noseg1crack14`、`pw_A3_v34k_f2gray9`（`rebase_private_v34k_to_v35c.py:10-11、20、26`）。
   - 三支都要 `$AICUP_WORK/kit`。
- **第 12 步 v26_ir_ens2flip**
   - GPU：`tools/geometry_v26_ir.py` 前面加設定 `OUT_DIR = 'runs/geometry_v26_ir'; LIMIT = 0`。
     - 送出的程式＝設定＋repo 版，其餘逐字相同。
     - 第二偵測器用程式預設的 `ir_foldD_b2`（`tools/geometry_v26_ir.py:23`）。
     - 輸出 `<ROOT>/runs/geometry_v26_ir/IR.json`，用其中的 `ens2flip/hyb`。
   - GPU 主機上還要有：
     - `runs/geometry_v13_raw/IR.json`（:24）、`runs/submit/v5c/det_ir.json`（:128）；
     - 兩個 code_releases（:14-15）、色盤 `data/derived/ironbow_lut.json`（:32）；
     - IR fold A、fold D 權重（artifacts.md:8、74）。
   - 組檔：
     - 輸入 `<UPLOAD>` 的 v25、v17_geoEO（都核對 MD5）、上面的 IR.json、kit。
     - 指令 `build_v26.py --geo <IR.json> --out <輸出>`。
- **第 13 步 v38**
   - `<UPLOAD>` 的 v25、v26_ir_ens2flip、v35c（`build_v38_boxes.py:10-12`），以及 `docs/ops/test_segments.json`。
   - 收縮量寫死在 `build_v38_boxes.py:13`，來自 `tools/seg0_blob/ens_bias.py`。它只比 v25 與 v26 兩份上傳檔（submissions.md:73）。
- **第 14 步 v38c**：`<UPLOAD>` 的 v35c、v38（`build_v38c_boxes.py:9-10`），以及 `docs/ops/test_segments.json`。
- **第 15 步 v39a**
    - `<UPLOAD>` 的 v35c、v35d、v38c（`build_v39.py:7`），以及 `$AICUP_WORK/kit`（:23）。
    - 程式會核對：v35d 對 v35c 只差標籤，v38c 對 v35c 只差座標（:13-15）。
    - 最後印出 MD5，並跑官方格式檢查（:22-25）。

### 照順序重產（本機）

以下依各程式的用法整理。11/30 沒有照這段實跑，只在記憶體重算過 MD5。

12/05 第一次照這段實跑，細節見 `docs/ops/mac_cleanup_20261205.md`：
- 每一步一個沙盒：`HOME` 指到沙盒，上傳資料夾與作業區都是即時複製。12/05 晚上傳資料夾搬進 repo 根目錄後，改用 `AICUP_UPLOAD` 指到沙盒、舊位置不存在的情況下再跑一次，結果相同。
- 第 2～15 步全部和上傳檔逐位元相同；第 2 步和作業區的 f1_bundle 比。
- 第 9 步除了兩個 pw 檔，主產物是 `v35a_v33a_restore_gray58`。

```bash
# 前提：<UPLOAD> 已有 v16_b、v17_geoEO、v25_eoms_glob_crack1、v26_ir_ens2flip（第 1～3、12 步的產物），
#       以及 pw_A2_v25_noseg1crack14、pw_A3_v25_f2gray9；$AICUP_WORK 底下的檔見上一段。
export AICUP_WORK=<作業根目錄>
export AICUP_REPO=<repo 根目錄>      # 在 repo 根目錄執行時可省略
python3 -I tools/v33a_chain/build_v33a.py                                                          # 4
python3 -I -c "import json; json.dump(json.load(open('docs/ops/v34d_v34i_lists_20261128.json', encoding='utf-8'))['v34i'], open('<清單資料夾>/v34i_list.json', 'w'))"   # 抽出 v34i 名單（這行是補的）
python3 -I tools/seg0_blob/build_v34x.py v34i_plus_2gsxb_low60_from226 <清單資料夾>/v34i_list.json  # 5
python3 -I tools/seg0_blob/build_v34x.py v34k_v34i60_plus_leftband37 docs/ops/v34k_list_20261128.json # 6
python3 -I tools/seg0_blob/build_v34x.py v35c_v34k_plus_rest103 docs/ops/v35c_list_20261129.json     # 7
python3 -I tools/compose_additions.py --base <UPLOAD>/v25_eoms_glob_crack1/submission.json \
  --base-md5 300658af95cf1bae189b9925c3625e5e --objects docs/ops/v30a_restore_gray58_objects.json \
  --label hotspot --kit-dir $AICUP_WORK/kit --out <UPLOAD>/v30a_restore_gray58/submission.json       # 8
python3 -I tools/v33a_chain/rebase_private_on_v33a.py       # 9（同時寫出 pw_A2_v33a、pw_A3_v33a）
python3 -I tools/v33a_chain/rebase_private_v33a_to_v34k.py  # 10
python3 -I tools/v33a_chain/rebase_private_v34k_to_v35c.py  # 11
python3 -I tools/seg0_blob/build_v38_boxes.py               # 13（12/01 起有防呆，見 C4）
python3 -I tools/seg0_blob/build_v38c_boxes.py              # 14（直接覆寫）
python3 -I tools/seg0_blob/build_v39.py                     # 15：印出 MD5 並跑官方檢查
```

- 碰到 `<UPLOAD>` 裡已有同名輸出時，三類程式的反應不同：
  - 第 4～9 步的程式有防覆寫，會停下。
  - 第 10、11 步改成逐位元比對、不重寫（`rebase_private_v33a_to_v34k.py:42-45`、`rebase_private_v34k_to_v35c.py:43-46`）。
  - 第 13～15 步會直接覆寫。
- 要在別處重產，設 `AICUP_UPLOAD` 指到新資料夾即可。12/05 實測：舊位置不存在時，第 2～15 步與 3e 都逐位元相同。（原本寫的「暫時把 `HOME` 指到新資料夾」也可行，12/05 第一輪就是這樣驗的。）
- 第 9～11 步可以改走捷徑：

  ```bash
  python3 -I tools/compose_additions.py --base <UPLOAD>/v35c_v34k_plus_rest103/submission.json \
    --base-md5 4008aa2c306fcfdff4864c75b313e7c1 --objects docs/ops/v30a_restore_gray58_objects.json \
    --label hotspot --kit-dir $AICUP_WORK/kit --out <UPLOAD>/v35d_v35c_restore_gray58/submission.json
  ```

  - 預期 MD5 `aa3d16c3…`：11/30 記憶體重算相符，直接跑程式寫檔沒實跑。
  - 這樣不需要 pw 檔，也繞過 C1。
  - 輸出資料夾要叫 `v35d_v35c_restore_gray58`，第 15 步才讀得到。

### 缺口

**A. 程式不在 repo（只在作業區）**

- A1 第 1 步，下列都不在 repo：
  - GPU 設定行；
  - ~~把 `geometry_v17b/EO.json` 轉成 compose 格式的程式、角點重排~~ 11/30 收進 `tools/final_chain/geo17_convert_eo_run.py`、`reorder_geo_corners.py`；
  - 處理「90 個本來是 v5c 原框」的那一步：`…_aligned.json` 和 `…_final.json` 剛好差這 90 個物件，產生 `_final` 的程式沒找到；
  - `--parts` 檔和完整的 compose 指令：submissions.md:1978 只記到 `--apply EO`。
- ~~A2 第 2 步：`v20/build_final.py`。~~ 11/30 收進 `tools/final_chain/build_final.py`。
- ~~A3 第 3 步：`v20/build_v25.py`。~~ 11/30 收進 `tools/final_chain/build_v25.py`。
- ~~A4 第 12 步：`v20/build_v26.py`。~~ 11/30 收進 `tools/final_chain/build_v26.py`。
- ~~A5 第 6 步的名單產生程式 `v20/hn_r1/read_v34di.py`。~~ 11/30 收進 `tools/final_chain/read_v34di.py`。名單本身在 repo。
- ~~A6 第 9 步要的 pw_A2_v25、pw_A3_v25，由 `v20/build_pw_files.py` 產生（backlog.md:398）。~~ 11/30 收進 `tools/final_chain/build_pw_files.py`。走第 11 步的捷徑就不需要。

**B. 輸入只在作業區或 GPU 主機**

- B1 三個框幾何檔：`<ROOT>/runs/geometry_v17b/EO.json`、`runs/geometry_v25/EO.json`、`runs/geometry_v26_ir/IR.json`。
  - 作業區副本：`v17/compose_ens2flip_hyb_EO_final.json`、`v20/geo25/EO.json`、`v20/geo26/IR.json`。
  - repo 沒記它們的雜湊。
- B2 GPU 程式在 GPU 主機上的依賴（出處見上一段）：
  - 兩個 code_releases 快照；
  - `runs/submit/v5c/det_{eo,ir}.json`、`runs/geometry_v13_raw`、`runs/selftrain_seg0_r2/summary.json`。
- B3 v33a 的 70 個名單 `v20/hn_r1/v33a_sets.json`。
  - 第 4～7 步都要（`build_v33a.py:24`、`build_v34x.py:27`），repo 沒有副本；v34i、v34k、v35c 的名單有。
- B4 `build_v33a.py`、`build_v34x.py` 從 `$AICUP_WORK/v20/` 匯入 `coverage_guard`（`build_v33a.py:35`、`build_v34x.py:44`）。
  - repo 的 `tools/v33a_chain/coverage_guard.py` 和它只差路徑寫法（11/30 比對）。
  - 用 repo 那份的話，要放進 `$AICUP_WORK/v20/`，並設 `AICUP_REPO`。
- B5 `build_v33a.py:39-48` 要讀的虛無估計檔：`cells_20261121.json`、`bags_f0055.json`、6 份 `*_positions.json`。
- B6 第 2 步的 `v20_positions.json`、`bags.json`。f1_bundle 本身也只在 `$AICUP_WORK/final/`。
- B7 各名單的上游分析檔，都只在作業區：
  - v33a：要 2f 三種子名次、暗環分數、`seg0_objs_min.json`、`bags_f0055.json`（`tools/v33a_chain/select_v33a.py:6-8、17`）。
    - `bags_f0055.json` 裡 v17_a 名單的產生程式 `make_v17a_positions.py` 不在 repo（`tools/v33a_chain/README.md:32`）。
  - v34i：要 2gsxb 名次、`feat_table.json`、`locex_out.json`、`v34d_list.json`、`vlm_ud3_flag_z.json`、`user_sheet_tmpl.py`（`tools/seg0_blob/make_v34i.py:6-7、10、15、21`）。
  - v34d、v34k：要細長度與熱區位置 `flag_elong.json`，以及 `v33b_sets.json`、`v34a_sets.json`（`tools/seg0_blob/make_v34cd_lists.py:5、7`；作業區 `read_v34di.py`）。
  - v35c：要 `v33b_sets.json`、`v34d_list.json`、`v34i_list.json`、`lp_ledger_input.json`（`tools/seg0_blob/make_v35c_list.py:7、11`）。
- B8 官方評分套件放在 `$AICUP_WORK/kit/`，不是本文件開頭的 `<ROOT>/data/evaluation_kit/`。兩者是不是同一版，沒核對。

**C. repo 版程式本身的問題**

- C1（**11/30 已修並實跑**：拆回兩行，跑出「已存在、逐位元相同」）`tools/v33a_chain/rebase_private_v33a_to_v34k.py:8`：改路徑時，`UP = pathlib.Path.home() / 'Downloads/aicup_upload'` 被併進了註解。
  - 結果 `UP` 沒有定義，第 14 行一執行就 NameError。
  - 11/30 用語法樹確認：`UP` 只在第 14、41 行被使用，沒有被指派。
  - 作業區原檔是對的。第 10 步用 repo 版重產不了，可以走第 11 步的捷徑。
- C2 三支搬移程式每次處理三份檔，迴圈裡會讀 pw_A2、pw_A3（例如 `rebase_private_on_v33a.py:25-26`）。少了這兩份，寫完第一份就會中止。
- C3 `rebase_private_on_v33a.py:9-10` 的 MD5 表沒有 v30a，讀 v30a 時不核對。
- C4（**12/01 已處理**：三支都改用 `tools/final_chain/chain_guard.py`——讀輸入先核 MD5；輸出 MD5 要等於紀錄，已存在且相同就不重寫，內容不同就不覆寫，除非設 `CHAIN_FORCE=1`；測試 `tests/test_chain_guard.py` 7 項通過。加完後 `rebuild_check_v38_v39.py` 在全新資料夾重建三步都逐位元相同，在原位置跑三支都回「已存在、逐位元相同，不重寫」）`build_v38_boxes.py`、`build_v38c_boxes.py`、`build_v39.py` 直接寫進 `<UPLOAD>`。
  - 寫法是 `mkdir(exist_ok=True)` 再寫檔（`build_v38_boxes.py:67-68`、`build_v38c_boxes.py:18-19`、`build_v39.py:20-21`），不防覆寫，也不核對輸入的 MD5。
  - v38、v38c 兩支自己不跑官方檢查。submissions.md:61 記了 v38c 通過，但指令沒記。
- C5 `make_v34i.py:5-7`、`make_v34cd_lists.py:4-5` 從程式所在的資料夾讀分析檔。repo 裡沒有這些檔，照原樣跑不起來。
- C6 `build_v34x.py` 讀的是鍵的清單（:27），repo 的 v34i 名單卻是合併檔裡的一個鍵。要先抽出來，見上面指令的第二行。

**D. 紀錄**

- D1 f1_bundle 的完整 MD5 只在 backlog.md:411；submissions.md:1003 只寫前 8 碼。
- ~~D2 三個框幾何檔、v33a 名單、`v20_positions.json`、`bags.json`，repo 都沒記雜湊。~~ 11/30 記在 artifacts.md「最終檔組檔鏈的凍結輸入」。
- ~~D3 artifacts.md:74-75 把 `ir_foldD_b2` 標成「留出驗證用」。~~ 11/30 已更正。
  - 但它其實是第 12 步 IR 框的第二偵測器（`tools/geometry_v26_ir.py:23`），經 v38、v38c 進了最終檔 v39a 的段 0 IR 框。
  - 當時權重本身有留、也有雜湊，只是用途寫錯。
- 其他 14 個提交檔的 MD5 都有記，11/30 本機重算也都和紀錄相同。

### 哪些只要本機、哪些要 GPU

- **只要本機、可以逐位元重產**（前提：名單和框幾何檔都已凍結）
  - 15 步的組檔全部屬於這一類。11/30 在記憶體重算，15 個 MD5 都和紀錄相同。
  - 程式在 repo 的有第 4～11、13～15 步，其中第 10 步要先修 C1。第 1 步的轉檔與第 2、3、12 步的組檔程式只在作業區（A1～A4）。
  - 名單在 repo 的有 v34i、v34k、v35c 與灰階 58 個。v33a 的 70 個只在作業區（B3）。
- **要 GPU 重產框幾何檔**
  - 涉及三步：
    - 第 1 步：geometry_v17，fold A＋fold D，各 4 個翻轉。
    - 第 3 步：geometry_v25，兩個偵測器 × 三個尺度 × 4 個翻轉。
    - 第 12 步：geometry_v26_ir。v38、v38c、v39a 的段 0 IR 框都來自它。
  - 程式在 repo。送到 GPU 主機的版本＝一行設定＋repo 版（11/30 逐字比對），但輸出只在 GPU 主機與作業區（B1）。
  - 換一張 GPU 重跑能不能逐位元相同，沒驗過（第 5 節）。要逐位元重產，就用存下的幾何檔。
- **要 GPU 重產挑選名單**
  - 各名單的來源：
    - v33a 的 70 個：2f 合成資料訓練、段 0 推論、暗環分數（`tools/v33a_chain/README.md:9-17`）。
    - v34i 的 60 個：臂 2gsxb 的段 0 名次。
    - v35c 的 103 個：v33b 的 226 個扣掉 v34d、v34i。v33b 也是用 2f 挑的。
    - v34k 的 37 個：從 v34d 的細長型裡，依熱區位置挑。細長度與位置是影像量測（`tools/seg0_blob/flag_elong_tmpl.py`），不用模型；但母體同樣來自 2f 挑的 226 個。
    - f1_bundle 的 19 個：來自兩份 VLM 否決名單。碎框 45 個、重複框 4 個是純幾何規則。
  - 名單凍結以後，後面的步驟都不再需要 GPU。
  - 權重的雜湊見 artifacts.md 的 11/29 表（2f 在 artifacts.md:110-121，2gsxb 在 artifacts.md:122-133）。

## 3g. v39a → v49b → v53a（最終答案；2026-12-04 整理並驗證）

- **最終答案**是 `v53a_v49b_plus_test2_hot252`（MD5 `be7e59f8706d30b5023369702225a51e`，SHA-256 `05b76b7b869adb701298db2095455b8f8a18e1253295adc47516f5d3f14c4855`），12/04 22:40:16 最後一次上傳（submissions.md 12/04「上傳二」兩節）。
- 從 3f 第 15 步的 v39a 再走兩步，兩步都只「新增熱點」：正常框改成熱點，框不動，成因句由程式從既有組合選。
- 12/04 已驗證：
  - **第 16 步**：用凍結的 67 個候選檔，在本機重組出 v49b，MD5 和上傳檔相同。
  - **第 17 步**：用凍結的簽章分數，在 5090 重組出 v53a，SHA-256 和上傳檔相同。
  - **乾跑**：兩步的模型訓練都在 CPU 做了「只載入輸入」的乾跑，題數、合成列數、更新次數都和當時一致。
  - **還沒做**：在 GPU 上重訓，結果能不能逐位元相同，沒驗過。
- 權重與檔案雜湊見 artifacts.md 的「最終檔 v49b 的灰階 VLM」與「最終答案 v53a」兩節。底模是 Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`，兩步共用，照版本重新下載，不打包。

### 第 16 步 v39a → v49b（灰階 VLM 補 29 個熱點）

1. **GPU（5090）**：用套件 `code_releases/aicup_solar_gray_8179e87`（程式版本 `8179e87`；只新增的交付規則在開分前提交為 `1fcc22f`）的 `run_aicup_solar_gray_field.ps1`，即 `gray_vlm_field_job.py --run --base inputs/v39a.json`。這支依序做四件事：
   - **訓練**：`gray_vlm_fullfit.py fit --run aicup_solar_gray_examples_v1`。全部 12 個官方航次（1,046 張、444 熱點、26,257 正常），3 輪、585 次更新。產物在 `runs/research_20261203/gray_vlm_fullfit/aicup_solar_gray_examples_v1/`。
   - **重載核對**：`replay`。權重逐張量相同，固定題的 logit 差 0。
   - **盲判**：判 v39a 在 496 張測試灰階影格裡的 11,644 個框，不看標籤。
   - **它自己的組檔沒用上**：這支工作照當時的「取代」規則，新增 67、刪 51，寫到 `…/delivery/`（SHA-256 `05de9eec…`）。
   - **真正用的只新增檔是另外組的**：`tools/gray_vlm_add_only.py --run aicup_solar_gray_examples_v1 --base inputs/v39a.json`。
     - 只用 CPU，程式版本 `02f9bd7`（12/03 15:41），套件 `code_releases/aicup_solar_gray_02f9bd7` 裡有這支。
     - 從同一份簽章分數（`scores.json`，收據裡 `scores_sha256` `ccd54aef…`）在 v39a 的灰階正常框加「是 > 否」的 67 個，既有預測逐位元不動。
     - 輸出 `runs/research_20261203/gray_vlm_field/aicup_solar_gray_examples_v1/delivery_add_only/submission.json`（MD5 `b872b1c36b39eaca102a075e0dc72365`，SHA-256 `c064bfd2…`，6,061,277 bytes）。
2. **67 → 29（本機）**：這條規則排除先前 Public 量測判定多半是錯的候選，見 submissions.md「2026-12-03 組好：v49b」。程式是 `tools/final_chain/v49b_filter_67.py`，它會核對輸入 MD5，並逐項檢查 67、35、7、31、7、29 這幾個數。
   - 拿掉和 `v19_reshoot35` 新增的 35 個同一模組的 31 個。
   - 拿掉和 `v20_gray7_irfrag` 改回正常的 7 個同一模組的 7 個。
   - 剩 29 個，凍結在 `docs/ops/v49b_add29_objects.json`。
3. **組檔（本機）**：`tools/compose_additions.py`（指令見 `v49b_filter_67.py` 的說明），輸出 MD5 `54894c119b7405580ecb40de7500961f`＝`v49b_v39a_plus_gray_vlm_add29`。

```bash
python3 -I -B tools/final_chain/v49b_filter_67.py --upload <UPLOAD> --cand67 <67 個的 submission.json> --out <清單資料夾>/v49b_add29_objects.json
python3 -I tools/compose_additions.py --base <UPLOAD>/v39a_v35d_plus_v38c_seg0boxes/submission.json \
  --base-md5 175588b7494a20e66cf10364f2b77a5b --objects docs/ops/v49b_add29_objects.json --label hotspot \
  --kit-dir $AICUP_WORK/kit --out <新資料夾>/submission.json        # MD5 54894c119b7405580ecb40de7500961f（12/04 實跑相符）
```

### 第 17 步 v49b → v53a（測試 2：熱點 GAN 偽彩色合成訓練、偽彩色原圖判，補 252 個熱點）

1. **合成資料**都已凍結在 5090，雜湊見 artifacts.md。要從頭重產，依序跑：
   - a. **灰階成對合成** `runs/synth_keep/aicup_synth/vlm2f_g1`（1,500 對、段 0 尺度；隊員 12/03 看對照圖核可）：`tools/vlm_synth_2f.py`。
     - 它重做 2f 合成（`tools/v33a_chain/synth_2f_remote.py`，亂數 20261202），再套 g1 精修器 `runs/synth_keep/aicup_synth/gan2f/g1/G_ema.pt`。
     - 程式會和 `merged2f_s61`、`merged2f_s61ganall` 逐位元核對，所以這兩份要留著。
   - b. **熱點遮罩** `vlm2f_g1_masks`：`tools/hot_masks_2f.py`（CPU，不讀測試資料）。
   - c. **熱點上色 GAN** `hot_gan_colour/h7_smoke`：用套件 `code_releases/aicup_solar_v17_c3c4c65` 的 `run_aicup_solar_hotgan_h7s.ps1`，即 `hot_gan_colour_v2.py --cfg h7 --smoke 4000 --boxes inputs/v49b.json --boxes-sha256 2aebd119… --segments code/docs/ops/test_segments.json`。
     - **資料來源**：判別器的真實樣本是測試集段 0 的偽彩色模組影像。它依 v49b 的框從 `data/test` 切出，不帶任何標籤，分成訓練與留出兩份，用來學段 0 偽彩色的樣子。官方訓練集沒有偽彩色 IR。
   - d. **修框** `hot_gan_colour/h7dme170`：`tools/hot_gan_h7_postfix.py 170 h7dme170`（e 版）。
     - 熱點附近的暗記號統一淡化成色差 170 的淡框（隊員看對照圖選定其中一種）。
     - 裡面不會變淡的記號維持 h7；板邊暗線不動。
     - 閘門沿用 h7；`fix_receipt.json` 記每列改了什麼。
2. **訓練＋打分＋組檔（GPU）**：用套件 `code_releases/aicup_solar_v28_c86e5e1`（程式版本 `c86e5e1`）的 `run_aicup_solar_test2_colourgan_v16.ps1`，即 `vlm_aug_job.py --run --base inputs/v49b.json --name aicup_solar_test2_colourgan_v16 --arm colourgan --synth runs/synth_keep/aicup_synth/vlm2f_g1 --refined runs/synth_keep/aicup_synth/hot_gan_colour/h7dme170/refined`。
   - **訓練**：
     - 資料：官方原灰階 9,324 題（不轉偽彩）＋熱點 GAN 偽彩色合成，每輪 222 對、三輪共 1,332 題。
     - 底模和第 16 步相同。
     - adapter 在 `runs/research_20261203/gray_vlm_fullfit/aicup_solar_test2_colourgan_v16/`。
     - 同配方的 v15 訓練完成後，打分到 2,008／16,343 時被別人的程式擠掉顯存而中止，這次是重跑。
   - **打分**：16,343 個偽彩色框直接看原彩色。「是 > 否」、且 v49b 現在不是熱點的 252 個全部加入。程式內建官方格式檢查。
   - 產物 `runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/delivery_add_only/submission.json`（SHA-256 `05b76b7b…`）。
3. **交付**：把它原樣複製成 `<UPLOAD>/v53a_v49b_plus_test2_hot252/submission.json`。

不用 GPU 的重組與乾跑（12/04 實跑，都在 5090、`SP_ROOT` 指到 `<ROOT>`）：

```text
# v53a 重組：把 scope.json、scores.json、score-receipt.json 複製到新資料夾 X/aicup_solar_test2_colourgan_v16/，
# 在套件 aicup_solar_v28_c86e5e1 裡以 OUTROOT=X 執行 vlm_aug_fit_score.py build（參數同上）→ SHA-256 05b76b7b…（相符）
# 乾跑（只載入輸入、不訓練、不建資料夾）：
python -I -B -X utf8 code/tools/vlm_aug_fit_score.py check --run aicup_solar_test2_colourgan_v16 --base inputs/v49b.json --arm colourgan \
  --synth runs/synth_keep/aicup_synth/vlm2f_g1 --refined runs/synth_keep/aicup_synth/hot_gan_colour/h7dme170/refined   # 套件 v28
python -I -B -X utf8 code/tools/gray_vlm_fullfit.py check-inputs                                                    # 套件 gray_8179e87
```

缺口：
- 合成資料的產生程式（上面 a～d）12/04 沒重跑，產物以雜湊凍結。
- 兩個 VLM 在 GPU 上重訓能不能逐位元相同，沒驗過。
- 第 16 步的 67 個候選檔只在 5090；它的雜湊記在本節與 `v49b_filter_67.py`。

## 4. 權重清單（原始檔已清除）

- 完整清單（含 SHA-256）見 `docs/artifacts.md`。下表的檔案已在比賽結束後清除。
| 檔案 | 大小（約） |
|---|---|
| IR／EO 偵測器 best.pt（YOLO11x-OBB） | 各 118 MB |
| IR／EO 分類器 last.pt（ConvNeXt-Tiny 雙頭） | 各 110 MB |
| ironbow_lut.json＋_rgb2idx_v2.npy | 33 MB |
| canonical_sentences.json、reason_clusters.json | < 1 MB |

## 5. Colab（只跑推論，待驗證）
- Colab 已內建 torch；另裝 `ultralytics==8.4.203 timm==1.0.31 shapely==2.2.0 bert-score==0.3.12 transformers==4.57.6 opencv-python-headless`。
- 把 `<ROOT>` 的資料與權重放到 Google Drive，掛載後設 `--root /content/drive/MyDrive/<資料夾>`，執行第 3 節指令。
- 原始權重已清除，要先依第 3 節重新訓練才能照這一節執行。
