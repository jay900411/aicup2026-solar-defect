# AI CUP 2026 太陽能板瑕疵檢測與根因分析（TEAM_11429）

這是本隊參加 AI CUP 2026 秋季賽「結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽」的程式碼。

- 最後一次有效提交：v53a，2026-12-04 22:40:16 上傳。
- Public 0.8996215。Private 0.8227094，第 88/368 名。
- 方法、訓練設定與分析寫在最終報告。這個 repo 放報告第「柒」節要求的程式、設定與執行環境。

## 先說明：沒有放進 repo 的東西

1. **權重與合成資料**：最終答案用了多個模型（模組偵測器、分類器、兩個 VLM 的 LoRA、兩個生成模型等），權重檔多、總量大，沒有放進 repo。最終答案用到的原始權重、自製的合成訓練資料與中間檔，已在比賽結束後清除。
   - 每個檔的大小與 SHA-256 列在 `docs/artifacts.md`，可以核對當時的檔案。
   - 如需要權重，我們可以依本 repo 的程式與參數、固定亂數種子重新訓練後提供，但重新訓練的權重和原始權重不會完全相同。
   - 因此 v53a 無法從模型端原樣重現：訓練有隨機性，而且組檔每一步都會核對上一份檔的 MD5，只認原本那幾份。
2. **內部研究的清單與分析輸出**：組檔程式和測試會讀的 6 份清單放在 `docs/ops/`，包括測試影格分段檔與第 5～7、8、16 步的物件清單，內容是測試影像的影格與物件編號，由程式產生。其他量測用的清單與分析輸出沒有放進來。
3. **隊內研究紀錄**：程式註解與 `docs/reproduce.md` 常提到 `docs/ops/experiments.md`、`docs/ops/submissions.md`、`docs/spec/` 的規格等。這些是隊內紀錄，沒有公開。
4. **主機帳號**：`tools/seg0_blob/` 裡有 15 支是我們 GPU 主機專用的部署準備程式，原本寫著主機帳號，用來檢查送出去的程式不含帳號，或改寫路徑。公開版把帳號換成佔位字 `<HOST_ACCOUNT>`。這幾支只能在原主機上用，換掉後 `prep_2r4_deploy.py` 的路徑改寫對不上原檔，其餘程式不受影響。

最終答案裡不是單一模型直接輸出的部分，逐項寫在 `docs/disclosure.md`。包括：依排行榜量測決定的整群修改、有人參與的決定、單一物件例外、測試影像用於訓練、固定的成因句。

## 1. 環境與安裝

我們實際用的環境：

| 用途 | 作業系統 | CPU／記憶體 | GPU |
|---|---|---|---|
| 訓練與推論 | Windows 11 教育版 10.0.26100 | Intel Core Ultra 7 265K（20 核）、127.5 GiB | NVIDIA GeForce RTX 5090 ×1（32 GB），驅動 591.86 |
| 組檔（只用 CPU） | macOS 15.8.3 | Intel Core i5-8257U、8 GB | 不需要 |

安裝步驟（Windows，conda-forge）：

```
conda create --prefix <ROOT>/envs/py311 --override-channels -c conda-forge python=3.11 pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/remote-windows.txt
```

- RTX 50 系列需要 cu128 版的 PyTorch。
- `requirements/remote-windows.txt` 是實際環境的 `pip freeze`（2026-11-06）。主要套件：ultralytics 8.4.203、timm 1.0.31、transformers 4.57.6、opencv-python 5.0.0.93、numpy 2.4.6、scikit-learn 1.9.1、shapely 2.2.0、bert-score 0.3.12。
- VLM 的 LoRA 套件另外裝在獨立目錄，不更換上面的 torch 與 transformers：`pip install --no-deps --target <ROOT>/envs/vlm_adapter_libs_0171 -r requirements/vlm-adapters.txt`（peft 0.17.1、accelerate 1.7.0）。
- VLM 底模是 Hugging Face 的 `Qwen/Qwen3-VL-8B-Instruct`，revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。
- 官方教學 baseline 用另一個環境（Python 3.12）：`scripts/remote/setup_baseline_env.ps1`。
- 組檔與大部分測試只需要 Python 3 標準函式庫。評分測試另外需要 `shapely`。

## 2. 資料放置

官方資料從 AIdea 競賽頁的 Data 分頁下載，共四個檔：`9_16_train_set.zip`、`9_30_test_set.zip`、`SolarDefectDataset_supplement.zip`、`evaluation_kit.zip`。下載與 MD5 核對見 `scripts/remote/dl_data.ps1`。

所有資料、權重與輸出都放在資料根目錄 `<ROOT>`。工具用 `--root <ROOT>` 指定，Windows 腳本用環境變數 `SP_ROOT`。子目錄結構（`configs/paths.example.yaml`）：

```
<ROOT>/raw        官方 ZIP 原檔
<ROOT>/data       解壓後：evaluation_kit/ train/ test/ supplement/
<ROOT>/baseline   官方教學程式與權重
<ROOT>/models     權重、LoRA
<ROOT>/runs       訓練與推論輸出、提交檔
<ROOT>/cache      Hugging Face、pip、暫存
<ROOT>/envs/py311 Python 環境
```

## 3. 從訓練到產生提交檔

整條流程分兩段：

- **第一段：用模型產生基底版本 v5c**。偵測器框出每片模組，分類器判熱點、裂縫，再併入官方 baseline 的裂縫框。
- **第二段：組檔鏈 v5c → v53a**。每一步只改一群框，例如把某個模型挑出的一群熱點改成正常、換一組框幾何、讓 VLM 只新增熱點。程式會先核對上一份檔的 MD5，對不上就停。

### 3.1 訓練

Windows 工作腳本都在 `scripts/remote/jobs/`，由 `scripts/remote/run_py.ps1` 執行。共用程式在 `src/spkit/`，各工具在 `tools/`。

| 模型 | 在最終答案裡的角色 | 訓練腳本或程式 |
|---|---|---|
| EO／IR 模組偵測器 fold A（YOLO11x-OBB，imgsz 1280） | v5c 的模組框 | `scripts/remote/train_obb.ps1`（當時的啟動指令沒有留在 repo） |
| EO／IR 偵測器 fold D | 框幾何的雙偵測器翻轉平均（v17_geoEO、v25、v26、v38c，和 fold A 一起用） | `jobs/det_foldD.ps1`、`det_foldD_train.ps1` |
| EO／IR 偵測器 fold E | 只用在留出驗證，未進最終答案 | `jobs/det_foldE.ps1` |
| 強配方整張影像偵測器 joint_mc3 | v10 的 EO 裂縫 A 帶 | `jobs/train_joint_mc3_r1.ps1` |
| 高解析裂縫偵測器 eo_crack1600 | 訓練過，離線評估後否決，未進最終答案 | `jobs/train_eo_crack1600_r1.ps1` |
| EO 裂縫分類器 eo_rect_all（ConvNeXt-Tiny，帶環境） | v5c 的 EO 裂縫 | `src/spkit/train_cls.py`（工作腳本沒有留在 repo，見報告「伍」） |
| IR 熱點分類器 ir_rect_noctx_all（ConvNeXt-Tiny，只看單片模組） | v5c 的 IR 熱點（第 12 輪、門檻 0.05） | `jobs/cls_ir_noctx_all.ps1` |
| 東海資料實驗組分類器 | r9t 的起點 | `jobs/cls_ir_tg_t.ps1` |
| 段 0 自我訓練 r2～r4 | v11 加入的 129 個熱點 | `jobs/selftrain_seg0_r2.ps1`、`selftrain_seg0_seeds.ps1`、`tools/selftrain_seg0.py` |
| r9t（三個種子） | v16_b 新增的 70 個熱點 | `jobs/selftrain_seg0_r9t.ps1`、`selftrain_seg0_r9t_seed.ps1` |
| 合成資料臂 2f、2gsxb | v33a、v34i 選出要改正常的熱點 | `tools/v33a_chain/driver_arm2f.py`（2gsxb 的驅動程式沒有留在 repo） |
| 灰階 VLM（Qwen3-VL-8B＋LoRA） | v49b 新增 29 個熱點 | `tools/gray_vlm_field_job.py`、`tools/gray_vlm_fullfit.py`、`tools/gray_vlm_add_only.py` |
| 灰階合成精修器 g1 | 測試 2 VLM 的合成訓練資料 | `tools/seg0_blob/gan_refine_2f.py --cfg g1`（由 `gan_refine_deploy.py` 部署） |
| 熱點上色 GAN h7 | 測試 2 VLM 的合成訓練資料 | `tools/hot_gan_colour_v2.py --cfg h7`。實際執行的版本另存為 `tools/hot_gan_colour_v2_c3c4c65.py`，只改過註解 |
| 測試 2 VLM（Qwen3-VL-8B＋LoRA） | v53a 新增 252 個熱點 | `tools/vlm_aug_job.py`、`tools/vlm_aug_fit_score.py` |

各模型的超參數、資料與時間寫在最終報告「伍」。

### 3.2 推論：產生 v5c

1. 官方 baseline 的測試集預測：`scripts/remote/run_baseline.ps1`，輸出 `<ROOT>/runs/baseline_ref/submission.json`。
2. 我們的流程（參數照 `scripts/remote/jobs/submit_v5c.ps1`）：

```
python src/spkit/run_test_pipeline.py --root <ROOT> --tag v5c \
  --det-eo <ROOT>/runs/det/eo_foldA/weights/best.pt --det-ir <ROOT>/runs/det/ir_foldA/weights/best.pt \
  --cls-eo <ROOT>/runs/cls/eo_rect_all/last.pt --cls-ir <ROOT>/runs/cls/ir_rect_noctx_all/ep12.pt \
  --no-snap-colored --cat-mode rule --small-frac 0.2 --rule-thr-hot 0.5 --thr-hotspot 0.05 \
  --base-sub <ROOT>/runs/baseline_ref/submission.json --base-labels crack
```

### 3.3 組檔鏈：v5c → v53a

| 段落 | 做法 | 說明 |
|---|---|---|
| v5c → v12B（幾何前底版） | 各次上傳的組檔程式（`tools/compose_additions.py`、`compose_removal.py` 等） | 沒有整理成一支重跑腳本 |
| v12B → v16_a、v16_b | `scripts/handover/rebuild_v16.sh`，5 步、每步核對 MD5 | `docs/reproduce.md` 第 3e 節 |
| v16_b → v39a | 15 步，程式在 `tools/final_chain/`、`tools/v33a_chain/`、`tools/seg0_blob/` | `docs/reproduce.md` 第 3f 節（步驟表、各步輸入、已知缺口） |
| v39a → v49b → v53a | 第 16、17 步：灰階 VLM、測試 2 VLM 只新增熱點 | `docs/reproduce.md` 第 3g 節 |

組檔程式預設從 `~/Downloads/aicup_upload` 讀上一份檔，可用環境變數 `AICUP_UPLOAD`、`AICUP_WORK` 改位置。

## 4. 只用已訓練權重推論

原始權重已清除，要先依第 3 節重新訓練才能執行。有權重時，指令就是 3.2 節那兩步。VLM 只新增熱點的兩步見 `docs/reproduce.md` 第 3g 節。

## 5. 預期輸出

每一步輸出一份 `submission.json`。主要版本的 MD5：

| 版本 | MD5 |
|---|---|
| v5c | `a979faa6136919ce1daebede5cd9d4fa` |
| v16_a | `7d17c0efee45560dd1bed534f6b3a157` |
| v16_b | `9683b78a4a669ba9718b6aaaddb0b52e` |
| v39a | `175588b7494a20e66cf10364f2b77a5b` |
| v49b | `54894c119b7405580ecb40de7500961f` |
| v53a（最終答案） | `be7e59f8706d30b5023369702225a51e` |

v53a 的 SHA-256 是 `05b76b7b869adb701298db2095455b8f8a18e1253295adc47516f5d3f14c4855`，內容是 1,392 張影像、64,693 個物件。檔案本身放在 `final_answer/v53a_submission.json`，可以直接核對雜湊。

## 6. 所需硬體與執行時間

- 訓練與推論需要約 32 GB 顯存的 GPU。Qwen3-VL-8B 的 bf16 權重約 17 GB，16 GB 以下的卡放不下。
- 組檔只用 CPU，一般筆電即可。
- 各模型有紀錄的訓練時間寫在最終報告「伍」。完整訓練總時間，以及推論全部測試影像的總時間，沒有留下完整紀錄。

## 7. 目錄

```
src/spkit/        共用程式：資料、偵測後處理、分類、評分、組裝提交
tools/            各步的產製、VLM、合成資料、組檔與分析工具
scripts/remote/   Windows 工作腳本（jobs/ 是各次訓練與推論）
scripts/handover/ 從中間檔重產 v16 的腳本
scripts/colab/    Colab 版的 v16 重產筆記本
tests/            測試（python -m pytest tests -q）
configs/          資料根目錄結構範例
requirements/     鎖定版本的套件清單
docs/             做法說明、重現說明、權重清單、外部資源
final_answer/     最終答案 v53a（最後一次有效提交）
```

## 8. 授權與外部資源

用到的預訓練模型、外部資料集與套件，名稱、來源、授權與用途見 `docs/external-resources.md` 與最終報告「捌」。模組偵測器使用 Ultralytics YOLO11，授權為 AGPL-3.0。
