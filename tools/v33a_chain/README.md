# v33a 重現鏈（11/27，公開 0.8945678）

v33a ＝ v25 把段 0 熱點裡「屬於 v17_a 群、而且 2f 判沒方框、暗環也不明顯」的 70 個改成正常。
v17_a（11/16，`make_v17a_positions.py`）是兩部分的**聯集**，兩部分都排除 v5c 原始高準確集 c05：(a) 模板殘差 rz<4；(b) 偽彩色影像且 VLM（Qwen3-VL-8B）分數 <0.2。（11/27 曾誤寫成「rz 低且 VLM 判否」，已更正。）v33a 拔掉的 70 個：rz<4 且 VLM 判是 37、rz≥4 且 VLM 判否 24、兩者皆是 9。
每一步都是程式算的群層級規則，沒有逐個挑；決定用這條規則（而不是 v33b／v33c）是看公開分數（submissions.md 11/27 23:01～23:31）。

路徑：本機腳本用環境變數 `AICUP_WORK`（含 `v20/`、`v20/hn_r1/` 的工作根目錄）與 `AICUP_REPO`（本 repo）；遠端腳本經 stdin 在 5090 的 py311 環境執行，資料根目錄由直譯器位置推出，暫存放 `tempfile.gettempdir()/aicup_synth`。

| 步驟 | 程式 | 產出 |
|---|---|---|
| 1 | `synth_2b_remote.py`（遠端） | 2b-i 合成（圓團封頂）＋合併：`merged2bi_native`、`merged2bi_s61` |
| 2 | `synth_2f_remote.py`（遠端） | 2f 帶框亮格成對樣本（亂數 20261202）＋合併：`merged2f_native`、`merged2f_s61` |
| 3 | `driver_arm2f.py 2f`（遠端，用 `code_releases/hardneg-fb291de` 的 `train_cls.py`／`classify_crops.py`） | 全航次三種子權重 `w_all_s{0,1,2}/last.pt`、段 0 分數 `arm2b_all_s{0,1,2}_seg0.json` |
| 4 | `darkframe_remote.py`（遠端） | 段 0 旗標的暗環分數（`darkframe_out.json` 的 `ring`） |
| 5 | `arm2f_seg0_uses.py` | 2f 三種子名次平均（1,052 個旗標內）`arm2f_flag_rank.json` |
| 6 | `select_v33a.py` | 名單 `v33a_sets.json`（拔 70、留 54；11/27 重算和上傳用的逐項相同） |
| 7 | `build_v33a.py`（含 `coverage_guard.py`、官方格式檢查） | `v33a_v17a_2f_noframe70/submission.json`，MD5 `e19afa027f6d368109b118aebf383499` |

輸入：v25 提交檔（MD5 `300658af95cf1bae189b9925c3625e5e`）、v17 提交檔（v5c 物件編號對照）、`bags_f0055.json`（v17_a 名單）、`seg0_objs.json`（段 0 物件與 v25 旗標）、`docs/ops/test_segments.json`。

2f 權重與分數（SHA-256，原檔在遠端暫存 `aicup_synth/arm2b_2f/`，11/27 另複製到家目錄 `aicup_keep/v33a_2f/`）：

| 檔案 | SHA-256 |
|---|---|
| `w_all_s0/last.pt` | `85c6f81331d13abca10d7f662337059226b3f7d2e2ed23af9ff248c7fca43f9b` |
| `w_all_s1/last.pt` | `4f8819832ee6eb287fceb882b989365a7a17cc1953cd8297b3b26cbf7ad0da15` |
| `w_all_s2/last.pt` | `8345b30789630034a7de35db99580a917ccbc1c0067e493b087e5ce28fb9e3ab` |
| `arm2b_all_s0_seg0.json` | `22a696874ac07a391a021543e8fe0cd3dab8cacfd1beb08fb66bcae8c65e739d` |
| `arm2b_all_s1_seg0.json` | `29e14c01a3deeb41ff9ad43104f9edfd990b78252ea24f6a1695a16e0128fef2` |
| `arm2b_all_s2_seg0.json` | `72d5883eacedf21e519982b55ad8873c89d17866fabac4cf0fd447fd3ef71fa6` |

待補（#64）：v17_a 當初的挑選程式與輸入（模板殘差 `resid_all.json`、VLM 全量分數）、步驟 1 之前的 s61 段 0 尺度切片產生方式。
