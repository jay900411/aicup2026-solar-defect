# 段 0 旗標的亮斑量尺與 v34d／v34e 組檔（2026-11-28）

- `*_tmpl.py`、`*_remote.py`：經 stdin 送到訓練主機執行（只讀）；樣板裡的 `__FLAG__`（段 0 全部 v25 旗標）、`__SEG0__`（段 0 影格名）、`__KEYS__` 由本機填入。
- `feat_table.py`、`isoblob_cross.py`、`isoblob_bags.py`、`img_sharp_cross.py`、`make_v34*_lists.py`：本機分析，讀同資料夾裡遠端回傳的 JSON。
- `build_v34x.py <輸出資料夾名> <名單 JSON>`：以 v33a 為底再把名單裡的段 0 熱點改成正常；需要環境變數 `AICUP_WORK`（底下有 `kit/` 與 `v20/` 的歷次名單）。
- 結果與登記：`docs/ops/experiments.md`、`docs/ops/submissions.md` 的 2026-11-28 04:43。

## 11/28 05:00 之後新增

- 臂 2gsx／2gsxb：`merge_2gsx_remote.py`（從現成兩套合併訓練切片）、`blur_sets_remote.py`（模擬切片加 σ1.3 模糊）、`driver_arm2gxb.py`（若有列出；驅動程式）、`g03_decomp_remote.py`、`ens_baseline_s61b_remote.py`、`seg0_flags_arm_tmpl.py`。
- 模擬校準（不用標籤）：`usm_calib_tmpl.py`、`blur_calib_tmpl.py`；暗框剖面：`frame_profile_tmpl.py`。
- VLM 重問：`vlm_ud2_tmpl.py`、`vlm_ud3_tmpl.py` 與對應的 `*_analyze*.py`。
- v34i 名單：`make_v34i.py`。
