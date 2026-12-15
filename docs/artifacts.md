# 權重與檔案清單（公開摘錄）

> 這份是隊內交付清單的公開摘錄，只留每節標題與表格（檔名、大小、SHA-256、用途）。所有檔案原本存放在 GPU 主機的 `<ROOT>`，已在比賽結束後清除，所以檔案本身沒有放進 repo。雜湊留作「當時確實存在、可供核對」的紀錄。

## 重現 v5c 系列需要的檔案（權重、查表、對照預測）

| 用途 | 路徑 | 大小 bytes | SHA-256 |
|---|---|---:|---|
| EO 模組偵測器（fold A） | `runs/det/eo_foldA/weights/best.pt` | 118,288,433 | `2d84d0f7293996230de0e798fad65b31fc98b5d637d33867b03d0fca94dc5746` |
| IR 模組偵測器（fold A） | `runs/det/ir_foldA/weights/best.pt` | 118,340,081 | `46a19781d5bea480cdb25dd73a8e1caee7d92826d4e424b2885958539f2adbab` |
| EO 裂縫分類器 | `runs/cls/eo_rect_all/last.pt` | 111,391,563 | `dd82331a8d593407ddb34ed75590fbc6e0a891d111825d9178cd6a1487605e1f` |
| IR 熱點分類器（只看模組，第 12 輪） | `runs/cls/ir_rect_noctx_all/ep12.pt` | 111,360,971 | `6cb842063b09fca67f0ef7cdfca195d782a3d643d3c0e6b513924f17ba003bb9` |
| 相對溫度模型 relhot | `runs/relhot/relhot_IR_logreg_orig.pkl` | 1,665 | `394c850c7b6ebe34700418ddb7b7113c1fab57ced7ab74d1908d0c5cf81430a5` |
| 各成因的標準句 | `data/derived/canonical_sentences.json` | 613 | `6723667f8f022d3b20bb44d9749c09e0046ceab3b07776455067d1a470de27ad` |
| 成因分群 | `data/derived/reason_clusters.json` | 16,215 | `e71725f7fd9e9f96fcbc57705dcd4b1b73f8a97205f1e793c8183855d3c42c89` |
| 官方 baseline 測試集預測（裂縫框來源） | `runs/baseline_ref/submission.json` | 6,770,881 | `dc04fb6463933b815300dba2feb89fd7d5d5e797bc7ea310cbe4ecd37092246c` |
| Ironbow 色盤 | `data/derived/ironbow_lut.json` | 14,742 | `b79119c258cd07478c7a76df2bd3c63ae7f70141b7e0e8b93b0e96ed96ebc765` |
| Ironbow 反查表（舊版） | `data/derived/ironbow_lut_rgb2idx.npy` | 16,777,344 | `6b002b8a0d0acc2634ff51ae22354e15fcd2859d7b5cb3f931b46d4e9a59e95b` |
| Ironbow 反查表（v2，黑色另列，現用） | `data/derived/ironbow_lut_rgb2idx_v2.npy` | 33,554,560 | `5e5b9f1059b402a17db56e260ad136aa4cc3e97f28b4d31805cf4f6e1c4f37d0` |

## 2026-11-16 交接

### 組檔鏈中間檔（重產 v16_a／v16_b 用；在交接包的 `chain_v16/`，不進 repo）

| 檔案 | SHA-256 |
|---|---|
| `v12B_pre_geometry/submission.json`（MD5 `76f5dd25…`） | `f0f7e3fe5926f6ef4834f6b0a388b8b5b1fb3cc12eb7477201f1c203443fa97a` |
| `completion_objects.json`（補判 99） | `321ccc358717b35424903e7dd72fe30fec9690504eec6027a8cb75eaa8889526` |
| `crack_k12_batch.json`（拿掉 10 個裂縫） | `efcff4f62ee4f24354b1fa755d091dad2fae925551171d64bc7924827d3853a4` |
| `band_b_objects.json`（v16_b 的 87 個熱點） | `57552cf01996040b5be891783484716e3f1a1d8f05f047dd7b56b04623edd369` |
| `band_b_batch.json` | `c40269a0e97144796448b348087992e3ee00830923e267cf3fe5f94220df41eb` |
| `geo13/IR.json`（新框） | `627cd42c06b66f4ea1192a39ef9926f7ba9065632df3a24601dd2c994788f2fa` |
| `geo13/EO.json`（新框） | `4b0d0818078d72db9518efc8a807cd898d8bef98ffdaa0247fba9e6ad8f20723` |
| `geo_parts.json` | `2bbc222303061ff28661d60d72578f005cebbd0b6e95d86ae05e33ba83f32048` |

### 待補：從模型端完整重跑（Colab）還需要的後期模型（路徑待逐一核對、雜湊待補）

## 2026-11-29 後期模型（最終提交鏈與報告重現要留的；刪除實驗檔之前逐檔算的 SHA-256）

| 用途 | 路徑 | 大小 bytes | SHA-256 |
|---|---|---:|---|
| v17_geoEO／v25 的 EO 框（第二偵測器） | `<ROOT>/runs/det/eo_foldD_b2/weights/best.pt` | 118,288,433 | `cea97ca0c6e0b39b9ef514fa2e6200b015eea2596c49f970ea71ad0cc80466ef` |
| v17_geoEO／v25 的 EO 框（第二偵測器） | `<ROOT>/runs/det/eo_foldD_b2/weights/last.pt` | 118,288,433 | `7e22b5533c8aa27d74ebe5df6380687eb48f1d6631417f79e6bc6e98dbceec36` |
| 留出驗證用 | `<ROOT>/runs/det/eo_foldE_b2/weights/best.pt` | 118,288,433 | `8845de56471d40b11eca7e7cd9cf7f57ec53557b105f8014dda99f81a881d31e` |
| 留出驗證用 | `<ROOT>/runs/det/eo_foldE_b2/weights/last.pt` | 118,288,433 | `cd1f88b943af85b5d6648d64e87d8e77dc162d04a77cd21ee92234fd2b89c312` |
| v26／v38／v38c／**v39a（最終檔）** 段 0 的 IR 框（第二偵測器，`tools/geometry_v26_ir.py` 預設；11/30 更正，原本誤標「留出驗證用」） | `<ROOT>/runs/det/ir_foldD_b2/weights/best.pt` | 118,340,081 | `9c904610c2c5071328b983529756c9e1d0ca8d665ec8e5fcd15f119d90d07a5c` |
| 未用（同一次訓練的最後一輪） | `<ROOT>/runs/det/ir_foldD_b2/weights/last.pt` | 118,340,081 | `857bb4703d6392ce8d1b7962ca5c3632207bd1654ab1c5a62ff248b09be8dfc8` |
| 留出驗證用 | `<ROOT>/runs/det/ir_foldE_b2/weights/best.pt` | 118,340,081 | `e96410f2327cf059c1dab7f977a86f0c45f5ddd5cdef53b9db007359415a2c78` |
| 留出驗證用 | `<ROOT>/runs/det/ir_foldE_b2/weights/last.pt` | 118,340,081 | `6d6240816c00a9c1591f02026e88c5429ac192a4f403caacb3e37727b5656fb7` |
| 裂縫（強配方整張影像偵測器） | `<ROOT>/runs/det/joint_mc3/weights/best.pt` | 118,365,169 | `2752bc228a758dc208616fc8b891a86d38e19d364c47005dafbb7897dcdc9919` |
| 裂縫（強配方整張影像偵測器） | `<ROOT>/runs/det/joint_mc3/weights/last.pt` | 118,365,169 | `6be3fadf6fd57748b0e2dc9daed862721527a58e36df98c40e90a45179212677` |
| 裂縫候選（11/11；是否進最終鏈未核對，先留） | `<ROOT>/runs/det/eo_crack1600/weights/best.pt` | 118,381,105 | `d36a69799015a4eb1632b227fe16370384981df770d5dd0761f1343c7d2b94c4` |
| 裂縫候選（11/11；是否進最終鏈未核對，先留） | `<ROOT>/runs/det/eo_crack1600/weights/last.pt` | 118,381,105 | `2ff4911f7e9991f868e2735a73bb4a76e16ada0a87653316ae9308c2dca17504` |
| r9t 的起點分類器（用 ep8） | `<ROOT>/runs/cls/ir_tg_t_foldall/ep12.pt` | 111,361,035 | `bed77a7815dc5495daa9904863955de1385d3910497147c7eca959c4f1ba8b59` |
| r9t 的起點分類器（用 ep8） | `<ROOT>/runs/cls/ir_tg_t_foldall/ep4.pt` | 111,360,843 | `ff5354bf34b6522cd094e7a8587b3294becfbe93815bc1a760f7fe300f3edfe4` |
| r9t 的起點分類器（用 ep8） | `<ROOT>/runs/cls/ir_tg_t_foldall/ep8.pt` | 111,360,843 | `19f5f0b36e292ec1bfa693cf273cfd800b82e6e65473e44e3306aa2bc4e78c52` |
| r9t 的起點分類器（用 ep8） | `<ROOT>/runs/cls/ir_tg_t_foldall/last.pt` | 111,361,035 | `bbfa31e555fd54a9a44d4006c60aae83c3f1c4718508d0e857b942ec86f828fb` |
| 自我訓練第二版種子 0（評估器第二版、v11 的 129 個） | `<ROOT>/runs/selftrain_seg0_r2/fold0.pt` | 111,361,227 | `7963094d99ec9e252b6be5ea796553dc98788e10212d12cb0cea4abee4458511` |
| 自我訓練第二版種子 0（評估器第二版、v11 的 129 個） | `<ROOT>/runs/selftrain_seg0_r2/fold1.pt` | 111,361,227 | `b89a59ba065ec6948b9ac4dd8b9d1bd2a7a6fdffe51c919c49e65dcf66df90a0` |
| 自我訓練第二版種子 0（評估器第二版、v11 的 129 個） | `<ROOT>/runs/selftrain_seg0_r2/fold2.pt` | 111,361,227 | `dcd4df50d2735540a9fecd22a6149576eef16c7683965e7cb305f0969a2418a0` |
| 自我訓練第二版種子 0（評估器第二版、v11 的 129 個） | `<ROOT>/runs/selftrain_seg0_r2/fold3.pt` | 111,361,227 | `38e496e4fb2845d81040130aca40676102bb8a43fb7ae371f7a6257c60c32b7f` |
| 自我訓練第二版種子 1 | `<ROOT>/runs/selftrain_seg0_r3/fold0.pt` | 111,361,227 | `97d4f65463e6cfedc93423f5082273bd556f3a0f6e8d19a725d86dbe08945f94` |
| 自我訓練第二版種子 1 | `<ROOT>/runs/selftrain_seg0_r3/fold1.pt` | 111,361,227 | `033e5a5c26fe6bc6dbc84bb9f36f5bda6319f6396d585cd2f87a5066542687a2` |
| 自我訓練第二版種子 1 | `<ROOT>/runs/selftrain_seg0_r3/fold2.pt` | 111,361,227 | `33e02a01e4a300209040b57e1d2f431acc2f004add827d9da2ea3628cde1a5d9` |
| 自我訓練第二版種子 1 | `<ROOT>/runs/selftrain_seg0_r3/fold3.pt` | 111,361,227 | `7012fba3a145aba005efa44b6151ddb22899cf48c97e6904ac70f0b338ea61d6` |
| 自我訓練第二版種子 2 | `<ROOT>/runs/selftrain_seg0_r4/fold0.pt` | 111,361,227 | `9083cf143e76eb3e7b3d93e006a2c1436e41ec486ac5e28fbf4d5f97db726531` |
| 自我訓練第二版種子 2 | `<ROOT>/runs/selftrain_seg0_r4/fold1.pt` | 111,361,227 | `b0b8ad341e07bea2bffdbafe3788640ee0cda777802746968a539f6827a2f26a` |
| 自我訓練第二版種子 2 | `<ROOT>/runs/selftrain_seg0_r4/fold2.pt` | 111,361,227 | `ad09ffd15634eaaae636fdf622a6d0a19acd85d4c064124911d149ac5789a92f` |
| 自我訓練第二版種子 2 | `<ROOT>/runs/selftrain_seg0_r4/fold3.pt` | 111,361,227 | `4c72bc1c8e93e6e8d3b479dfb1a1b74da105b6e7656817125fe5d6f52252fe3d` |
| r9t 種子 0（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full/fold0.pt` | 111,361,227 | `32d96378dd1dca8f9eacb953ca6b69323eec5bb8371acd2a8de6ec891d267837` |
| r9t 種子 0（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full/fold1.pt` | 111,361,227 | `0ec357d43bbf191e4a2a934bdaffaf53c17efd30332c2e109e6a9fc82d6e1c24` |
| r9t 種子 0（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full/fold2.pt` | 111,361,227 | `52ec381ffe6d24eeb61037e9586b0d9448e3a55fda2c91ea8e83da724bf49cce` |
| r9t 種子 0（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full/fold3.pt` | 111,361,227 | `4fb71af80176406abbfa437eeca7c5a32312e1ff8a4da67d0d4477e45c9275d0` |
| r9t 種子 1（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s1/fold0.pt` | 111,361,227 | `3f552a09035e29bf61a58ce14e0b11794230d3f04f26c60a69abaf5c3a596c99` |
| r9t 種子 1（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s1/fold1.pt` | 111,361,227 | `eaa79f2a52c56d012aa6092681ae50392f10f280ea8f6750f141c7adcd22c6e9` |
| r9t 種子 1（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s1/fold2.pt` | 111,361,227 | `82899e1e1ada43f62022944bec71801c3136dcc69c9c2a3e05e6d692945edf90` |
| r9t 種子 1（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s1/fold3.pt` | 111,361,227 | `230cbc08ea80298755ab97a6bbcb49276736aa6eca1aa5d3c5fbb39c2bd07549` |
| r9t 種子 2（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s2/fold0.pt` | 111,361,227 | `0f2e2b158d84611743384229b30b5281b8c90843c6a8aedd8b4abb42f5cdaa5d` |
| r9t 種子 2（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s2/fold1.pt` | 111,361,227 | `3c408cf4e32a8a43ca613554e3627d48331d864963587577360579d6fae492fe` |
| r9t 種子 2（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s2/fold2.pt` | 111,361,227 | `08fd9ae13c3a924cb687bd45d7424013dc6637a8e5f0f7c0739d6e6dd467ce20` |
| r9t 種子 2（v16_b 新增 87 個裡的 70 個：孤立 63＋落在 B 判多數視角模組 7） | `<ROOT>/runs/selftrain_seg0_r9t_full_s2/fold3.pt` | 111,361,227 | `af2e00f35d42c1e8fd6a43f8fad8cbbadd91ea1adfc2a8c6d9be7a0f932c1d0e` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_all_s0/last.pt` | 111,361,163 | `85c6f81331d13abca10d7f662337059226b3f7d2e2ed23af9ff248c7fca43f9b` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_all_s1/last.pt` | 111,361,163 | `4f8819832ee6eb287fceb882b989365a7a17cc1953cd8297b3b26cbf7ad0da15` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_all_s2/last.pt` | 111,361,163 | `8345b30789630034a7de35db99580a917ccbc1c0067e493b087e5ce28fb9e3ab` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G2_s0/last.pt` | 111,361,163 | `6efea3675e3b1ba9d98b71d481a2c7c7a9141200f64cbc07a5ee905543d35d30` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G2_s1/last.pt` | 111,361,163 | `9738852f979360e73166601789fe403cfde2497ade5a5528d20749cb6117c75c` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G2_s2/last.pt` | 111,361,163 | `8682dccfa0e532ebfee318ade7ee62a14ab39185d68e6285abcc3ee584f68e9d` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G3_s0/last.pt` | 111,361,163 | `c8a64a2ad8a7fb302394715f295898d9691419a0e9478354c32bcc71b50a9c42` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G3_s1/last.pt` | 111,361,163 | `9c1f392daa8101d31d9d4cf029dfe1644737efe73876eca80734091e42b2a95d` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G3_s2/last.pt` | 111,361,163 | `4b26f0813119115bf84987620dd05a2c3a5a1485c3a478f59474fb84167929a7` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G4_s0/last.pt` | 111,361,163 | `aca36bae0ba1658b394a97f0725dbd4ce6ded06a33de959d7014b1fe719149ba` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G4_s1/last.pt` | 111,361,163 | `e2f62128a3c9f0e5f5ead35be0bd501c93ca6ec04ab64d72865500868e29c3ed` |
| 臂 2f（w_all_s0～2 挑出 v33a 的 70 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2f/w_G4_s2/last.pt` | 111,361,163 | `9d74198b2613b5a2984d38befcc3abcdc5f4edfb644bac346cb7c4d156f96a75` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_all_s0/last.pt` | 111,361,163 | `84bd219c9c3351b7c8fe9e912202ab27e06639e520a8b1642489620e8c3dd890` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_all_s1/last.pt` | 111,361,163 | `5b8e376ff4ee5732dcd80aacfb01b72dfab13e399fcfc03a367242e5bd1a1792` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_all_s2/last.pt` | 111,361,163 | `8cad25a7b351f5fbc027c6121ff4bfd1824cbf1c7593c75b3f0129dbacdc0dbb` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G2_s0/last.pt` | 111,361,163 | `90ee5c30037a2d42c637b71f6df77d4da489ab783d49fa31c83091358ecfadd3` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G2_s1/last.pt` | 111,361,163 | `a411ba59e3c1c9a9e280a41451164210bd4c0e7847c5a5a28210250fa8ebb96a` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G2_s2/last.pt` | 111,361,163 | `ad87ae337b6a92a679501fc8f662f4663397867993bac1b710a8a06a8b24a912` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G3_s0/last.pt` | 111,361,163 | `8e695be617d5cc116c442f1ee8177a9ad0320a8257d0ff1cf36c2b3238801e11` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G3_s1/last.pt` | 111,361,163 | `cc47b00fc894854b49fd9a9af0a39d23928a61d9eaa3d9eaafc625e86ef5e0a7` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G3_s2/last.pt` | 111,361,163 | `b7d4e56aea3cc4f6023aa59ef127d0127a422c1565150f5111763ffae791d634` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G4_s0/last.pt` | 111,361,163 | `f5044127385c28704ae914d66257c30bce84c6191e8a0f053071a718e77767f4` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G4_s1/last.pt` | 111,361,163 | `c3771f167891320ddd8d0c933c0826538270e0379753b0f946a284fa6f40a79e` |
| 臂 2gsxb（w_all_s0～2 挑出 v34i 的 60 個；w_G* 是留出讀數） | `<ROOT>/runs/synth_keep/aicup_synth/arm2b_2gsxb/w_G4_s2/last.pt` | 111,361,163 | `bbc88100da4e2dc4f961443fa252d28b9af9522e2958e20b6f345dde5a9a35c8` |

## 最終檔組檔鏈的凍結輸入（2026-11-30；reproduce.md 3f）

| 用途 | 相對路徑 | 位元組 | SHA-256 |
|---|---|---:|---|
| 第 1 步 EO 框（compose 用） | `v17/compose_ens2flip_hyb_EO_final.json` | 11,858,522 | `464309b95754badd83154c3d6a0c464cbf2fbfd62475cb96b95bedc6975f4cb3` |
| 第 3 步 EO 框（geometry_v25 輸出副本） | `v20/geo25/EO.json` | 23,721,106 | `a37c3688edbec6cf6f42900f68e8e4e66d1627fa639960c4dde6ef5bb18a46dc` |
| 第 12 步 IR 框（geometry_v26_ir 輸出副本；v38／v38c／v39a 的段 0 框） | `v20/geo26/IR.json` | 18,410,885 | `23f6e0b9050a4720247a0b754fd8bfa02960b0ab56c56d6a6d875773ac339fb8` |
| 第 4～7 步 v33a 的 70 個名單 | `v20/hn_r1/v33a_sets.json` | 1,874 | `66ca73c29c495b244f4eb178057731fdae311e807a4b4fce59edb80560064109` |
| 第 2 步 灰階 7 個與 IR 碎框核對 | `v20/v20_positions.json` | 62,284 | `b75caafa39b3c410ad2836f7490b13554e0e4aa9beaad0e0ae2ea85bc26d34f0` |
| 第 2 步 VLM 否決名單 | `v20/bags.json` | 155,363 | `d5810f806771ac9876e033c7811feddd8d71a472ebe65355ebc9d03d760f19dc` |
| 第 4 步 虛無估計（不影響輸出） | `v20/bags_f0055.json` | 155,757 | `338847087487a2d3e6ed6fbd8fc1c969185942632fbe7112507ccebd2a5c96a5` |
| 第 4 步 虛無估計（不影響輸出） | `v20/cells_20261121.json` | 22,230 | `20d63303b221293f41fac3b3228247bee75acafb0cf631e4d2bb3a553954ad31` |
| 第 2 步產物 f1_bundle（提交檔 MD5 `2edfe9e5…`） | `final/f1_bundle/submission.json` | 6,791,284 | `9b971a4cba517a361477039cca09bd303578310cb97f0f6b5061bbd20c84ae7a` |

## 最終檔 v49b 的灰階 VLM（v39a 再加 29 個熱點；2026-12-04 00:27 在 5090 逐檔算的 SHA-256）

| 用途 | 路徑 | 大小 bytes | SHA-256 |
|---|---|---:|---|
| v49b 灰階 VLM adapter（LoRA） | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_gray_examples_v1/adapter/adapter_model.safetensors` | 79,676,616 | `fb6ce76623af42f9f57889f4e2cad27b38410c59cfb4d202c146be51bf0a5a1c` |
| adapter 設定 | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_gray_examples_v1/adapter/adapter_config.json` | 1,266 | `0c2e688788793c0d04f2043b2ca69d8ddbf3d28581e7ae8aa35c2f0f577a2d4b` |
| 訓練紀錄 | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_gray_examples_v1/fit.json` | 7,316 | `ef4cd29491e75186b1a0fb1da8fd73af28333ad85c5b467a2acf6cafe2b30b3d` |
| 重載核對紀錄 | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_gray_examples_v1/replay.json` | 1,864 | `0929484f5635d4f824fb723482b04b04d7b40a7688cbe30650846263a3b3ea01` |

## 最終答案 v53a 的測試 2 VLM 與合成輸入（v49b 再加 252 個熱點；12/04 在 5090 逐檔算的 SHA-256）

| 用途 | 路徑 | 大小 bytes | SHA-256 |
|---|---|---:|---|
| v53a 測試 2 VLM adapter（LoRA） | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_test2_colourgan_v16/adapter/adapter_model.safetensors` | 79,676,616 | `4efcee0e80e2e5935ae429bd0c3bef2328413a7a3c38eb0b307796cf278ad781` |
| adapter 設定（和 v49b 相同） | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_test2_colourgan_v16/adapter/adapter_config.json` | 1,266 | `0c2e688788793c0d04f2043b2ca69d8ddbf3d28581e7ae8aa35c2f0f577a2d4b` |
| 訓練紀錄 | `<ROOT>/runs/research_20261203/gray_vlm_fullfit/aicup_solar_test2_colourgan_v16/fit.json` | 7,565 | `4f985f8e3218118b2c1f59d21e2c9b64ce1e2d9738dd852da34a3a9b185a81b7` |
| 打分範圍（簽章） | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/scope.json` | 158,079 | `3d979d5dd40ae32ed36c8f831ed371e68a292e6ef455d1b09149935a771e8af8` |
| 16,343 個偽彩色框的分數 | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/scores.json` | 3,260,603 | `5a7fef24fa26d7fbb7bd03df154405cb5244f33b30b47fc55475d522cf29c7fa` |
| 分數收據 | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/score-receipt.json` | 180 | `0a80e4d7ae0b8cdebc8512071f15abdc82a471cd6bc6f5bed1c0f6cbf862e34a` |
| v53a 提交檔（＝上傳檔） | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/delivery_add_only/submission.json` | 6,082,012 | `05b76b7b869adb701298db2095455b8f8a18e1253295adc47516f5d3f14c4855` |
| 組檔收據 | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/delivery_add_only/delivery.json` | 1,225 | `e5637b61a476978c680eef24114d3cd31f3b7772fb29d35cb41993fff22e7f32` |
| 成因句收據 | `<ROOT>/runs/research_20261203/vlm_seg0aug/aicup_solar_test2_colourgan_v16/delivery_add_only/reason-receipt.json` | 41,491 | `8fc257ecc680209de57ee4c6e7273a798e17e983597f368eebd81d91d2e68b22` |
| 熱點上色 GAN 產生器（h7） | `<ROOT>/runs/synth_keep/aicup_synth/hot_gan_colour/h7_smoke/G_ema.pt` | 31,399,063 | `922ac28e3044a48ca261cc1312339bdc161585888601ab53dd0d3f0f9174b2a4` |
| h7 閘門與量測 | `<ROOT>/runs/synth_keep/aicup_synth/hot_gan_colour/h7_smoke/metrics.json` | 2,844 | `405345ae02982ca5d17474eb1acbdc2f3c307b3eb76a6add54ae80733689a842` |
| h7 影格曲線 | `<ROOT>/runs/synth_keep/aicup_synth/hot_gan_colour/h7_smoke/transforms.json` | 1,862,810 | `486a3a2c1ed4e6b9b639f03bf94e8d37603d1e1b41ef3f6566043f0508de6720` |
| 修框紀錄（2 號，色差 170） | `<ROOT>/runs/synth_keep/aicup_synth/hot_gan_colour/h7dme170/fix_receipt.json` | 259,922 | `3c3878e83b2048934242ad38da0d782b2b0427fad444551663bb7e862df48f7f` |
| 修框版閘門 | `<ROOT>/runs/synth_keep/aicup_synth/hot_gan_colour/h7dme170/metrics.json` | 3,802 | `2a3ed1128a7e06c16b4581fbd142bd53851e87913cbd5ef0c178be913d79e252` |

## 本清單在 GPU 主機上的檔案已在比賽結束後全部清除
