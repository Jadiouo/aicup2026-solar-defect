# ranking：hotspot 候選框的排序訊號

最終提交檔 `sub123_dcaColor12` 的 hotspot 是這樣決定的：偵測器先給每個 IR 模組一個基準標籤，再由「排序訊號」決定哪些偽色（pseudo-color）IR 模組改標、加標或移除 hotspot。
本目錄放的是這些排序訊號的產生程式與說明；真正依訊號改標籤的批次步驟在 `postprocess/`，不在這裡。

| 子目錄 | 內容 |
|---|---|
| `entities/` | 跨幀實體：同一片模組出現在多張近重複影像，把它們連成同一個 entity（SIFT＋RANSAC 單應性） |
| `nodes/` | 節點表（每幀每片模組一列）、物理特徵、圖層特徵 |
| `cnn/` | 模組 crop 資料包、ConvNeXt 分類器（T4／F2A／上下文 ctx）、偽標籤自訓 CNN 與聚合（`cnn_em`） |
| `llp/` | LLP：用歷史提交的 Public 成績擬合每框是真 hotspot 的機率 |
| `fuse/` | FUSE：nnPU 與 RECT 兩個 CNN 的排序，與最後加進提交檔的 30 個框 |

權重：FUSE 的四個 CNN 是原檔（`weights/ranking/`，約 425 MB）。T4 的 M0／M1 與上下文 CNN 的 seed 0、1 也是原檔（`weights/hotspot/orig_*`）；自訓 CNN 的 80 個模型與 F2A 的 5 個是賽後重訓補存的（`weights/hotspot/retrain_cnnem_*`、`retrain_f2a_*`，與原分數的差異見套件根目錄 `WEIGHTS.md`）。後處理仍讀 `assets/scores/` 內保存的原始分數。

## 1. 使用 Public 排行榜成績的部分

只列事實：哪個程式讀了什麼、擬合了什麼。

- `llp/llp_fit.py`、`llp/llp_model.py`、`llp/llp_pick_phys.py` 讀歷史提交矩陣 H 與 Public 排行榜的成績。H 的每一列是一個歷史提交，內容是它把哪些 IR 模組標成 hotspot；成績取該提交的 `TIoU_hotspot`、`TIoU_solar_panel`、`TIoU_crack`。程式用這些方程式擬合「每個 hotspot 預測框是 GT 的機率 p」（偽色與灰階各一組係數）。
- `llp/submission_matrix.py` 由 `assets/ranking/public_scores_for_llp.csv`（排行榜成績，欄位 `submission, submitted_at_taipei, total, F1_TEXT, F1_TIoU, TIoU_crack, TIoU_hotspot, TIoU_solar_panel`）與歷史提交 JSON 建出 H 與逐列 meta。發布版本：`assets/public_dependent/submission_history_matrix.npy`（64 列）與 `assets/ranking/submission_history_meta.csv`。
- `llp/llp_soft_labels.py` 用 LLP 的 p 當 CNN 自訓的軟標籤（`softclean` 只用前 48 列，`softall` 用前 54 列）。`cnn/selftrain.py --labels soft` 與 `cnn/aggregate_variants.py softclean` 因此間接用到 Public 成績。最終提交鏈用的是 `softclean` 版（`assets/scores/nodes_cnn_softclean.parquet`）。
- 自訓 CNN 的硬偽標籤（`nodes/build_nodes.py` 的 `pl`）來自歷史提交 `sub90a_prop300_crackS` 的 hotspot 標籤（該提交的框由跨幀傳播加上舊分數挑選，見 `postprocess/`），不直接用 Public 成績，但該基準檔本身是歷史提交之一（曾上傳 Public）。
- `fuse/select_fuse_pool.py` 的候選池讀 `assets/ranking/fuse_pool_candidates.csv`：欄 `bt`（b2／b3）表示該框所在影像在 Public 判讀中屬哪一批，`sel_base`、`sel102b` 是該框是否曾被歷史提交選成 hotspot。這張表是發布的結果，本包不含它的產生過程（需要 Public 成績的成員表）。
- `nodes/phys_entity.py`、`cnn/make_nodes_cnn.py` 的診斷段落（選用，`--subs-dir`）用 Public 判讀過的歷史批次算 AUC，不影響輸出檔。
- 上述 `llp_*` 腳本沒有 Public 成績與歷史提交矩陣就無法重跑；沒有這兩份輸入時，改用發布的 `assets/public_dependent/llp_p_phys.parquet` 與 `assets/scores/nodes_cnn_softclean.parquet`。

## 2. 重新產生分數：分數檔對照表

「位元可重現」欄的意思：同一份輸入與同樣的軟體版本下，輸出是否逐位元相同。CNN 訓練不保證；後處理鏈使用的是已存的原始分數。
所有路徑以 PKG 根目錄為工作目錄。`work/ranking/…` 是腳本預設的輸出位置；`assets/…` 是隨包資料（可直接讀，不必重跑）。

| 分數檔（發布位置） | 產生腳本 | 輸入 | 位元可重現？ |
|---|---|---|---|
| `assets/scores/crop_pack_meta.parquet`（`work/ranking/crop_pack/pack_meta.parquet`） | `cnn/build_crop_pack.py train／ext／test`，再 `cnn/merge_pack_meta.py` | `data/train/IR`、`data/test/IR`、外部資料集（不隨包）、`assets/ranking/{folds_v2.csv, entities_v2_*_ir.parquet, entities_v3_test_ir_color.parquet, external_manifest.parquet}`、偵測基準提交 `work/chain/sub48_best.json` | meta 是確定性；crop 影像取決於 OpenCV 版本（未驗證）。外部資料集需自行取得（來源與授權見 `assets/ranking/external_manifest.parquet` 的 `source`、`license` 欄），本包未收 |
| `assets/scores/test_crop_meta.parquet` | 同上（test 部分的 `test_meta.parquet`） | 同上 | 同上 |
| `assets/derived/entities_test.parquet`（偽色實體） | `entities/build_entities.py --split test --modality color` → `entities_test_color.parquet` | `test_meta.parquet`、test 影像、`--polys` | SIFT／RANSAC，單執行緒；OpenCV 版本間是否逐位元相同：未驗證 |
| `assets/derived/test_entity_v2.csv`（灰階實體 v2） | `entities/build_entities.py --split test --modality gray`、`--split train`，再 `entities/cycle_check.py` | 同上 | 同上 |
| `work/ranking/entities/propagation_targets.csv` | `entities/propagation_targets.py` | 實體表、底檔標籤、分數 | 是（純 pandas） |
| `work/ranking/nodes/nodes.parquet`（節點表，無 CNN 分數） | `nodes/build_nodes.py` | `test_meta.parquet`、`entities_test_color.parquet`、`assets/scores/hotspot_ensemble_scores.csv`、`clf_d_scores.parquet`（欄 `clf_D, fused_D`）與 `ctx_clf_scores.parquet`（欄 `ctx clf`）（兩份是其他 hotspot 分類器的逐框輸出，**未隨包**）、底檔提交 `sub90a_prop300_crackS.json` | 是（給定輸入；5 折分組 seed 0） |
| 自訓 CNN 原始分數 `work/ranking/cnn_raw/s_<標籤>_<變體>_s<seed>_f<fold>.npy` | `cnn/selftrain.py` | `crop_pack`、`nodes.parquet`、`runs/M0_s0／M1_s0/last.pt`（T4 權重；`M0_s0`、`M1_s0` 可由 `weights/hotspot/orig_M0_s0.pt`、`orig_M1_s0.pt` 複製過來（純 state_dict）） | **否**（GPU 訓練）；沒有權重，只能用已存的分數 |
| `assets/scores/nodes_cnn.parquet`（含 `cnn_em`） | `cnn/aggregate_selftrain.py`（→`cnn_scores.parquet`），再 `cnn/make_nodes_cnn.py` | 上列 npy、`nodes.parquet`、`sub86a_ctxEnt300.json` | 聚合本身確定；輸入 npy 不保證 |
| `assets/scores/nodes_cnn_s3.parquet`、`nodes_cnn_softclean.parquet` | `cnn/aggregate_variants.py S3 softclean` | npy（`small_*_in` 硬標籤；`softclean` 軟標籤）、`nodes_phys.parquet` | 聚合確定；訓練不保證 |
| `assets/scores/nodes_phys.parquet` | `nodes/phys_feats.py test`，再 `nodes/phys_entity.py` | `nodes_cnn.parquet`、crop 包 | 是（確定性影像統計）；依賴 crop 包 |
| `assets/derived/image_features.parquet` | `nodes/image_features.py` | `nodes_phys.parquet`（含 `cnn_em`） | 是 |
| `assets/public_dependent/submission_history_matrix.npy`＋`assets/ranking/submission_history_meta.csv` | `llp/submission_matrix.py build／append` | 歷史提交 JSON、排行榜成績 CSV | 取決於是否取得全部歷史提交檔；發布版為結果 |
| `assets/public_dependent/llp_p_phys.parquet` | `llp/llp_pick_phys.py` | `nodes_phys.parquet`、歷史提交、成績 CSV | 單次 L-BFGS，起點固定；torch／scipy 版本差異未驗證 |
| LLP 的 p（`p_base64.npy`、`p_lam9764.npy`、`p_cal64.npy`） | `llp/llp_fit.py <tag> [選項]` | `nodes_phys.parquet`、H、meta | 同上（PyTorch LBFGS，CPU） |
| 軟標籤 `p_clean48.npy`、`p_all54.npy` | `llp/llp_soft_labels.py --rows 48／54` | 同上 | 同上 |
| `assets/scores/f2a_cnn/F2A_full_s{0..4}/test_scores.parquet` | `cnn/train_f2a.py` | crop 包、`prep_f2a_meta.py` 輸出、`assets/ranking/ext_keep_F2_full.npy` | **否**（GPU 訓練）；賽後重訓的 5 個權重在 `weights/hotspot/retrain_f2a_*`（`WEIGHTS.md` 第 4 節），不在最終檔的選取鏈上 |
| `assets/scores/context_cnn/ctx_i_s{0,1}/test_scores.parquet` | `cnn/build_ctx_pack.py`＋`cnn/train_ctx.py` | ctx 包 | **否**；原始權重在 `weights/hotspot/orig_ctx_i_s{0,1}.pt` |
| `assets/ranking/fuse_member_scores/{PU15_s0,PU15_s1,RECT_s0,RECT_s1}/test_scores.parquet` | `fuse/train_nnpu.py`、`fuse/train_rect.py`（權重在 `weights/ranking/`） | crop 包；RECT 另需 `fuse/build_rect_pack.py` 的攤平包 | **否**（GPU 訓練）；有權重可重新推論，推論本身確定 |
| `work/ranking/fuse/fuse_scores.parquet` | `fuse/fuse_rank.py` | 上列四個 `test_scores.parquet`、`nodes_phys.parquet`（取 `is_color`） | 是（已用發布的分數核對，見下） |
| `work/ranking/fuse/fuse_pool_top30.{csv,json}` | `fuse/select_fuse_pool.py` | `fuse_scores.parquet`、`assets/ranking/fuse_pool_candidates.csv` | 是（已核對，見下） |

核對結果（已實際執行，輸出寫在暫存資料夾，未寫入包內）：用發布的四個 `test_scores.parquet` 跑 `fuse_rank.py` 與 `select_fuse_pool.py`，得到的前 30 個框與 `assets/public_dependent/hotspot_twins_fuse30.json` 完全相同（順序也相同；池大小 98）。其他腳本只做了語法檢查（`py_compile`），沒有執行：它們需要影像、外部資料或 GPU。

## 3. 訓練指令

資料配置：`data/train/{EO,IR}/{image,label}/`、`data/test/{EO,IR}/image/`（不隨包）；外部資料集放 `data/external/…`（不隨包，路徑對照 `assets/ranking/external_manifest.parquet` 的 `orig_path` 欄）。
語言與函式庫：Python 3、PyTorch、timm（ConvNeXt）、OpenCV、pandas、scipy、scikit-learn、shapely。
偽色影像還原的調色盤檔放 `assets/ranking/palette/`（可用環境變數 `RANKING_PALETTE_DIR` 改位置）。

超參數出處欄：括號內是記錄的檔案；「TODO：未留紀錄」表示比賽期間沒有存下。

| 模型 | 指令（PKG 根為工作目錄） | 超參數與出處 | 硬體／時間（比賽期間記錄） |
|---|---|---|---|
| crop 包（前置） | `python ranking/cnn/build_crop_pack.py {train,ext,test}`；`python ranking/cnn/merge_pack_meta.py` | 112x112、外擴 0.15、p1-p99 拉伸（`build_crop_pack.py` 檔頭） | CPU；TODO：未留紀錄 |
| T4 M0／M1（自訓 CNN 的初始權重） | `python ranking/cnn/train_t4.py --run M0_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960`；`--run M1_s0 --norm img` | ConvNeXt-T、9 頭、AdamW lr 2e-4、wd .05、drop_path .1、bs 128、20 x 40,960（比賽期間 T4 實驗紀錄，不隨包，共用設定，已寫入 `train_t4.py` 檔頭） | GPU 伺服器 RTX8000，約 530 s／run、VRAM 4.3 GB |
| F2A_full（灰階 +300 的來源） | `python ranking/cnn/prep_f2a_meta.py …`；`python ranking/cnn/train_f2a.py --run F2A_full_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960 --ext_keep assets/ranking/ext_keep_F2_full.npy`（seed 0–4） | 同 T4＋外部 local_spot 正例篩選（`train_f2a.py` 檔頭） | GPU 伺服器 RTX8000；seed 0：525 s，seed 1：535 s；seed 2–4：TODO：未留紀錄 |
| 上下文 ctx_i | `python ranking/cnn/build_ctx_pack.py {train,ext,test,merge}`；`python ranking/cnn/train_ctx.py --run ctx_i_s0 --seed 0 --ext_val`（seed 0、1 進最終鏈） | 4 通道 ConvNeXt-T，其餘同 T4（`train_ctx.py` 檔頭） | GPU 伺服器 RTX8000；每 run 9–10 分為計畫估計，非實測 |
| 偽標籤自訓 CNN（`cnn_em` 的來源） | 見下一段 | lr 5e-5、8 epoch x 4,096、bs 128、25% 正例，5 折依 entity 交叉擬合（`selftrain.py`；比賽期間的實驗紀錄（不隨包）） | GPU 伺服器 RTX8000-12Q；約 105–136 s／模型，120 個新模型合計 4.78 小時 |
| nnPU PU15（FUSE） | `python ranking/fuse/train_nnpu.py --run PU15_s0 --norm crop --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pu --pu_prior_mult 1.5`（seed 0、1） | π＝.03292＝1.5 x (444+142)/26,701；其餘同 T4（原 run 的 `train.log` 第一行；已寫入 `train_nnpu.py` 檔頭） | 本機 RTX 5070 Ti，torch 2.10.0+cu128，約 299 s／run |
| RECT（FUSE） | `python ranking/fuse/build_rect_pack.py all`；`python ranking/fuse/train_rect.py --run RECT_s0 --norm rect --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4`（seed 0、1） | 同 PU15，但不用 `--pu`，輸入為攤平 crop（原 run 的 `train.log`） | 本機 RTX 5070 Ti，約 293 s／run |
| LLP | `OMP_NUM_THREADS=4 python ranking/llp/llp_fit.py base64`、`… lam9764 lam=.97`、`… cal64 cal=1` | ρ＝.388、G＝1075、TH＝.92；hotspot 與 panel 兩組方程式（`llp_fit.py` 檔頭） | 本機 CPU；耗時 TODO：未留紀錄 |

自訓 CNN 的三組指令（最終鏈用）：

```
# base：ConvNeXt-T，硬偽標籤，seed 0、1（比賽期間 r92 做法；之後 aggregate_selftrain.py 聚合成 nodes_cnn.parquet）
python ranking/cnn/selftrain.py --labels hard --variants crop_m0,img_m1 --seeds 0,1
# S3：ConvNeXt-S（ImageNet 初始化），硬偽標籤，seed 0、1、2
python ranking/cnn/selftrain.py --labels hard --variants small_crop_in,small_img_in --seeds 0,1,2
# softclean：ConvNeXt-T，LLP 軟標籤（前 48 列擬合），seed 0、1、2
python ranking/llp/llp_soft_labels.py --rows 48            # 先產生 p_clean48.npy
python ranking/cnn/selftrain.py --labels soft --label_file work/ranking/llp/p_clean48.npy --label_tag softclean --variants crop_m0,img_m1 --seeds 0,1,2
```

聚合：`python ranking/cnn/aggregate_selftrain.py`（base）；`python ranking/cnn/aggregate_variants.py S3 softclean`。
注意：比賽期間 base 的 seed 0、1 是 r92 階段訓練的，檔名沒有標籤型態前綴；本包的 `selftrain.py` 一律寫 `s_hard_…`，`aggregate_selftrain.py` 的 `--labtag hard` 對應這個命名。

## 4. 程式與資產位置

腳本預設的輸入位置（不在 `ranking/` 內、由其他部分提供）：

| 檔 | 用途 | 狀態 |
|---|---|---|
| `work/chain/{sub48_best, sub86a_ctxEnt300, sub90a_prop300_crackS, sub93a_90aRm34Add125}.json` 與其他歷史提交 | polygon 來源、底檔標籤、LLP 的 H | 由入口 (a)（`python final/build_submission.py`）在 `work/chain/` 產生；LLP 的 H 用到的其餘歷史提交不隨包，隨包的是結果檔（`assets/public_dependent/submission_history_matrix.npy`） |
| `assets/scores/hotspot_ensemble_scores.csv` | `build_nodes.py` 的 `score_ens` | 已在 `assets/scores/` |
| `assets/scores/clf_d_scores.parquet`、`ctx_clf_scores.parquet` | `build_nodes.py` 的 `clf_D／fused_D／ctx` | **未隨包**（TODO：未決定是否放入 `assets/scores/`；發布的 `nodes_phys.parquet` 已含這些欄） |
| `assets/ranking/*`（本目錄的小檔資產） | 外部資料 manifest、folds、實體 v2/v3、ext_keep、調色盤、FUSE 成員分數與候選池、排行榜成績 CSV | 已放入 |
| 外部資料集（`data/external/…`） | crop 包的 ext 部分 | 不隨包 |
| `common/ir_normalize.py` | 偽色還原（`decode`、`is_color`） | 已在 `common/` |

另外 `training/hotspot_classifiers/cnn_em/` 也收有自訓程式（`selftrain_cnn2.py`、`agg2.py`）的整理版；`ranking/cnn/` 是本部分的版本，兩者為同一條訓練的不同整理，以訓練設定說明為準時看本檔（TODO：兩份未做逐行比對）。

## 5. 已知限制與 TODO

- CNN 訓練（T4、F2A、ctx、自訓、PU15、RECT）不保證逐位元重現：GPU、torch／timm 版本、fp16 與非決定性 kernel 都會改變分數。同設定只換 seed，灰階 top-84 就差 19 個（22.6%，比賽期間的實驗紀錄，不隨包）。因此提交鏈使用多 seed 平均或實體平均，並以保存的分數為準。
- 重訓權重（F2A、自訓 cnn_em 的 80 個模型）與原分數不是逐位相同（`WEIGHTS.md`）；後處理鏈使用的是 `assets/scores/` 內保存的原始分數。
- 比賽期間另有未納入的發散探索（新比對器 r97_relink 的實體表、GNN、批次挑選與探針腳本）：沒有進最終鏈，或屬 `postprocess/`；本目錄不含。
- 跨幀實體是 SIFT 加 RANSAC 的自動結果，沒有逐一人工核對；train 灰階一致率 0.9856（比賽期間的實驗紀錄（不隨包）），偽色版沒有 GT，只能用循環一致性間接檢查。
- LLP 的 p 在低分端不可信（比賽期間 11/11 起的結論），最終鏈只在「CNN 低且票數低」時用它刪框。
- 發布的 H（64 列）與逐列 meta 是比賽期間逐批追加後的結果；`submission_matrix.py` 的 `build／append` 依相同規則寫成，但本包沒有重跑核對。
- 每個腳本檔頭有「已知不確定性」；耗時記錄不全處已標「TODO：未留紀錄」。
