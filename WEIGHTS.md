# 熱斑分類模型權重說明（WEIGHTS）

範圍：最終提交檔 `sub123_dcaColor12` 的 hotspot 選取用到的分類模型（`weights/hotspot/`、`weights/ranking/`、`weights/hotspot_branch/`）。偵測器權重（`weights/detection/`）見 `detection/README.md` 與 `weights/detection/README.md`。
逐檔大小與 sha256 在各資料夾的 `SHA256SUMS`（`weights/` 底下另有一份涵蓋全部檔案的 `SHA256SUMS`）與 `ASSETS.md`；訓練程式在 `training/hotspot_classifiers/`、`training/hotspot_branch/`、`ranking/`。

比賽期間，七個熱斑分類器、自訓 CNN、第二與第三個 ConvNeXt-T 分類器只保存了對測試模組的逐框分數，沒有保存權重。賽後以原程式、原設定與原種子重新訓練並補存權重；本檔量化「重訓權重」與「原分數」的差異。**後處理鏈（`final/build_submission.py`）讀的一律是原分數**（`assets/`），重訓權重只用於重新推論（`run_inference.sh`）或重新訓練，不會改變入口 (a) 的結果。

## 0. 先看這裡：權重分類

| 類別 | 檔名前綴（資料夾） | 個數 | 狀態 | 與原分數的差異 |
|---|---|---|---|---|
| A. 原始權重（位元組與原檔相同，未轉換） | `orig_`（`weights/hotspot/`） | 4（M0_s0、M1_s0、ctx_i_s0、ctx_i_s1） | 原始 | 以 CPU fp32 重算 600 個隨機 test crop 與原 `test_scores.parquet` 的 local_spot：Spearman ≥ 0.999991，最大絕對差 ≤ 0.004（原分數是 GPU fp16 autocast 算的，差異屬數值誤差） |
| B. 熱斑分類器 b、c、d、cnx112、dino、dinob、vits | `retrain_cls_`（`weights/hotspot/`） | 14（7 個家族 × seed 0、1） | **重訓** | **逐位元相同**：7 個家族（各 2 個 seed）的 test logits 與原檔以 `np.array_equal` 比對皆為 True；七成員集成的 top909、群 A 703、選集 1,612 全部相同 |
| C. cnn_em 系列（自訓偽標籤 CNN，交叉擬合模型） | `retrain_cnnem_`（`weights/hotspot/`） | 80（base 20、softclean 30、S3 30） | **重訓** | base、softclean 聚合後的 cnn_em Spearman ≥ 0.9999994；S3（ConvNeXt-S）聚合後 cnn_em Spearman 0.9891、top1000 重疊 945；sub102b 規則重做：新規則選 53 個，全部在原 69 個內，且包含最終檔留下的那 50 個 |
| D. F2A_full_s0–s4（**不在最終檔的選取鏈上**，只供一個探針版本） | `retrain_f2a_`（`weights/hotspot/`） | 5 | **重訓** | 單 seed 與原分數 Spearman 0.924–0.955；5 seed 平均 0.9868；灰階 top300 重疊 259（原 seed 0 對 seed 1 是 222，即在 seed 雜訊範圍內） |
| E. nnPU（PU15）與 RECT（FUSE 訊號） | `weights/ranking/` | 4 | 原始 | CPU 重算 Spearman ≥ 0.999991 |
| F. 第二分類器 D（128×64 單模組輸入） | `retrain_D*`（`weights/hotspot_branch/`） | 6 | **重訓**（非逐位相同） | 見第 6 節：偽色 Spearman 0.979、灰階 0.991 |
| G. 第三分類器 C（112×112 鄰居視窗＋模組遮罩，4 通道） | `retrain_C*`（`weights/hotspot_branch/`） | 6 | **重訓**（非逐位相同） | 見第 6 節：偽色 Spearman 0.969、灰階 0.978 |
| H. YOLOv8s 模組偵測器（切外部熱像圖的模組用） | `orig_zenodo_yolov8s_module_det.pt`（`weights/hotspot_branch/`） | 1 | 原始 | 不適用 |

### 重訓與原分數的差異從哪來

- **B 類逐位元相同的原因（推論）**：重訓用與原流程相同的 Modal T4、torch 2.8.0、timm 1.0.20、相同 seed、相同資料，cuDNN 走同一條路徑。證據：b 重訓兩次（兩次獨立執行），兩次的權重 sha256 相同、logits 相同；訓練 loss 曲線與原紀錄逐 epoch 相同。**換 GPU 型號或套件版本就不保證**，C、D、F、G 類即為例子。
- **C、D 類沒有逐位元相同**：原訓練是學校的 RTX 8000-12Q、torch 2.6.0+cu126；重訓是 Modal T4、torch 2.6.0+cu124（timm 1.0.30）。差異是 GPU 數值路徑造成的；對照基準是「原始的兩個 seed 之間」的差異。

### 載入方式

- `orig_*.pt`：直接是 `state_dict`（`torch.load`），模型為 `timm.create_model("convnext_tiny", num_classes=9, pretrained=False)`；`orig_ctx_*` 的第一層卷積是 4 通道（見 `training/hotspot_classifiers/verify_original_weights.py` 的 `build`）。
- `retrain_*.pt`：`{"state_dict": fp16, "meta": {...}}`，`meta` 內有 arch、kwargs、seed、fold、輸入尺寸；載入時先 `v.float()` 再 `load_state_dict`。已驗證 fp16 存檔再轉回 fp32 的 test 分數與原 fp32 模型的差異（各節）。
- `weights/hotspot_branch/` 的載入方式見第 6 節。

## 1. A 類：原始權重（4 個）

| 檔名 | 用途 | 訓練硬體與時間 | 超參數 | 與原分數差異（CPU 重算 600 crop） |
|---|---|---|---|---|
| `orig_M0_s0.pt` | cnn_em 的初始化（crop_m0 變體）；T4 管線基準 CNN | 學校 RTX 8000-12Q；527.6 s；VRAM 4.30 GB；torch 2.6.0+cu126 | `train_t4.py --run M0_s0 --norm crop --seed 0`，20 epoch × 40,960，lr 2e-4、128 px | Spearman 0.9999950；最大差 0.0024 |
| `orig_M1_s0.pt` | cnn_em 的初始化（img_m1 變體；整圖相對亮度） | 學校 RTX 8000-12Q；530.7 s；VRAM 4.30 GB；torch 2.6.0+cu126 | 同上，`--norm img` | Spearman 0.9999948；最大差 0.0040 |
| `orig_ctx_i_s0.pt` | 灰階 hotspot 的上下文 CNN（含鄰居上下文的 4 通道） | 學校 RTX 8000-12Q；945.0 s；VRAM 4.31 GB；torch 2.6.0+cu126 | `ranking/cnn/train_ctx.py`，只用真實資料、20 epoch × 40,960 | Spearman 0.9999946；最大差 0.0034 |
| `orig_ctx_i_s1.pt` | 同上（seed 1） | 學校 RTX 8000-12Q；940.0 s；VRAM 4.31 GB；torch 2.6.0+cu126 | 同上，seed 1 | Spearman 0.9999948；最大差 0.0016 |

`weights/ranking/` 的 PU15_s0/1、RECT_s0/1（FUSE 訊號）：CPU 重算 Spearman 0.999995、0.999992、0.999996、0.999996。訓練環境（依訓練 log 的 torch 版本判斷，推論）：本機 RTX 5070 Ti，torch 2.10.0+cu128，每個約 293–299 s，VRAM 2.96 GB。
核對程式與輸出：`training/hotspot_classifiers/verify_original_weights.py`、`results/original/verify_orig.json`。

## 2. B 類：重訓的 hotspot 分類器（14 個，logits 與原檔逐位元相同）

做法：`training/hotspot_classifiers/src/` 的訓練程式（`train_cnx.py`、`train_cnx_rt.py`、`rt_aug.py`、`train_gen.py`）是原程式的逐字複本，用 `modal_retrain_cls.py` 在 Modal T4 重訓。與原流程唯一差別：(1) 只跑「最終訓練」（全部資料、seed 0、1、對 test crop 推論），原流程另跑的交叉驗證／AUC 檢查不重跑；(2) 存 fp16 權重並在容器內驗證 fp16 重載後的 test logits；(3) 記錄秒數與 GPU 峰值。

| 家族 | 模型 | 訓練設定 | 重訓秒數（seed 0／1） | GPU 峰值 | fp16 重載最大 logit 差 |
|---|---|---|---|---|---|
| b | ConvNeXt-T，per-crop p1–p99 拉伸 | 外部資料加官方 IR，8 epoch | 142／121 | 2.61 GiB | 0.160／0.113 |
| c | ConvNeXt-T，加偽色往返增強 | `train_cnx_rt.py` 的設定 | 182／166 | 2.35／2.41 GiB | 0.059／0.053 |
| d | b 的 base 加 test 偽標籤微調 | 微調 2 epoch、lr 5e-5 | 196／166 | 2.76 GiB | 0.098／0.120 |
| cnx112 | ConvNeXt，112 輸入 | 16 epoch | 331／332 | 2.41 GiB | 0.062／0.062 |
| dino | DINOv2 ViT-S（`vit_small_patch14_dinov2`），輸入 154 | 12 epoch | 200／193 | 1.20 GiB | 0.059／0.070 |
| dinob | DINOv2 ViT-B（`vit_base_patch14_dinov2`），輸入 154 | 12 epoch | 411／403 | 2.68 GiB | 0.059／0.105 |
| vits | ViT-S/16（`vit_small_patch16_224.augreg_in21k_ft_in1k`），輸入 160 | 12 epoch | 179／174 | 0.96／1.00 GiB | 0.209／0.146 |

七個家族各 2 個 seed 的 test logits 與原檔以 `np.array_equal` 比對皆為 True。fp16 重載後的 Spearman 皆 ≥ 0.999989。
b 另外重訓了第二次（兩次獨立執行）：兩次權重 sha256 相同；上表是第二次的秒數。

集成層級（用重訓分數重做七成員 rank 平均，對照原集成；程式 `training/hotspot_classifiers/compare_cls.py`，結果 `results/cls/compare_cls.json`）：

| 指標 | 數字 |
|---|---|
| 7 成員全部重訓 | True |
| 集成分數 Spearman | 1.0 |
| top909（每圖 ≤ 4）重疊 | 909／909 |
| 群 A（偽色、全域排名 ≤ 2000、圖內排名 ≥ 5）重疊 | 703／703 |
| 選集（top909 ∪ 群 A）重疊 | 1612／1612（Jaccard 1.0） |
| 對照：原本同一成員 seed 0 與 seed 1 的 top909 重疊（雜訊尺度） | b 621、c 635、d 683、cnx112 618、dino 699、dinob 688、vits 607 |

## 3. C 類：cnn_em 系列（80 個重訓小模型）

### 3.1 最終檔實際需要哪一組

- **base**（LLP 特徵 `cnn_em`，供批次挑選與 sub102b 規則）：ConvNeXt-T，`crop_m0`、`img_m1` 各 seed 0、1 × 5 折 = 20 個。`crop_in` 變體（10 個）只當對照，不進 `score`，**未重訓**。
- **softclean**（LLP 軟標籤 `p_clean48.npy`）：ConvNeXt-T，`crop_m0`、`img_m1` 各 seed 0、1、2 × 5 折 = 30 個。`softall` 與其他硬標籤變體**未重訓**（不在最終檔的選取鏈上）。
- **S3**（ConvNeXt-S）：`small_crop_in`、`small_img_in` 各 seed 0、1、2 × 5 折 = 30 個。
- 共 80 個（比賽期間訓練的模型更多，**不是全存**，只存最終檔用到的三組）。每個權重 fp16：tiny 55.7 MB、small 99.0 MB。

### 3.2 重訓流程

`training/hotspot_classifiers/modal_retrain_cnn.py` 加 `cnn_em/selftrain_cnn2.py`（訓練迴圈一字未改；hard 模式 seed 規則為 `seed×100+fold`；只多三處標 `RETRAIN-ADD` 的存權重與驗證）與 `cnn_em/train_t4.py`。輸入：`M0_s0`／`M1_s0` 初始化、節點表、`p_clean48.npy`、crop 包。ConvNeXt-S 的 ImageNet 初始化從 Hugging Face 下載，sha256 與原訓練用的 safetensors 相同（`eb6f6171daa484fac5e74c28cba90de9328939c03ee96d7e163a0c421898280e`）。硬體：Modal T4（8 vCPU）；為縮短牆鐘時間，S3 的 `small_img_in` 把 seed 1 與 seed 2 交給另外兩個容器（設定完全相同）。

### 3.3 與原分數的差異（`training/hotspot_classifiers/compare_cnn.py`；原 npy 為 27,536 個 test crop 的 local_spot 機率）

| 組 | 個數 | 逐模型 Spearman（最小／中位） | 逐模型最大機率差（中位／最大） | 聚合 cnn_em Spearman | top1000／top2000 重疊 | 對照：原始「同組兩個 seed」逐模型 Spearman 中位 |
|---|---|---|---|---|---|---|
| base | 20 | 0.999992／0.999997 | 0.0066／0.0168 | 0.9999994 | 1000／1998 | 0.9444 |
| softclean | 30 | 0.999999／0.999999 | 0.0013／0.0021 | 0.9999998 | 1000／2000 | 0.9766 |
| S3 | 30 | 0.788724／0.908484 | 0.9163／0.9664 | 0.9891497 | 945／1965 | 0.8263 |

- held-out AUC（對硬偽標籤）折平均，原／重訓：base 0.9561／0.9561、softclean 0.9437／0.9437、S3 0.9556／0.9554（AP 0.8895／0.8897）。
- **sub102b 規則重做**（`never & cnn_em≥.9 & S3≥.9`，扣掉 a）：候選池 13,776；原規則 69 個，用重訓分數得 53 個，全部在原 69 個內；最終檔實際留下的 50 個，重訓規則**全部選到**（50／50）。a 集合（`cnn_em≥.5 & softclean≥.2`）兩者同為 89 個、完全相同。
- S3 是差異最大的一組：ConvNeXt-S 從 ImageNet 初始化（只有新分類頭是隨機的），微調軌跡對 GPU 數值路徑敏感，逐模型相關只有約 0.90，但仍比同組「換一個 seed」（0.83）更接近原模型；平均後的 cnn_em 差異小。base、softclean 從已訓練的 M0／M1 初始化，只微調 8 epoch，差異小到 Spearman 0.99999。
- 因此「重訓權重」能重現最終檔的選取（50／50），但 S3 的 cnn_em 排序與原值不是逐位元相同；若要完全重現原分數，只能用原分數檔（`assets/scores/nodes_cnn_s3.parquet`）。
- 逐模型指標（秒數、峰值、held-out AUC、與原分數的 Spearman、fp16 差）：`training/hotspot_classifiers/results/cnn_em/`（`metrics_*.jsonl`、`info_*.json`、`compare_cnn.json`）。

## 4. D 類：F2A_full_s0–s4（補存；不在最終檔的選取鏈上）

F2A 只用於一個探針版本（`sub86b`），最終檔鏈上的 `sub86a` 只用上下文 CNN，所以**最終檔不需要它**。學校機器上只剩分數、沒有權重，這裡補訓 5 個並存下來。流程：`modal_retrain_f2a.py` 加 `f2a/train_r63.py`（原程式逐字複本），參數：`--norm crop --seed s --epochs 20 --per_epoch 40960 --ext_keep ext_keep_F2_full.npy`。

| 檔名 | 與原 seed 的 local_spot Spearman（灰階） | 灰階 top300 重疊 | fp16 重載最大差 |
|---|---|---|---|
| `retrain_f2a_F2A_full_s0.pt` | 0.9326（0.9568） | 230 | 0.0027 |
| `retrain_f2a_F2A_full_s1.pt` | 0.9436（0.9667） | 224 | 0.0037 |
| `retrain_f2a_F2A_full_s2.pt` | 0.9360（0.9567） | 227 | 0.0033 |
| `retrain_f2a_F2A_full_s3.pt` | 0.9552（0.9672） | 213 | 0.0031 |
| `retrain_f2a_F2A_full_s4.pt` | 0.9235（0.9496） | 227 | 0.0028 |

重訓硬體 Modal T4，每個約 1,160–1,190 s（原：學校 RTX 8000-12Q 約 525 s），GPU 峰值 5.25 GB（原 4.30 GB）。5 個 seed 平均（rank 百分位）：Spearman 0.9868，灰階 Spearman 0.9919，灰階 top300 重疊 259、top100 重疊 87。對照：原 seed 0 與 seed 1 的灰階 top300 重疊 222。程式 `training/hotspot_classifiers/results/f2a/compare_f2a.py`。

## 5. 沒做到、做不到、需要知道的事

1. **LLP（`assets/public_dependent/llp_p_phys.parquet`）不能重訓**：它用 51 個 Public 提交的成績擬合，沒有排行榜成績就無法重做；本檔只處理模型權重。
2. C 類的 S3 與 D 類的 F2A 不是逐位元重現，只能保證選取結果相同（sub102b 的 50／50）或在 seed 雜訊內（F2A）。最終檔需要的 base 與 softclean 聚合 cnn_em 與原值幾乎相同（Spearman ≥ 0.9999994）。
3. B 類逐位元相同是在「Modal T4 ＋ torch 2.8.0 ＋ timm 1.0.20」下量到的；換 GPU 或套件版本不保證，C、D、F、G 類就是反例。
4. 重訓沒有使用任何新的 Public 成績，也沒有人工標註；輸入資料與原流程相同。程式讀取 test 的 crop 陣列做推論，沒有檢視影像內容。
5. 入口 (b)（`run_inference.sh`）只重算 B、C（原始分數，只做比對）、A（ctx）、E 類的分數；F、G 類（第二、第三分類器）的分數沒有接進入口 (b)，後處理仍讀 `assets/scores/nodes_*.parquet` 內的原分數。

## 6. 第二、第三個 ConvNeXt-T 熱斑分類器（D、C 各 6 個）與 YOLOv8s 模組偵測器（`weights/hotspot_branch/`）

最終提交檔的 hotspot 選取間接用到兩組 ConvNeXt-T 分類器的逐框分數（成績反推模型的特徵 `clf_D`／`fused_D`／`p_clf_D` 與 `ctx`／`p_ctx`）；比賽期間只存了分數，沒有存權重。這一節是補救：用原設定、原程式、原資料來源重訓 12 個 full 模型並存 fp16 權重，再與原分數比較。權重在 `weights/hotspot_branch/`（13 個 `.pt`，sha256 在同資料夾 `SHA256SUMS`）；程式、資料重建說明與逐模型紀錄在 `training/hotspot_branch/`（`README.md`、`run_pipeline.sh`、`logs/`、`results/`）。

| 類別 | 檔名 | 個數 | 狀態 | 與原分數的差異（6 模型 logit 平均，分偽色／灰階 test 模組） |
|---|---|---|---|---|
| F. 第二分類器 D（128×64 單模組輸入；偽色變體用新擬合色盤） | `retrain_D{h}s{s}_full.pt` | 6（外部熱像資料集的半邊 h∈{0,1} × seed 0、1、2） | **重訓**（非逐位相同） | 偽色 Spearman 0.979、灰階 0.991；前 800 名重疊 762（偽色）／724（灰階）；前 100 名 83／97 |
| G. 第三分類器 C（112×112 三倍邊長鄰居視窗＋模組遮罩，4 通道） | `retrain_C{h}s{s}_full.pt` | 6 | **重訓**（非逐位相同） | 偽色 Spearman 0.969、灰階 0.978；前 800 名重疊 711（偽色）／730（灰階）；前 100 名 82／90 |
| H. YOLOv8s 模組偵測器（Zenodo 16420123 訓練；切外部灰階熱像圖的模組用） | `orig_zenodo_yolov8s_module_det.pt` | 1 | 原始（未重訓；與原檔位元組相同） | 不適用 |

### 6.1 怎麼重訓、哪些和原來不同

- **資料全部重建並逐位核對**：外部 crop、外部熱像資料集的模組表（66,494 列）、`hf_patch`、各 `fmed` 與比賽期間留下的對照檔逐位相同；細節與沒核對到的部分見 `training/hotspot_branch/README.md`「資料重建的核對結果」。其中 Plot_17、18 的原偵測結果檔已不在：用同一個偵測器權重重跑時，灰階化方式（`cvtColor` 而非 `imread(…,0)`）試出來後，模組表的五個欄位與 `hf_patch` 與原檔逐位相同（Plot_16 的 494 張則是框與信心值逐一相同）。
- **不同的地方（可能造成差異）**：
  1. 硬體：原訓練的軟體環境是 torch 2.10.0+cu128、torchvision 0.25.0，跑在本機 GPU 隊列（型號依本機只有一張卡推論為 RTX 5070 Ti，沒有直接記錄）；重訓在 Modal L4（同一 torch 版本，GPU 型號與 cuDNN 路徑不同）。
  2. 官方 train 的變體 1～3 拉伸亂數原本用不可重現的 `hash(fid)`。公開包不含任何官方影像像素，改由官方影像加 `assets/train_seeds.csv` 重建：種子是事後從原小圖用 2^31 暴力搜尋加逐像素比對反推的。1005 張中 981 張（9,907／10,444 列）四個變體與原訓練用的小圖逐位相同；其餘 24 張（537 列）的變體 1～3 與當時訓練用的不同，變體 0 相同。像素相等比例：變體 1 為 0.27、變體 2 為 0.73、變體 3 為 0.74；全部 10,444 列合計的最大差，變體 1 為 166 個灰階，變體 2、3 為 9 個灰階（`training/hotspot_branch/results/train_base_rebuild_check.json`）。本包的 12 個重訓權重是用原小圖訓練的，**沒有用重建版重訓**。變體 1 走新色盤時用 `train_ab.csv` 的 (a,b)（從原小圖還原的近似值）。
  3. `train20.py`／`train21.py` 的訓練迴圈沒有改動，只加了存權重、計時、GPU 峰值記憶體。
  4. 只重訓 full 模型，沒有重跑各折（`train()` 開頭重設 seed，所以略過折不改變 full 模型的分布）。
- **差異怎麼讀**：下表「與原分數差異」是同一標籤（如 D0s0）的新舊 test logit 比較。對照基準（用原檔算，同一半邊不同 seed）：D 偽色 Spearman 0.829／灰階 0.925，C 偽色 0.864／灰階 0.861；重訓與原分數的相關度**高於**這個基準（單模型 D 0.869–0.922／0.941–0.966，C 0.884–0.901／0.875–0.918），但**不是 1**，所以不能說重訓分數＝原分數。集成層級（6 個平均）：D 偽色 0.979／灰階 0.991，C 偽色 0.969／灰階 0.978；對照原兩個半邊各自 3 模型平均互比：D 偽色 0.859／灰階 0.927，C 偽色 0.860／灰階 0.897。
- **fp16 存檔的影響**：重訓權重是 fp16 `state_dict`；用隨包檔（轉回 fp32、3 視角平均、bf16 autocast）重算前 3,000 個 test 模組，與訓練當下 fp32 模型的輸出：最大絕對差 0.067–0.104（logit 標準差 2.0–2.9），Spearman ≥ 0.99995（D0s0、D1s2、C0s0、C1s2 四個，`training/hotspot_branch/results/fp16_reload_check.txt`）。
- **隨包檔的 sha256 與訓練當下的檔不同**：訓練腳本把 `torch.__version__`（`TorchVersion` 物件）寫進 meta，`weights_only=True` 讀不進來；腳本已改為 `str(...)`，12 個權重用同一份 state_dict 重新存檔（逐張量 `torch.equal` 通過），sha256 因此改變。訓練當下的 sha256 記在 `training/hotspot_branch/results/weights_summary.json` 的 `sha256_as_trained`。
- 載入：`torch.load(path, weights_only=True)`，格式 `{"state_dict": fp16, "meta": {...}}`；模型為 `torchvision.models.convnext_tiny(weights=None, stochastic_depth_prob=0.3)`、`classifier[2]=Linear(768,1)`，C 的第一層卷積為 4 通道；推論用 `training/hotspot_branch/infer.py`。

### 6.2 逐檔訓練時間與差異

| 檔名 | 訓練秒數（8 epoch 外部預訓＋微調）／含預測合計 | GPU 峰值（allocated／reserved） | 與原分數差異（test logit：偽色 Spearman／灰階；前 800 名重疊 偽色／灰階） |
|---|---|---|---|
| `retrain_D0s0_full.pt` | 84 s＋4.7 s／199 s | 1.74／2.16 GB | 0.922／0.959；598／638 |
| `retrain_D0s1_full.pt` | 86 s＋5.0 s／202 s | 1.74／2.16 GB | 0.903／0.943；666／588 |
| `retrain_D0s2_full.pt` | 86 s＋4.7 s／200 s | 1.74／2.16 GB | 0.909／0.946；664／647 |
| `retrain_D1s0_full.pt` | 83 s＋4.6 s／197 s | 1.74／2.16 GB | 0.887／0.966；708／662 |
| `retrain_D1s1_full.pt` | 87 s＋4.5 s／201 s | 1.74／2.16 GB | 0.880／0.941；717／577 |
| `retrain_D1s2_full.pt` | 85 s＋4.6 s／201 s | 1.74／2.16 GB | 0.869／0.957；712／650 |
| `retrain_C0s0_full.pt` | 116 s＋7.0 s／299 s | 2.35／2.98 GB | 0.884／0.875；590／615 |
| `retrain_C0s1_full.pt` | 115 s＋7.4 s／293 s | 2.35／2.98 GB | 0.901／0.899；592／658 |
| `retrain_C0s2_full.pt` | 117 s＋7.5 s／297 s | 2.35／2.98 GB | 0.897／0.918；542／641 |
| `retrain_C1s0_full.pt` | 115 s＋7.3 s／293 s | 2.35／2.98 GB | 0.894／0.904；600／647 |
| `retrain_C1s1_full.pt` | 116 s＋7.2 s／294 s | 2.35／2.98 GB | 0.900／0.876；585／623 |
| `retrain_C1s2_full.pt` | 117 s＋7.4 s／298 s | 2.35／2.98 GB | 0.893／0.910；614／671 |

以上皆為 Modal L4（bf16）、torch 2.10.0+cu128；D 的外部訓練集組合 `raptor,suas,ts,hfS{h}`，seed 為檔名的 s 後數字。原訓練時間沒有逐筆紀錄，兩者不可直接比較（機器與範圍不同）。
YOLOv8s 模組偵測器 `orig_zenodo_yolov8s_module_det.pt`：原訓練 Modal T4，60 epoch，累計 457 s；batch 16、imgsz 640、`degrees=90`、上下左右翻轉、seed 0（`training/hotspot_branch/detector/args.yaml`）；驗證 mAP50 0.988、mAP50-95 0.714（`detector/results.csv` 最後一列）。

### 6.3 沒做到的事

- **沒重訓偵測器**：原權重找到，所以只取回。
- **沒跑各折**（只要 full 模型）。
- **沒做的核對**：D 官方 train 變體 1（新色盤）的 patch 本身、`exact=0` 那 24 張影像的變體 1～3（與當時訓練用的小圖不同）、C 的外部視窗與官方 train／外部熱像視窗的像素（只核對 fmed）沒有對照檔。
- **Plot_17、18 偵測結果檔是重跑的**（結果經模組表逐位核對相同，不是同一個檔）。
- 全部資料來自原本就有的 train 影像與外部資料；程式有處理 test 影像（切模組小圖供推論，與原流程相同），沒有人工檢視 test 影像，沒有用任何人工標註，沒有用新的 Public 成績。
