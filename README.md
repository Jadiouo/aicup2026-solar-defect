# AI CUP 2026 太陽能板瑕疵檢測：程式碼與權重

本資料夾是最終提交檔 `sub123_dcaColor12.json` 的完整程式碼、權重與重現步驟。最終提交檔的 sha256 前 16 碼是 `b6cd8eb039aec301`（9,506,429 位元組）。

| 項目 | 數值 |
|---|---|
| Public 總分 | 0.9099601（第 37 名／364 隊；2026/12/04 09:40:46 的最後一次有效提交） |
| Public 明細 | TEXT 1.00000、TIoU 0.87137；crack 0.96934、hotspot 0.70054、solar_panel 0.94423 |
| Private 總分 | 0.8610543（第 37 名；Private 的各項明細平台未提供） |

## 1. 系統概要

輸入是 EO（1920x1080）與 IR（640x512）影像，輸出是每片模組的四邊形（solar_panel）與瑕疵（crack、hotspot）及瑕疵的根因文字。

1. **偵測**：EO、IR 各用 YOLO11 的旋轉框與分割模型找出每片模組（`detection/`）。測試集 IR 有 200 張是偽色調色盤，先還原成灰階再推論（`preprocess/`）。
2. **多邊形**：多個尺度與兩種輸出格式的偵測結果取角點平均，再用影像黑邊遮罩剪裁、貼邊（`postprocess/`）。
3. **crack**：EO crack 偵測器找出裂痕遮罩，單類模組幾何模型找出模組四邊形，把遮罩對到同一片模組，輸出該模組的四邊形（`detection/crack/`、`detection/geometry/`）。
4. **hotspot**：偵測器先給 IR 模組基準標籤；再由多個分類器、跨幀實體、自訓 CNN、nnPU 與 RECT 的排序分數，決定哪些模組改標 hotspot（`training/hotspot_classifiers/`、`ranking/`、`postprocess/`）。
5. **根因文字**：hotspot 與 crack 的 reason 是 5 句固定句，依類別與分群選句（第 8 節）。
6. **幾何後處理**：同影像重複 panel 去除、偽色 IR 外擴 0.12 px、panel 重疊切開（`postprocess/steps/s35`）。

整條後處理鏈共 39 個動作，逐步對照見 `PIPELINE.md`。

## 2. 目錄結構

```
README.md              本檔
PIPELINE.md            後處理鏈的步驟表（腳本、輸出檔、是否用到 Public 分數）
ASSETS.md              隨包的大檔案清單（大小、sha256、來源）
EXTERNAL.md            外部資料集與預訓練模型的來源與授權
TRAINING.md            每個模型的訓練指令彙整
ENVIRONMENT.md         環境、Colab 用法、磁碟與記憶體
requirements.txt       CPU 後處理環境（pin 版本）
requirements-gpu.txt   GPU 訓練與推論環境
run_inference.sh       入口 (b)：從權重重新推論，再串後處理並與正式檔比較
final/
  build_submission.py      入口 (a)：從保存的偵測輸出與分數，一步步重跑後處理，逐步核對 sha256
  build_clean_variant.py   產生「不含逐框／逐單位 Public 修改」的版本（第 7 節）
  compare_with_official.py 兩個提交檔的差異統計
  make_overlay.py          入口 (b) 用：把重新推論的輸出疊到 assets 上
preprocess/            偽色還原、5 折切分、YOLO 格式轉換
detection/             EO／IR 偵測器與 crack 偵測器、EO 幾何模型的訓練與推論
detection/geometry/    EO 單類模組幾何模型與 crack 物件的產生
ranking/               hotspot 排序訊號：跨幀實體、節點與物理特徵、CNN、LLP、nnPU／RECT；infer_scores.py 是入口 (b) 階段 2 的推論腳本
training/hotspot_classifiers/  hotspot 分類器（ConvNeXt、DINOv2 等）的訓練、賽後重訓與核對；second_third_convnext/ 是第二、第三個分類器的比賽期間原始腳本
training/hotspot_branch/   第二、第三個 ConvNeXt-T 分類器與 YOLOv8s 模組偵測器的整理版（資料重建、訓練、推論、與原分數的比較）
postprocess/steps/     後處理鏈的 s01–s35（步驟腳本）
postprocess/lib/       步驟共用的函式庫
common/                提交格式檢查、評分、IR 偽色還原、基準提交檔產生、推論計時（gpu_timing.py）
configs/chain_steps.json  步驟清單與每個輸出的預期 sha256
assets/                隨包的偵測輸出、分數表與參考檔（ASSETS.md）
weights/               權重（130 個 .pt，共約 8.4 GB；下載與核對見 weights/README.md，全部檔案的 sha256 在 weights/SHA256SUMS；各模型的差異量化見 WEIGHTS.md）
  detection/             偵測器 10 個（README.md 有逐檔說明）
  hotspot/               hotspot 分類模型 103 個（README.md 與 SHA256SUMS 有逐檔說明；原始 4、重訓 99）
  hotspot_branch/        第二、第三個 ConvNeXt-T 分類器各 6 個（重訓）與 YOLOv8s 模組偵測器 1 個（原檔），共 13 個
  ranking/               nnPU／RECT 4 個
WEIGHTS.md             權重分類（原始或重訓）、重訓與原分數的差異量化、沒做到的事
LICENSE                AGPL-3.0 全文（本包程式碼的授權；原因見 THIRD_PARTY.md）
THIRD_PARTY.md         第三方程式碼、預訓練權重、外部資料的授權逐項說明
docs/TECHNICAL_NOTES.md  比賽報告的完整技術版（逐平台版本、完整訓練設定、後處理參數、依 Public 決定的物件細帳）；docs/fig/ 是它用到的圖
```

## 3. 環境與安裝

細節見 `ENVIRONMENT.md`。

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt            # CPU 後處理（入口 a）
python -m pip install -r requirements-gpu.txt        # 訓練與重新推論才需要
```

權重（約 8.4 GB）放在 Hugging Face，不在這個版本庫裡；入口 (a) 不需要權重，入口 (b) 需要。在根目錄執行：

```bash
python -m pip install -U huggingface_hub
hf download LexHo/aicup2026-solar-defect-weights --local-dir weights
(cd weights && sha256sum -c SHA256SUMS)              # 每一行應顯示 OK
```

下載頁面：https://huggingface.co/LexHo/aicup2026-solar-defect-weights

## 4. 資料放法

競賽資料集**不隨包**，請自行從競賽平台下載並解壓到套件根目錄下的 `data/`：

```
data/train/{EO,IR}/image/train_XXXX.jpg       官方訓練影像（EO 1920x1080、IR 640x512）
data/train/{EO,IR}/label/train_XXXX.json      官方 labelme 標註（與影像同編號）
data/test/{EO,IR}/image/test_XXX.jpg          官方測試影像（EO、IR 各 696 張）
```

入口 (a) 只需要 `data/test/` 的影像（部分步驟要讀影像像素，例如剪黑區與貼黑邊）與 `data/train/IR/label/`（用來擬合 hotspot 根因句）。外部資料集（只有訓練分類器時用到）放 `data/external/`，來源見 `EXTERNAL.md`。

## 5. 入口 (a)：從保存的偵測輸出重跑整條後處理（CPU，約 10 分鐘）

```bash
python final/build_submission.py
```

做什麼：依 `configs/chain_steps.json` 逐步執行 `postprocess/steps/` 的腳本。每一步只讀 `assets/`（隨包的偵測輸出與分數）與前面步驟自己在 `work/chain/` 產生的檔案；每步結束後比對輸出的 sha256 與預期值，不符就停止。最後把結果存成 `outputs/final_submission.json`，印出 sha256，並說明是否與正式提交檔相同。

預期輸出（尾段）：

```
[s35] 通用幾何規則：同影像重複 panel 去除、偽色 IR 外擴 0.12 px、panel 重疊切開
      19.8s  sub123_dcaColor12: OK b6cd8eb039aec301
最終檔 outputs/final_submission.json  sha256 b6cd8eb039aec3014a14d56993cf4cbd34c47e1c0f1c3d276d677fef771bf92d
與正式提交檔相同
格式檢查：通過
```

常用選項：`--list`（列出步驟）、`--from s28`（從某步續跑）、`--only s35`、`--force`（已存在也重跑）。

已驗證（全新 venv 只裝 `requirements.txt`，從空的 `work/` 一次跑完）：39 個動作的所有輸出 sha256 都與預期值相同，最終檔與正式提交檔逐位元相同；總時間 623 秒，單一子行程峰值記憶體約 1.7 GB（機器：AMD Ryzen 7 7800X3D、30 GB、Ubuntu 24.04、Python 3.12.3）。

### 5.1 從頭產生與依賴隨包檔案的步驟

| 內容 | 做法 |
|---|---|
| 從頭產生（由 `final/build_submission.py` 逐步執行） | 全部 39 個後處理動作：基準提交檔、hotspot 規則與分數門檻、多邊形集成、剪黑區與貼黑邊、crack 物件（EO 模組四邊形由原始預測重建，再與 crack 遮罩配對）、跨幀傳播、LLP／CNN 共識的增刪、幾何規則。中間提交檔不隨包，全部由程式產生。 |
| 依賴隨包的偵測原始輸出（`assets/raw_detections/`） | 各偵測器在測試集上的原始輸出（EO／IR 五組設定、偽色 IR 還原後的偵測、多尺度、crack 遮罩、EO 幾何模型的原始預測）。重新推論見入口 (b)。 |
| 依賴隨包的分數表（`assets/scores/`、`assets/ranking/`） | hotspot 分類器的逐框分數、自訓 CNN、F2A、上下文 CNN 的逐框分數、nnPU／RECT 的逐框分數。第二、第三個 ConvNeXt-T 分類器（成績反推模型的特徵）的比賽期間分數存在 `nodes_phys.parquet`；賽後重訓的權重在 `weights/hotspot_branch/`（與原分數不是逐位相同，`WEIGHTS.md` 第 6 節），整理版訓練程式在 `training/hotspot_branch/`。 |
| 依賴隨包的 Public 相關檔（`assets/public_dependent/`） | 物件名單、群組表、提交歷史矩陣、LLP 的每框機率（第 7 節）。 |
| 依賴隨包的特徵檔（`assets/baseline/`、`assets/derived/`） | 基準提交檔用的 hotspot 幾何特徵與 IR obb 升級名單、跨幀實體共識表、影像特徵。 |
| 隨包但無法由本包重新產生 | `assets/raw_detections/crack_detector_labels/`（696 個檔）：主辦單位提供的 baseline 偵測權重（`best.pt`，PRB-FPN 系，imgsz 1280、conf 0.05）對測試 EO 影像的輸出；該權重不是本隊訓練的，不隨包。它只在中間版本（s10、s11、s12）加過 5 個 crack 物件；s14 之後 crack 整組換成 s13c 由自己的模型產生的 54 個，**最終檔沒有任何 crack 物件來自它**（5 個中 4 個被自己的模型重新抓到、1 個已改回 panel）。 |

## 6. 入口 (b)：從權重重新推論（需要 GPU）

```bash
python -m pip install -r requirements.txt -r requirements-gpu.txt
PYTHON=python bash run_inference.sh          # 階段：detect → score → build（可只跑其中一段：bash run_inference.sh detect|score|build）
```

- 階段 1（`detect`）：重新推論偵測器（EO／IR 模組偵測、偽色 IR 還原、多尺度、crack、EO 幾何模型）-> `work/infer/raw/`。
- 階段 2（`score`）：重新推論 hotspot 的排序分數 -> `work/infer/scores/`、`work/infer/ranking/`（與 `assets/scores/`、`assets/ranking/` 同結構）。腳本 `ranking/infer_scores.py`，內容見下。
- 階段 3（`build`）：`final/make_overlay.py` 把階段 1、2 的輸出疊到 `assets/` 上（不改動原檔），在疊加檢視內跑同一條後處理鏈（`final/build_submission.py --no-verify --skip-asserts`）。
- 階段 4：`final/compare_with_official.py` 輸出與正式提交檔的差異統計（物件數、IoU≥0.5 配對率、IoU 分位數、reason 相同率）-> `work/infer/compare_with_official.json`。
- 環境變數：`PYTHON`（直譯器）、`TIMING`（階段 1 的計時 JSON，預設 `work/infer/timing.json`）、`TIMING_SCORES`（階段 2 的計時 JSON，預設 `work/infer/timing_scores.json`）、`LIMIT=N`（冒煙測試，只推論前 N 張／N 個 crop；輸出與完整跑不同，不要拿去串後處理）。每個模型的推論秒數與 GPU 峰值記憶體由 `common/gpu_timing.py` 累加寫進計時 JSON。

### 6.1 階段 2 做的事（`ranking/infer_scores.py --family cls7|ctx|cnnem|fuse|all`）

| 家族 | 權重 | 輸入 crop | 輸出 |
|---|---|---|---|
| `cls7` | `weights/hotspot/retrain_cls_{b,c,d,cnx112,dino,dinob,vits}_s{0,1}.pt`（14 個） | 由 `work/chain/sub03_hs_C.json` 的 IR 物件切 112×112 灰階 crop（偽色先還原） | `hotspot_ensemble_scores.csv`（七成員 rank 平均）、`hotspot_score_rankavg.csv`（b、c） |
| `ctx` | `weights/hotspot/orig_ctx_i_s{0,1}.pt` | `ranking/cnn/build_ctx_pack.py` 的 4 通道包 | `context_cnn/ctx_i_s{0,1}/test_scores.parquet` |
| `cnnem` | `weights/hotspot/retrain_cnnem_*.pt`（80 個：base 20、softclean 30、S3 30） | `ranking/cnn/build_crop_pack.py` 的 crop／整圖包 | `work/infer/scores_raw/cnnem_raw/*.npy`（原始逐節點分數）；只與 assets 比對（`ranking/compare_cnnem_raw.py`），**不**取代 assets 內的 `nodes_cnn*.parquet` |
| `fuse` | `weights/ranking/{nnpu_PU15,rect_RECT}_s{0,1}.pt` | crop 包與 `ranking/fuse/build_rect_pack.py` 的攤平包 | `fuse_member_scores/{PU15,RECT}_s{0,1}/test_scores.parquet` |

crop 一律用**正式**的多邊形（`sub03_hs_C`、`sub48_best`，由入口 (a) 的 s02、s12 產生，約 4 分鐘 CPU）切，不用階段 1 重新推論的偵測，這樣每列的順序才和 `assets/scores/` 一致。**階段 2 仍然只能讀 assets 的部分**：(1) 依 Public 提交擬合每框機率的 LLP 模型（`ranking/llp/`）與 Public 判讀名單（`assets/public_dependent/`）；(2) 第二、第三個 ConvNeXt-T 分類器（`clf_D`、`fused_D`、`ctx` 等，原分數在 `nodes_cnn.parquet`／`nodes_phys.parquet` 內；重訓權重在 `weights/hotspot_branch/`，但入口 (b) 沒有接上它們，不重算這些分數）；(3) `nodes_cnn*.parquet` 的衍生欄（cmb、r_em 等）與 cnn_em 的聚合結果。

### 6.2 實測（2026-12-11，本機）

- 硬體與環境：NVIDIA GeForce RTX 5070 Ti（16 GB，Blackwell）、AMD Ryzen 7 7800X3D、30 GB RAM；Python 3.12、**torch 2.11.0+cu128**（`requirements-gpu.txt` 寫的 2.14.1 沒有用；要在 Blackwell 上跑需要 cu128 以上的 wheel）、torchvision 0.26.0、ultralytics 8.4.175、timm 1.0.30、opencv 5.1.0（ultralytics 另外裝進來的 opencv-python，與 `requirements.txt` 的 headless 5.0.0.93 並存）、scikit-image 0.26.0。Colab T4 的冒煙測試見 `ENVIRONMENT.md` 第 2 節。
- 精度與批次：偵測器 `--half`（FP16）、batch 8；七成員與 cnn_em 等分類器用 `torch.autocast` fp16，batch 512（DINOv2／ViT 為 256）。偽色 IR 還原後的 200 張（`raw_IR_*_norm.json`）在 CPU fp32 推論。
- 時間欄是整段推論（含該模型第一批的載入與 cuDNN 暖機）的 wall time，不含偽色還原暫存（696 張 IR 約 20.5 秒，CPU）與 crop 包建置。

**階段 1：偵測（每列 696 張測試影像，或標明的 200 張）**

| 步驟（輸出檔） | 影像 | 裝置 | imgsz | 總秒數 | 每張秒 | GPU 峰值 allocated／reserved（MB） |
|---|---|---|---|---|---|---|
| `raw_test_EO_obb.json`（EO_obb_1280） | 696 | GPU fp16 | 1280 | 14.1 | 0.0202 | 807／1392 |
| `raw_test_EO_seg.json`（EO_seg_1280） | 696 | GPU fp16 | 1280 | 77.3 | 0.1111 | 3425／4354 |
| `raw_test_IR_obb.json`（IR_obb_960） | 696 | GPU fp16 | 960 | 9.0 | 0.0129 | 646／1114 |
| `raw_test_IR_seg.json`（IR_seg_960） | 696 | GPU fp16 | 960 | 12.3 | 0.0177 | 1258／1856 |
| `raw_IR_seg_norm.json`（IR_seg_960_restored，僅偽色 200 張） | 200 | CPU fp32 | 960 | 96.5 | 0.4827 | – |
| `raw_IR_obb_norm.json`（IR_obb_960_restored，僅偽色 200 張） | 200 | CPU fp32 | 960 | 69.4 | 0.3468 | – |
| `test_EO_obb_1280.json`（EO_obb_1280） | 696 | GPU fp16 | 1280 | 13.5 | 0.0194 | 807／1392 |
| `test_EO_seg_1280.json`（EO_seg_1280，含輪廓） | 696 | GPU fp16 | 1280 | 194.3 | 0.2792 | 3425／4354 |
| `test_EO_seg_1536.json`（EO_seg_1536，含輪廓） | 696 | GPU fp16 | 1536 | 199.8 | 0.2871 | 3646／5112 |
| `test_IR_obb_640.json`（IR_obb_640_restored） | 696 | GPU fp16 | 640 | 5.1 | 0.0073 | 328／596 |
| `test_IR_seg_640.json`（IR_seg_640_restored，含輪廓） | 696 | GPU fp16 | 640 | 27.7 | 0.0397 | 724／1022 |
| `test_IR_obb_960.json`（IR_obb_960_restored） | 696 | GPU fp16 | 960 | 7.3 | 0.0105 | 646／1114 |
| `test_IR_seg_960.json`（IR_seg_960_restored，含輪廓） | 696 | GPU fp16 | 960 | 30.0 | 0.0430 | 1265／1856 |
| `test_IR_obb_1280.json`（IR_obb_1280_restored） | 696 | GPU fp16 | 1280 | 10.2 | 0.0146 | 1092／1898 |
| `test_IR_seg_1280.json`（IR_seg_1280_restored，含輪廓） | 696 | GPU fp16 | 1280 | 34.2 | 0.0491 | 2041／3200 |
| `raw_test_EO_seg.json`（EO_seg_1280，polygon_average（conf 0.05）） | 696 | GPU fp16 | 1280 | 78.2 | 0.1124 | 3454／4720 |
| `raw_test_IR_obb.json`（IR_obb_960_restored，polygon_average（conf 0.05）） | 696 | GPU fp16 | 960 | 7.1 | 0.0102 | 646／1114 |
| `eo_crack_seg`（crack_1280） | 696 | GPU fp16 | 1280 | 53.2 | 0.0765 | 3288／4794 |
| `eo_geometry_seg`（geometry_1920） | 696 | GPU fp16 | 1920 | 61.0 | 0.0877 | 3597／5534 |

階段 1 合計：GPU 推論 834 秒（17 次）、CPU 推論 166 秒（2 次）；整個 `bash run_inference.sh detect` 約 20 分鐘（含載入模型與偽色還原暫存）。

**階段 2：hotspot 分數（對 27,536 個模組 crop；表中「影像」欄是 crop 數）**

| 模型 | crop 數 | batch | 輸入 | 總秒數 | 每 crop 秒 | GPU 峰值 allocated／reserved（MB） |
|---|---|---|---|---|---|---|
| retrain_cls_b_s0.pt | 27536 | 512 | 112 | 9.8 | 0.00040 | 1228／1944 |
| retrain_cls_b_s1.pt | 27536 | 512 | 112 | 2.6 | 0.00010 | 1228／1950 |
| retrain_cls_c_s0.pt | 27536 | 512 | 112 | 2.6 | 0.00010 | 1228／1950 |
| retrain_cls_c_s1.pt | 27536 | 512 | 112 | 2.6 | 0.00010 | 1228／1950 |
| retrain_cls_d_s0.pt | 27536 | 512 | 112 | 2.6 | 0.00010 | 1228／1950 |
| retrain_cls_d_s1.pt | 27536 | 512 | 112 | 2.6 | 0.00010 | 1228／1950 |
| retrain_cls_cnx112_s0.pt | 27536 | 256 | 112 | 7.2 | 0.00030 | 674／1056 |
| retrain_cls_cnx112_s1.pt | 27536 | 256 | 112 | 2.5 | 0.00010 | 674／1056 |
| retrain_cls_dino_s0.pt | 27536 | 256 | 154 | 3.8 | 0.00010 | 575／818 |
| retrain_cls_dino_s1.pt | 27536 | 256 | 154 | 3.8 | 0.00010 | 575／818 |
| retrain_cls_dinob_s0.pt | 27536 | 256 | 154 | 10.4 | 0.00040 | 1313／1620 |
| retrain_cls_dinob_s1.pt | 27536 | 256 | 154 | 10.4 | 0.00040 | 1313／1620 |
| retrain_cls_vits_s0.pt | 27536 | 256 | 160 | 2.9 | 0.00010 | 517／596 |
| retrain_cls_vits_s1.pt | 27536 | 256 | 160 | 2.9 | 0.00010 | 517／596 |
| orig_ctx_i_s0.pt | 27536 | 512 | 128 | 9.1 | 0.00030 | 1602／2492 |
| orig_ctx_i_s1.pt | 27536 | 512 | 128 | 3.3 | 0.00010 | 1602／2492 |
| nnpu_PU15_s0.pt | 27536 | 512 | 128 | 3.2 | 0.00010 | 1564／2258 |
| nnpu_PU15_s1.pt | 27536 | 512 | 128 | 3.2 | 0.00010 | 1564／2258 |
| rect_RECT_s0.pt | 27536 | 512 | 128 | 3.7 | 0.00010 | 1564／2258 |
| rect_RECT_s1.pt | 27536 | 512 | 128 | 3.2 | 0.00010 | 1564／2258 |
| cnn_em S3（30 個，合計） | 27536 | 512 | 128 | 152.9 | 0.00019 | 1646／2340 |
| cnn_em base_crop_m0（10 個，合計） | 27536 | 512 | 128 | 31.8 | 0.00012 | 1564／2258 |
| cnn_em base_img_m1（10 個，合計） | 27536 | 512 | 128 | 31.7 | 0.00012 | 1564／2258 |
| cnn_em softclean_crop_m0（15 個，合計） | 27536 | 512 | 128 | 47.6 | 0.00012 | 1564／2258 |
| cnn_em softclean_img_m1（15 個，合計） | 27536 | 512 | 128 | 47.6 | 0.00012 | 1564／2258 |

階段 2 合計：模型推論 404 秒（100 個模型）；crop 包建置（CPU）約 100 秒；七成員的 112×112 crop 建置約 27 秒；整個階段（含載入權重）約 9 分鐘。第一個模型包含 CUDA／cuDNN 暖機，所以比同組其他 seed 慢。

### 6.3 與正式提交檔的差異（`final/compare_with_official.py`）

正式檔 `sub123_dcaColor12.json`（sha256 前 16 碼 `b6cd8eb039aec301`）。三種組合都跑完整條 39 步，格式檢查通過（1392／1392 張、約 6.4 萬個物件），**沒有任何一組與正式檔逐位元相同**：

| 組合 | 最終檔 sha256 前 16 碼 | panel／hotspot／crack 數（正式：62880／1462／54） | 物件數不同的影像 | panel 配對（IoU≥0.5）／平均 IoU／IoU 分位數 1%、5% | hotspot 配對／平均 IoU | crack |
|---|---|---|---|---|---|---|
| A：重新推論的偵測 + assets 的分數 | `93cc31d2bff56156` | 62879／1462／54 | 5 | 62870／62880；0.99926；0.9876、0.9961；IoU<0.9 的有 33 個 | 1454／1462；0.99971 | 54／54，IoU 全為 1 |
| B：正式偵測（assets）+ 重新推論的分數 | `9e7153ac68b2dd9f` | 62878／1464／54 | 0 | 62876／62880；0.99999；1.0、1.0 | 1460／1462；0.99998 | 54／54，IoU 全為 1 |
| C：兩者都重新推論 | `bba6f8a2d5e46c46` | 62877／1464／54 | 5 | 62866／62880；0.99926；0.9876、0.9961 | 1452／1462；0.9997 | 54／54，IoU 全為 1 |

- **hotspot 句子（reason）相同率 1.0、crack 完全相同**（三組皆然）；差異只在 panel／hotspot 的標籤與少數多邊形。
- 重新推論的偵測與 assets 的原始偵測相比（`final/compare_with_official.py` 之前的原始 JSON，696 張，`detection` 各檔）：GPU 推論的 15 個檔（baseline 4、multiscale 9、polygon_average 2），物件總數相差 0–3 個（例如 baseline EO obb 37705 對 37707、multiscale IR seg 640 為 28388 對 28385），配對後平均 IoU 0.9979–0.9997，IoU≥0.99 的比例 97.6%–99.3%，分數最大差 0.003–0.64（seg 的分數差較大）；**CPU fp32 重推的 2 個偽色檔（200 張）與 assets 逐位元相同**（IoU 全 1、分數差 0）。crack 與 EO 幾何模型的原始輸出格式不同，沒有做原始層級的比較，只能從最終檔看（crack 54／54 完全相同）。
- 重新推論的分數與 assets 相比：七成員集成 Spearman 0.99993、top909 重疊 908／909；b、c 的 rank 平均 top909 重疊 907／909；上下文 CNN 的 local_spot 最大差 0.025／0.052；nnPU／RECT 的 local_spot 最大差 0.014–0.042、Spearman ≥ 0.99998；cnn_em 的 base 與 softclean 組 Spearman 1.0（最大差 ≤ 0.035），S3 組（ConvNeXt-S 重訓）逐節點 Spearman 0.970／0.976、cnn_em 聚合後 top1000 重疊 945（見 `ranking/compare_cnnem_raw.py`）。
- B 組（偵測用 assets、只換分數）與正式檔的標籤差：同序號標籤不同的物件共 6 個（正式檔是 hotspot、重算後是 panel 的 2 個；正式檔是 panel、重算後是 hotspot 的 4 個），分布在 6 張影像。事實：s03b（rankavg top909）的 hotspot 數相同（1017），s06（偽色群 A）的結果是 1724 對正式的 1720；推論：差異來自分數重算後排名邊界上的幾個框。
- 差異來源（推論，沒有逐項隔離）：CPU fp32 的偽色檔與 assets 相同，表示 torch、ultralytics、opencv 版本不同本身沒有改變輸出（入口 (a) 的鏈在這個環境跑到 s12，13 個步驟輸出的 sha256 全部吻合）；GPU 推論的差異來自 FP16 與不同 GPU（RTX 5070 Ti，原始是 Kaggle／Modal／學校機器的 T4、L4、RTX 8000）的數值路徑，兩者無法分開。**沒有為了讓結果相符而調整任何程式或門檻。**
- 階段 3（疊加後的整條後處理鏈，CPU）：A 組 605 秒、C 組 660 秒，單一子行程峰值記憶體約 1.7 GB；格式檢查通過。
- 後處理中的 assert（框數、依 Public 名單寫死的序號）在重新推論後會失敗：A、B 兩組不加 `--skip-asserts` 都停在 s11（`s11_keep_top5_crack.py` 要求 crack＝49、hotspot＝1497）；B 組在這一步的輸入 `sub33_crack_base` 的 hotspot 為 1502（正式鏈 1497），A 組沒有記錄是哪個條件不成立。`run_inference.sh` 因此用 `--skip-asserts`（各步驟以 `python -O` 執行）讓流程跑完；之後的 assert 沒有逐一列舉，被略過的檢查包含物件序號是否仍對到同一個框，所以輸出只適合做差異統計，不是正式提交檔。計時 JSON、比較 JSON 與各階段日誌是在本機的實測紀錄，未隨包；上表與統計數字由它們整理而來。

## 7. Public 分數的依賴

以下只列事實：哪些步驟的參數或物件名單是依 Public 排行榜分數決定的，各影響多少物件。

**逐框或逐單位依 Public 讀值修改的物件：共 276 個**（其中 256 個在推論為 Public 的影像內，20 個在外；20 個是 R 整片改回 panel 時一併改動的）

| 代號 | 步驟 | 內容 | 物件數 |
|---|---|---|---|
| R | s28 | 九個判假實體的 hotspot 改回 panel | 99 |
| H1 | s28 | 偽色影像內「cell_z 低」的框加 hotspot 分身 | 86 |
| S | s29 | 一組 hotspot 改回 panel | 29 |
| T | s31 | 三組 hotspot 改回 panel | 32 |
| H2 | s34 | FUSE 排序前 30 個框加 hotspot 分身 | 30 |

名單與群組表：`assets/public_dependent/groups/`、`hot_boxes_edge.csv`、`hotspot_twins_fuse30.json`。

**用 Public 成績擬合的模型與批次增刪（保留在最終檔內）**

| 內容 | 步驟 | 影響 |
|---|---|---|
| LLP：以 51 個同 polygon 的歷史提交與其 hotspot 分項分數，擬合每個框是真 hotspot 的機率 | s22、s23 與後續批次、自訓 CNN 的軟標籤 | 每框機率 `assets/public_dependent/llp_p_phys.parquet`；歷史提交矩陣 `submission_history_matrix.npy` |
| 偽色圖內排名 ≥5 的 540 個 hotspot 刪除（由 Public 擬合的每框機率決定名單） | s12 | 540 個 |
| 灰階非原始 108 個的 223 個 hotspot 改回 panel（由 Public 群組讀值決定） | s09、s12 | 223 個 |
| 偽色群 A 加 703 個、刪稀疏灰階 100 個、刪偽色最低 100 個、恢復 45 個等批次 | s06、s23、s24、s25、s26 | 各步驟數量見 `PIPELINE.md` |
| 其餘批次：909 個與每圖 4 個的上限、傳播數量、crack 取信心前 5 名與信心門檻 0.7 | s03、s11、s13c、s17 | 見各步驟 |

**以 Public 成績選定的參數**：偽色 IR 外擴 0.12 px（s35）、貼黑邊步長 0.85／0.5／0.25（s33）、EO 貼邊保護門檻 IoU 0.90（s30b）。

**拿掉逐框修改的版本**

```bash
python final/build_submission.py          # 先跑完整條鏈（需要 work/chain/ 內的中間檔）
python final/build_clean_variant.py       # 產生 work/chain/sub123_clean.json
```

這個版本只拿掉上表 276 個逐框／逐單位的修改（把 160 個改回 panel 的物件還原成 hotspot、刪掉 116 個分身），再套同樣的幾何規則；**以 Public 成績擬合的批次增刪（LLP、540 名單、223、各批次）仍保留**。輸出 sha256 前 16 碼 `e15c21d767ccf201`（9,502,752 位元組，已在全新環境重現）；它的 Public 分數是 0.8841064。

## 8. 根因文字

最終檔內的 reason 只有 5 句固定句，沒有逐張影像生成的文字，也沒有使用 LLM／VLM：

| 類別 | 句子 | 物件數 |
|---|---|---|
| hotspot（B 句） | 研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。 | 1,225 |
| hotspot（A 句） | 推測模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。 | 211 |
| hotspot（D 句） | 推測旁路二極體導通或電池串工作異常。 | 20 |
| hotspot（其他） | 電池片局部溫度異常，研判裂紋損害導電路徑，使電阻上升而發熱。 | 6 |
| crack | 模組面板局部破裂，損傷位於表面。 | 54 |

選句規則：基準提交檔的 hotspot（s01、s02）依 7 個幾何特徵以邏輯迴歸預測 4 個語意群，送該群的中心句（`common/reason_l1.py`，句子來自訓練標註的根因文字）；之後新增的偽色 hotspot 一律用 B 句，灰階新增（s13、s15）用 A 句；非 B 句的 237 個物件在後續步驟中保持原句（各步驟的 manifest 記錄 `nonB_hotspot` 為 237）。crack 在 s16 之後固定用上表的一句。文字分數的 Public 結果為 1.00000。

## 9. 從訓練到產生提交檔的完整指令

這一節把「環境 → 資料 → 前處理 → 偵測器 → 分類器 → 推論 → 後處理 → 提交檔」排成一條線。每一步標明指令（或指向細節所在的節）、預期輸出、硬體與時間，以及**這一步在本包是否實測過**。時間欄抄自最終報告的訓練時間表（比賽期間與賽後重訓的紀錄）；沒有紀錄的標「未留紀錄」。所有指令以套件根目錄為工作目錄。

**先說結論**：這條線上只有「步驟 9（入口 a）」與「步驟 8（入口 b）」的各階段是在包內實測過；訓練步驟（3–7）的程式都是比賽期間用的程式，賽後只對分類器（步驟 5）重新訓練並核對；偵測器（步驟 3、4）的訓練沒有在包內重跑。**整條線沒有連續跑過一次**，原因與限制列在步驟表下方。

| 步驟 | 指令（或細節所在） | 預期輸出 | 硬體與時間 | 本包是否實測 |
|---|---|---|---|---|
| 1. 環境 | `python3.12 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt`；訓練與推論再加 `-r requirements-gpu.txt`（第 3 節、`ENVIRONMENT.md`） | 可 `import` 的環境 | 約數分鐘 | `requirements.txt`：實測（全新 venv 跑完入口 a）。`requirements-gpu.txt`：實際用過的 torch 是 2.11.0+cu128，與檔內 pin 的版本不同，pin 版本本身沒有照裝過 |
| 2. 資料與前處理 | 官方資料放 `data/`（第 4 節）；`python preprocess/make_folds.py --data-root data --out-dir data/splits`；`python preprocess/make_yolo_dataset.py --data-root data --folds-csv preprocess/reference/folds_used_for_submission.csv --out-dir data/yolo --verify` | `data/splits/folds.csv`、`data/yolo/`（EO／IR 的 YOLO 格式資料集） | CPU，數分鐘 | 兩支都實測過，切分結果與比賽用的相同。外部資料集（`data/external/`）要自行下載，來源見 `EXTERNAL.md` |
| 3. EO／IR 偵測器 | `python detection/train_yolo.py --modality EO\|IR --task obb\|seg --fold 4 [--imgsz …]`（共 8 個權重，見 `TRAINING.md` 第 2 節、`detection/README.md`） | `weights/detection/` 內的 8 個偵測器（`eo_panel_obb_1280.pt` 等） | 比賽期間：EO 與 IR 的 YOLO11m 在 Kaggle T4×2 上共約 5.6 小時牆鐘；IR 640／1280 在 Modal L4 約 1,044／6,940／419／4,253 秒（逐項見 `detection/README.md`） | **未重跑**（權重為比賽期間的原檔） |
| 4. crack 與 EO 幾何模型 | `python detection/crack/train_crack.py --data-root data --work-dir work/crack_ds --out-dir runs/crack --copy-to weights/detection/eo_crack_seg.pt`；`python detection/geometry/make_geo_dataset.py …` 接 `python detection/geometry/train_geometry.py …`（`detection/geometry/README.md`） | `eo_crack_seg.pt`、`eo_geometry_seg.pt` | crack：Modal L40S 約 0.42 小時；EO 幾何：本機 RTX 5070 Ti 約 3,690 秒 | **未重跑**（`make_geo_dataset.py`、`train_geometry.py` 沒有在包內跑過） |
| 5. hotspot 分類器（七個成員 b、c、d、cnx112、dino、dinob、vits） | `modal run training/hotspot_classifiers/modal_retrain_cls.py --names b,c,d,cnx112,dino,dinob,vits`；輸入資料的建法見 `training/hotspot_classifiers/README.md` 第 2 節 | 14 個 `retrain_cls_*.pt`，test logits 與原檔逐位元相同（`WEIGHTS.md` 第 2 節） | Modal T4，每個 seed 約 121–431 秒（逐項見 `WEIGHTS.md`） | 賽後重訓實測；但輸入的 crop 資料檔是比賽期間產生的，不是由本包的 `build_crops.py` 重建，兩者是否位元相同未驗證 |
| 6. 自訓 CNN、上下文 CNN、F2A、nnPU／RECT | 指令在 `TRAINING.md` 第 4 節與 `ranking/README.md` 第 3 節（`ranking/cnn/train_t4.py`、`selftrain.py`、`train_ctx.py`、`train_f2a.py`、`ranking/fuse/train_nnpu.py`、`train_rect.py`）；Modal 版：`modal_retrain_cnn.py --groups base,softclean,S3`、`modal_retrain_f2a.py` | `retrain_cnnem_*.pt` 80 個、`retrain_f2a_*.pt` 5 個；`orig_M0/M1/ctx_i_*.pt`、`weights/ranking/` 的 4 個為原檔 | 自訓 CNN 120 個共約 4.78 小時（學校 RTX 8000）；上下文 CNN 每個約 945 秒；nnPU／RECT 每個約 293–299 秒（本機 RTX 5070 Ti）；Modal T4 重訓：每個 cnn_em 約 50–84 秒 | 賽後重訓與核對實測（`WEIGHTS.md` 第 1、3、4 節）；`softclean` 需要 `p_clean48.npy`，那一步用 Public 成績擬合，沒有成績就不能重做 |
| 7. 第二、第三個 ConvNeXt-T 分類器（D、C）與 YOLOv8s 模組偵測器 | `training/hotspot_branch/run_pipeline.sh`（設 `DATA`、`EXT`、`WORK`、`WEIGHTS` 環境變數；細節見該資料夾 `README.md`） | `weights/hotspot_branch/` 的 12 個重訓權重（與原分數不是逐位相同，`WEIGHTS.md` 第 6 節）；偵測器是原檔，未重訓 | D 約 200 秒、C 約 295 秒（Modal L4，每個）；偵測器原訓練 457 秒（Modal T4） | 賽後重訓實測（資料重建與核對結果見 `training/hotspot_branch/README.md`）；`run_pipeline.sh` 的資料準備段沒有包成一次連續執行 |
| 8. 推論（入口 b） | `PYTHON=python bash run_inference.sh [detect\|score\|build]`（第 6 節）。只靠權重推論、不重訓的指令集中在這一步 | `work/infer/raw/`、`work/infer/scores/`、`work/infer/compare_with_official.json` | 本機 RTX 5070 Ti：階段 1 與階段 2 的耗時見第 6.2、6.3 節；階段 2 合計約 9 分鐘 | `detect` 與 `build` 兩段整段實測；`score` 的各家族各自完整實測，但 shell 接線沒有整段連續跑過。第二、第三個分類器的分數**沒有**接進這一步（仍讀 `assets/`），LLP 也一樣 |
| 9. 後處理與提交檔（入口 a） | `python final/build_submission.py` | `outputs/final_submission.json`，sha256 前 16 碼 `b6cd8eb039aec301`（Public 0.9099601；Private 0.8610543） | CPU，約 10 分鐘（實測 623 秒），單一子行程峰值約 1.7 GB | **實測**（全新 venv、空的 `work/`，39 個步驟的 sha256 全部相符，最終檔與正式提交檔逐位元相同） |

### 為什麼整條線沒有連續跑過

1. **原分數與重訓權重不是同一份**：後處理鏈（步驟 9）讀 `assets/` 內比賽期間保存的分數；步驟 5–7 的重訓權重產生的分數與原分數只有 14 個 B 類逐位元相同（`WEIGHTS.md`）。用重訓分數重跑後處理，結果會與正式提交檔不同，這是已知且預期的差異，不是錯誤。
2. **LLP 與一批物件名單依賴 Public 成績**（第 7 節）：沒有排行榜成績就不能重做，隨包的是結果檔。
3. **偵測器的訓練沒有在包內重跑**：訓練本身（步驟 3、4）的程式與指令是完整的，但沒有重新執行；`requirements-gpu.txt` 也沒有照 pin 的版本裝過。
4. **訓練平台各異**：比賽期間在 Kaggle、Modal、學校機器與本機 GPU 分段進行；賽後重訓在 Modal。沒有把它們串成單一腳本。各訓練入口已在 Colab T4 以最小設定（1 epoch 或少數步數）跑通，見 `ENVIRONMENT.md` 第 2 節。

### 只用權重做推論（不訓練）

只想用隨包權重推論並串到提交檔：步驟 1 → 把官方資料放進 `data/`（步驟 2 的資料放法）→ 步驟 8 → 步驟 9（或直接步驟 9）。權重的下載與核對見 `weights/README.md`。

### 程式註解中的編號

程式註解中偶爾出現的 `r92`、`r122` 之類編號，是比賽期間的實驗編號；本包不附實驗紀錄，這些編號只是註解，不影響執行。

## 10. 尚未完成或未驗證的項目（TODO）

- 入口 (b) 已在本機 RTX 5070 Ti 上實測（第 6.2、6.3 節）。尚未做到的：(1) 在 Colab T4 上只做了冒煙測試（`LIMIT=8` 偵測、各分數家族 64 張），沒有整段跑完 `score` 與 `build`；(2) `bash run_inference.sh score` 的 shell 接線沒有從頭到尾整段跑過一次（crop 包建置與 `ranking/infer_scores.py --family all` 各用相同參數分別完整跑過，`detect` 與 `build` 兩段是整段跑的）；(3) cnn_em 的 80 個權重只重算原始分數，沒有重建 `nodes_cnn*.parquet`；(4) LLP 與第二、第三分類器仍然只能讀 assets（6.1 節）。
- 比賽期間只保存了部分模型的權重；其餘在賽後用原程式、原設定重訓並補存（`weights/hotspot/` 的 99 個、`weights/hotspot_branch/` 的 12 個，共 111 個重訓權重）。其中只有 14 個 B 類（七個分類器）的 test 分數與原檔逐位元相同；其餘與原分數的差異見 `WEIGHTS.md`。**後處理鏈讀的仍是原分數（`assets/`），不是重訓權重的分數**；LLP 需要 Public 成績，不能重訓。
- 公開前把程式內的預設路徑改成包內相對路徑或環境變數（訓練迴圈、超參數與門檻沒有改）。改完後只有入口 (a) 重新執行過；`training/hotspot_classifiers/` 的 `modal_retrain_*.py`、`compare_*.py`、`verify_original_weights.py` 與 `training/hotspot_branch/prep22.py` 只做過語法與未定義變數檢查，沒有再實際執行。其中 `compare_*.py` 需要比賽期間的原始輸出，包內沒有附。
- 訓練耗時未留紀錄的項目，在各 README 標「TODO：未留紀錄」；賽後重訓的耗時有記（`WEIGHTS.md`）。
- 全部 `sub123` 產生鏈（偵測器訓練 → 分類器訓練 → 推論 → 後處理）**沒有連續整段跑過**；第 9 節的步驟表逐項標明哪些實測過、哪些沒有。
- 所有 `.pkl` 檔（`assets/baseline/hotspot_geometry_feats.pkl`）是 Python pickle，載入前請確認來源；本包的檔案由本隊產生。
- 硬體與時間：入口 (a) 已實測（第 5 節）；訓練與推論的時間見 `TRAINING.md` 與各資料夾 README，沒有紀錄的標 TODO。
