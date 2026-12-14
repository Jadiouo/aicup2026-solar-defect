# 環境說明

## 1. 已實測的環境

| 項目 | CPU 後處理（入口 a） | GPU 訓練與推論 |
|---|---|---|
| 作業系統 | Ubuntu 24.04.5 LTS（x86_64） | 偵測器：Kaggle（T4 x2）、Modal（L4、L40S）、本機 RTX 5070 Ti；其餘分類器：Modal T4、學校機器 RTX 8000（逐模型平台見各 README） |
| CPU／記憶體 | AMD Ryzen 7 7800X3D（8 核 16 緒）、30 GB；本包單一步驟峰值記憶體約 1.7 GB | 依平台 |
| GPU | 不需要（`CUDA_VISIBLE_DEVICES` 設為空） | 見上；提交所用權重的訓練 GPU 與時間見 `detection/README.md`、`ranking/README.md`、`training/hotspot_classifiers/README.md` |
| Python | 3.12.3 | 3.12（偵測器）；Modal 上的分類器容器見 `training/hotspot_classifiers/README.md` |
| 套件 | `requirements.txt`（numpy 2.5.4、pandas 3.0.6、pyarrow 26.0.0、scipy 1.18.1、scikit-learn 1.9.1、shapely 2.2.0、opencv-python-headless 5.0.0.93） | `requirements-gpu.txt`（torch、timm、ultralytics 8.4.175 等） |

- 入口 (b) 的實測環境（2026-12-11）：本機 RTX 5070 Ti（16 GB）、torch 2.11.0+cu128、torchvision 0.26.0、ultralytics 8.4.175、timm 1.0.30；`requirements-gpu.txt` 寫的 torch 2.14.1 沒有用到。偵測器峰值 GPU reserved 最高 5.5 GB（EO 幾何模型 1920），分類器最高 2.5 GB；時間與記憶體見 `README.md` 第 6.2 節。T4 的冒煙測試見第 2 節。
- 入口 (a) 的驗證環境：全新 venv，只安裝 `requirements.txt`，安裝約 15 秒（有網路、pip 快取熱）。
- Ultralytics 版本：EO／IR 模組偵測器用 8.4.175 訓練與推論；crack 偵測器與 EO 幾何模型是 8.4.197 訓練的（權重內嵌的 `train_args` 可查）。兩版預設超參數是否完全相同：未驗證。
- 分類器（ConvNeXt、DINOv2 等）在 Modal 上用 torch 2.8.0、timm 1.0.20 訓練；`requirements-gpu.txt` 的 torch 2.14.1、timm 1.0.30 是後來 CPU 端核對分數用的版本。同一份權重在兩組版本下的分數是否逐位元相同：未驗證（`training/hotspot_classifiers/` 內有 FP32 核對腳本與結果，見該資料夾 README）。
- 本包所有腳本的工作目錄都是套件根目錄（含 `README.md` 的那一層）；`data/` 放競賽資料集，`work/` 與 `outputs/` 是程式產生的，可整個刪掉重來。

## 2. 在 Google Colab 執行

已在 Google Colab 實測（2026-12-14；Tesla T4 15 GB、2 vCPU、12 GB RAM、Colab 預設 Python 3.13.18，直接用預設 Python 安裝，不需要另建 venv）：

| 項目 | 指令 | 結果 |
|---|---|---|
| 安裝 | `pip install -r requirements.txt -r requirements-gpu.txt` | 成功（約 1 分鐘）；裝完為 numpy 2.5.4、pandas 3.0.6、torch 2.14.1+cu130、ultralytics 8.4.175。`pip check` 會提示 Colab 自帶的 cudf、numba 要舊版 pandas／numpy，不影響本包 |
| 入口 (a) | `python final/build_submission.py` | 39 個步驟的 sha256 全部相符，最終檔與正式提交檔逐位元相同（2 vCPU 上約 40 分鐘） |
| 入口 (b) 偵測 | `LIMIT=8 bash run_inference.sh detect` | 17 個偵測推論全部有輸出（約 4 分鐘） |
| 入口 (b) 分數 | `ranking/infer_scores.py --family fuse\|ctx\|cnnem --limit 64`，七成員分類器載入一個成員打分 | 全部跑通；fuse、ctx 前 64 列與 `assets/` 的分數最大差 0.0004 以內 |
| 訓練入口 | 各訓練腳本以最小設定（YOLO 1 epoch、fraction 0.05；分類器 2 step 等） | 偵測器四個、crack、EO 幾何模型、七個熱斑分類器、ranking 各模型、自訓 CNN、LLP 都跑通並存出檔案；`training/hotspot_branch/` 只跑了資料準備（完整訓練另需約 2.7 GB 外部資料，且用 bf16，T4 沒有 bf16 硬體） |

沒有在 Colab 上跑的：整段 `run_inference.sh score`（需要全部權重）、`build` 階段（`LIMIT` 的輸出只有 8 張，不能串後處理）、完整規模的訓練。

注意事項：
- `detection/train_yolo.py --out-dir` 請給絕對路徑；給相對路徑時 Ultralytics 會把輸出放到 `runs/<task>/<out-dir>/` 底下。
- `train_t4.py --holdout_fold` 只接受 0–3。
- Colab 重啟會清掉 `work/`；`final/build_submission.py` 支援 `--from sXX` 從中途續跑（前面步驟的輸出要還在）。
- 競賽資料集要自行放到 `data/`（見 README 的「資料放法」）。

## 3. 磁碟與記憶體

- 套件本身約 8.7 GB（assets 約 0.26 GB、`weights/detection` 0.39 GB、`weights/ranking` 0.43 GB、`weights/hotspot` 7.0 GB、`weights/hotspot_branch` 0.66 GB，細項見 `ASSETS.md`；權重共約 8.4 GB）；後處理 `work/` 另外約 0.9 GB（中間提交檔與暫存），`outputs/` 約 10 MB。入口 (b) 另需：階段 1 的 `work/infer/raw` 約 0.2 GB、crop 包 `work/ranking` 約 1.7 GB、階段 3 的疊加檢視 `work/infer/pkg_view` 約 1 GB。只跑入口 (a) 可以不下載 `weights/hotspot`。
- 單一步驟峰值記憶體約 1.7 GB；建議機器有 8 GB 以上。
