# 第二、第三個 ConvNeXt-T 分類器：比賽期間的原始腳本（對照用）

這兩個分類器的逐框分數是 `ranking/llp/` 的 LLP 機率模型的特徵之一（偽色框用第二個、灰階框用第三個）；分數存在 `assets/scores/nodes_cnn.parquet`、`nodes_phys.parquet` 的 `clf_D`、`fused_D`（第二個）與 `ctx`（第三個）欄位。

**可執行的版本、重訓權重與核對結果在 `training/hotspot_branch/`**（`README.md`、`run_pipeline.sh`；權重在 `weights/hotspot_branch/`；差異量化見套件根目錄 `WEIGHTS.md` 第 6 節）。本資料夾保留的是比賽期間用的原始腳本，供對照與補充：

- 腳本內仍寫著當時工作目錄的子目錄名稱（如 `work/hotspot/v22/`、`v10`、`v21`），**不能直接在包內執行**；整理後的路徑（環境變數）在 `training/hotspot_branch/` 的同名程式內。
- `dl_hf.py`（下載外部熱像資料集的 Plot_17、18：HTTP range 讀 zip，用到同資料夾的 `rzip.py`）、`modal_det.py`（用 Zenodo 16420123 的模組框訓練 YOLOv8s 模組偵測器的 Modal 啟動器）、`run21.sh`／`run22.sh` 只在這裡有；其餘的程式在 `training/hotspot_branch/` 有整理版。
- 本資料夾的程式沒有在包內重跑過，也沒有原訓練的時間紀錄（TODO：未留紀錄）。

| 分類器 | 輸入 | 訓練腳本 | 啟動 |
|---|---|---|---|
| 第二個（偽色色盤修正後的版本，6 個模型：3 個種子乘 2 個半邊） | 模組縮成 128x64，三通道：依模組第 1／99.5 百分位拉伸、減整張影像中位數、減模組中位數 | `train20.py` | `run22.sh`（資料用 `prep22.py` 產生 `data22/`、`data22h/`；色盤修正 `pal22.py`） |
| 第三個（上下文版，6 個模型） | 以模組為中心取 3 倍邊長視窗，縮成 112x112，四通道（再加本模組遮罩，stem 第四通道零初始化） | `train21.py` | `run21.sh`（資料用 `prep21.py` 產生 `data21/`） |

共同配方：torchvision ConvNeXt-Tiny（ImageNet-1k 預訓練）；外部資料預訓練 8 個 epoch（AdamW、學習率 2e-4、權重衰減 0.05、OneCycle、批次 128），再用官方 IR 訓練資料微調 2 個 epoch（學習率 5e-5、凍結 features 前 6 個區塊）；增強含伽瑪、對比與亮度、模糊與降解析度、翻轉，另有四種上色變體。logit 平均。

## 資料準備順序

1. `dl_hf.py`：下載外部熱像資料集（Manishsahu53／Solar-Panel-Thermal-Drone-UAV-Images）的 Plot_16／17／18（見 `EXTERNAL.md`）。輸入的檔名清單 `hf_lists.json`（環境變數 `HF_LISTS`）格式見 `dl_hf.py` 檔頭。
2. `modal_det.py`（`prep10.py`、`lib10.py` 支援）：用 Zenodo 16420123 的模組框訓練 YOLOv8s 模組偵測器（Modal GPU），再用 `seg_hf.py` 把外部熱像影像切成模組小圖（`prep11.py` 加上 cell 級熱點標籤與負例權重 0.3）。
3. `prep22.py`／`prep21.py`：再加上 Raptor、sUAS、ThermoSolar 的 crop 與官方 IR 訓練模組，輸出訓練用 npy。
4. `run22.sh TAG HFH SEED`／`run21.sh TAG HFH SEED`：每個種子與半邊各跑一次（`HFH` 為外部熱像影像的半邊 0 或 1）。

## 外部資料

- Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images（Hugging Face；Plot_16、17、18，1,353 張帶 cell 級熱點框的影像）：預訓練資料。
- Zenodo 16420123（Thermal PV Panel Detection and Fault Detection Dataset for UAV-Based Inspection，CC BY 4.0）：只用來訓練切模組用的偵測器。
- 授權與連結見 `EXTERNAL.md`、`THIRD_PARTY.md`。

## 限制

- 比賽期間只保存了分數；賽後重訓的權重與原分數不是逐位相同（見 `WEIGHTS.md` 第 6 節）。
- 這兩個分類器的挑選以先前最佳提交的框集合當參考尺（間接用到 Public 成績），見 README「Public 分數的依賴」。
