# 外部資料集與預訓練模型

本包**不重新散布**任何外部資料集的影像，也不含競賽資料集；只放它們的清單（`assets/ranking/external_manifest.parquet`：來源、授權欄位、原路徑、裁切框，不含影像）。要重新訓練分類器時，請依下表的來源自行下載，放到 `data/external/<資料夾>/`。授權欄位照比賽期間查證時的紀錄抄錄，沒有查到的標「未載明」；是否能用於本隊的用途，以各來源當下的條款為準。

## 1. 外部資料集

「用於訓練」欄依 `external_manifest.parquet` 的 `train_ok` 欄；用途是熱斑（模組層級）分類器的外部訓練樣本，以及部分驗證。

| 資料夾 | 名稱與來源 | 授權（查證時的紀錄） | 用於訓練 | 用途 |
|---|---|---|---|---|
| `suas_pv_fault` | sUAS Infrared Image Dataset for PV Module Fault Classification，https://zenodo.org/records/20860870 （DOI 10.5281/zenodo.20860870） | CC BY 4.0 | 是 | 熱斑／正常的單模組灰階 crop，3,675 張 |
| `raptor_infrared` | Raptor Maps InfraredSolarModules，https://github.com/RaptorMaps/InfraredSolarModules | repo LICENSE 為 MIT；資料本身是否涵蓋：不明確 | 是 | 單模組 crop，20,000 張（12 類） |
| `pv_hsd` | PV-HSD-2025（光伏熱斑檢測 R-JPEG 紅外基準），https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025 | 發現三種互相衝突的標示：apache-2.0（頁面 metadata）、僅限學術（內文）、公共領域 | 是 | 熱斑框轉成模組 crop，約 5.3 萬個 |
| `thermosolar` | Kaggle「solarpanel」資料集（pkdarabi），https://www.kaggle.com/datasets/pkdarabi/solarpanel | 互相衝突：Kaggle 頁面 CC BY-NC 4.0；說明文字 MIT；原始 Roboflow 專案 Private | 是 | 熱斑框轉成模組 crop，約 3.4 萬個 |
| `kaggle_pvthermo` | Photovoltaic System Thermography，https://www.kaggle.com/datasets/marcosgabriel/photovoltaic-system-thermography | CC0-1.0（底層來源授權未找到） | 是 | 單模組 crop，5,469 張 |
| `hf_seyeddd_multi_single_hotspots` | https://huggingface.co/datasets/seyeddd/multi_single_hotspots | 上傳者標示 MIT；原始來源未載明 | 只做灰階熱斑的探索；去重後全域保留 242／6,523 張（約 4%），但沒有放進共用 crop 包（0 列），最終檔用到的模型都沒有用它訓練 | 灰階熱斑影像 |
| `pvf10` | PVF-10（Applied Energy 2024），https://github.com/wangbobby1026/PVF-Dataset | 未載明 | 否（只做本地評估，沒有用於任何最終權重的訓練） | 本地評估 |

授權有衝突或未載明的項目（`pv_hsd`、`thermosolar`、`hf_seyeddd`、`pvf10`）：本包只列清單、不附影像；是否符合比賽規定與各資料集授權，由審查者判斷。

## 2. 預訓練模型

| 模型 | 來源 | 授權（來源頁標示） | 用途 |
|---|---|---|---|
| YOLO11m-seg／YOLO11m-obb／YOLO11s-seg 預訓練權重 | Ultralytics（`ultralytics==8.4.175` 下載） | AGPL-3.0 | EO／IR 模組偵測、crack 偵測、EO 幾何模型的初始權重（不隨包） |
| ConvNeXt-Tiny（timm 預設權重，`convnext_tiny`）、ConvNeXt-Small（`convnext_small.in12k_ft_in1k`） | timm（https://github.com/huggingface/pytorch-image-models） | timm 程式為 Apache-2.0；各權重的授權依模型卡，未逐一查證 | hotspot 分類器與自訓 CNN 的骨幹，模組 crop 分類 |
| DINOv2 ViT-S／ViT-B（`vit_small_patch14_dinov2.lvd142m`、`vit_base_patch14_dinov2.lvd142m`） | timm／Meta AI | Apache-2.0 | 熱斑分類器集成的成員 |
| `vit_small_patch16_224.augreg_in21k_ft_in1k`、`resnet50.a1_in1k`、`efficientnet_b2` | timm | Apache-2.0 | 分類器集成中試過的骨幹；EfficientNet 與 ResNet 在驗證時不穩定，沒有進最終集成（出處：比賽期間實驗紀錄，本包未重現） |

各骨幹在哪個分類器用到，見 `training/hotspot_classifiers/README.md` 第 2.1 節。預訓練資料集（ImageNet-1k／21k、LVD-142M、COCO 等）的細節沿用各模型頁的說明，本包沒有逐一查證。

## 3. 套件

主要套件與版本見 `requirements.txt`、`requirements-gpu.txt`；授權沿用各套件（numpy、pandas、scipy、scikit-learn、OpenCV、Shapely 為 BSD 系或 Apache-2.0；PyTorch BSD；Ultralytics AGPL-3.0）。

## 4. 參考文獻

參考文獻（APA）列於最終報告的「捌」，不在本包內。
