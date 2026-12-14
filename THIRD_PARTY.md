# 第三方程式碼、預訓練權重與外部資料的授權

本檔逐項列出本包用到的第三方項目與其授權。授權欄依 2026 年 12 月 11 日查證當天各項目頁面的標示（最終報告捌.1 表 19 同一份查證）；**不確定或互相矛盾的標明未找到，不做推測**。資料集的來源網址與在本包的位置另見 `EXTERNAL.md`。

## 1. 本包程式碼的授權

`LICENSE` 是 GNU Affero General Public License v3.0（AGPL-3.0）全文，複製自 Ultralytics 套件（`ultralytics==8.4.175`）隨附的授權檔。選 AGPL-3.0 的原因：本包的偵測器訓練與推論程式呼叫 Ultralytics（AGPL-3.0），且偵測器權重由 Ultralytics 預訓練權重微調而來。

本包沒有另外的版權標頭；程式與文件是本隊撰寫，另有少數檔案是複本，列在第 2 節。

## 2. 本包內的第三方程式碼與衍生檔

| 項目 | 在本包的位置 | 授權與說明 |
|---|---|---|
| Ultralytics（YOLO11 訓練與推論程式庫） | 不隨包；`requirements*.txt` 指定版本，`detection/`、`run_inference.sh` 呼叫 | AGPL-3.0 |
| 主辦單位 evaluation kit（評分規則文件） | 不隨包；`common/local_eval.py` 的 `--metric official` 依 kit README 第 5 節的規則自行重寫 | 依主辦單位；本包沒有複製 kit 的程式碼 |
| 主辦單位 baseline 偵測器（tutorial、sun） | 不隨包；只有它對測試 EO 影像的輸出 `assets/raw_detections/crack_detector_labels/`（YOLO txt） | 依主辦單位；最終檔沒有任何物件由它產生（`README.md` 第 5 節） |
| 官方資料的衍生檔 | `assets/reference/test_images.csv`（官方測試影像的路徑清單，只有檔名）；`preprocess/reference/folds_used_for_submission.csv`、`assets/` 內的表（由官方標註衍生的欄位，見 `ASSETS.md` 開頭說明：只含統計與類別名稱，無影像像素與標註原文） | 依主辦單位；競賽資料集本身不隨包 |
| `training/hotspot_classifiers/second_third_convnext/rzip.py`、`dl_hf.py` | 同左 | 本隊撰寫（以 HTTP range 讀遠端 zip 的小工具，用於取得外部資料集的部分檔案） |
| `training/hotspot_classifiers/src/`、`cnn_em/`、`f2a/`、`ranking/cnn/`、`ranking/fuse/` | 同左 | 本隊撰寫，使用 timm（Apache-2.0）、PyTorch（BSD 系）等套件；沒有從其他專案複製程式碼 |

本包沒有複製其他專案的原始碼檔；如果日後加入，請保留原檔頭的版權與授權標示。

## 3. 預訓練權重

| 權重 | 來源 | 授權（來源頁標示） | 在本包的用途 | 備註 |
|---|---|---|---|---|
| Ultralytics `yolo11m-obb.pt`、`yolo11m-seg.pt`、`yolo11s-seg.pt` | https://github.com/ultralytics/ultralytics | AGPL-3.0 | 偵測器、crack 模型、EO 幾何模型的初始化（不隨包；`weights/detection/` 是微調後的權重） | obb 預訓練資料 DOTAv1 的資料授權僅限學術使用；Ultralytics 官方文件說明該限制屬資料集，不及預訓練與微調後的權重 |
| Ultralytics `yolov8s.pt` | 同上 | AGPL-3.0 | `weights/hotspot_branch/orig_zenodo_yolov8s_module_det.pt` 的初始化 | |
| timm：`convnext_tiny.in12k_ft_in1k`、`convnext_small.in12k_ft_in1k`、`vit_small_patch14_dinov2.lvd142m`、`vit_base_patch14_dinov2.lvd142m`、`vit_small_patch16_224.augreg_in21k_ft_in1k` | https://huggingface.co/timm | 各模型卡 Apache-2.0；DINOv2 的 GitHub 說明同為 Apache-2.0 | hotspot 分類器、cnn_em、nnPU／RECT 的骨幹初始化 | ImageNet 系列預訓練資料本身的條款不隨 Apache-2.0 消失（報告捌.1 的註記） |
| torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`（`ConvNeXt_Small` 同） | https://pytorch.org/vision | torchvision 程式為 BSD-3-Clause；權重依其 ImageNet-1k 訓練資料條款 | 第二、第三個 ConvNeXt-T 分類器（`training/hotspot_branch/`） | |
| bert-base-chinese | https://huggingface.co/google-bert/bert-base-chinese | Apache-2.0 | 只用於本地文字相似度評分（`common/local_eval.py`），不進提交檔 | 不隨包 |

本包隨附的 `weights/`（130 個 `.pt`）是本隊訓練或微調後的權重；上述預訓練權重的授權對衍生權重的影響，本包沒有另做法律判斷。

## 4. 外部資料集

本包不重新散布任何外部資料集的影像，也不含競賽資料集（只有 `assets/ranking/external_manifest.parquet` 這類清單，不含影像；清單內有原資料集的影像檔名）。

| 資料集 | 連結 | 授權（查證時的標示） | 是否進最終檔 | 使用上的限制或疑義 |
|---|---|---|---|---|
| sUAS Infrared Image Dataset for PV Module Fault Classification，v1 | https://doi.org/10.5281/zenodo.20860870 | CC BY 4.0 | 是 | 需標示出處 |
| Raptor Maps InfraredSolarModules | https://github.com/RaptorMaps/InfraredSolarModules | 儲存庫授權為 MIT，條文只寫「軟體與相關文件檔」，是否涵蓋影像資料**沒有明說** | 是 | 影像的使用權限不明確 |
| PV-HSD-2025 | https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025 | 資料集卡片標示 Apache-2.0；README 內文另寫「僅供學術研究使用，商業用途請聯絡作者」 | 是 | 兩處標示不一致；內文限制學術用途 |
| Thermal Solar PV Anomaly Detection Dataset（ThermoSolar，Kaggle pkdarabi） | https://www.kaggle.com/datasets/pkdarabi/solarpanel | 頁面三處不一致：授權欄為 CC BY-NC 4.0；說明文字寫 MIT；專案紀錄的 Roboflow 設定為 Private | 是 | 本隊以最嚴格者（非商業）看待 |
| Photovoltaic System Thermography（Kaggle marcosgabriel） | https://www.kaggle.com/datasets/marcosgabriel/photovoltaic-system-thermography | Kaggle 介面顯示 CC0-1.0；其上游來源的授權**未找到** | 是 | 上游授權不明 |
| Thermal PV Panel Detection and Fault Detection Dataset for UAV-Based Inspection（Zenodo 16420123） | https://doi.org/10.5281/zenodo.16420123 | CC BY 4.0 | 是（間接：訓練切模組用的 YOLOv8s） | 需標示出處 |
| Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images（Hugging Face，Plot_16、17、18） | https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images | Apache-2.0（資料卡）；原作者程式庫為 GPL-3.0，僅限程式 | 是（間接：第二、第三個分類器的預訓練資料） | |
| PV-DV（figshare） | https://doi.org/10.6084/m9.figshare.32855822.v1 | CC BY 4.0 | 否（只做探索與評估） | |
| Zenodo 14644158 | https://doi.org/10.5281/zenodo.14644158 | CC BY 4.0（由五個未列名的上游來源合併，上游授權未確認） | 否 | |
| Mendeley Data 5jkd8b3zh5（Catanzaro 樣本） | https://doi.org/10.17632/5jkd8b3zh5.1 | CC BY 4.0 | 否 | |
| PVF-10 | https://doi.org/10.1016/j.apenergy.2024.124187 | 資料授權未載明（README 只要求引用論文） | 否（只做本地評估） | |
| seyeddd/multi_single_hotspots（Hugging Face） | https://huggingface.co/datasets/seyeddd/multi_single_hotspots | 卡片只有一行 `license: mit`，沒有來源說明 | 否（只做探索；沒有放進共用 crop 包，最終檔用到的模型都沒有用它訓練） | 來源不明 |

「是（間接）」表示該資料只透過第二、第三個 ConvNeXt-T 分類器的分數，成為成績反推模型的特徵，再影響一部分批次的增刪。

## 5. 主要套件

版本見 `requirements.txt`、`requirements-gpu.txt`。授權依各套件標示：PyTorch（BSD 系）、torchvision（BSD-3-Clause）、timm（Apache-2.0）、transformers（Apache-2.0）、OpenCV（Apache-2.0，4.5.0 以上）、Shapely（BSD-3-Clause）、scikit-learn（BSD-3-Clause）、bert_score（MIT）、Ultralytics（AGPL-3.0）。NumPy、pandas、SciPy、PyArrow 等其他套件的授權沒有逐一查證。
