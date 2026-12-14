# 訓練指令彙整（入口 c）

每個模型一條指令；超參數、資料與硬體的細節在各資料夾的 README。所有指令都以套件根目錄為工作目錄。權重分兩類：比賽期間訓練的原始權重（`weights/hotspot/orig_*`、`weights/ranking/`、`weights/detection/`），以及賽後以原程式重訓補存的 hotspot 分類器權重（`weights/hotspot/retrain_*`、`weights/hotspot_branch/`），差異量化見 `WEIGHTS.md`。偵測器（第 2 節）沒有在包內重新訓練過；表中「硬體與時間」欄抄的是訓練當時的紀錄，沒有紀錄的標 TODO。從資料到提交檔的完整順序見 `README.md` 第 9 節。

## 0. 資料放法

```
data/train/{EO,IR}/image/train_XXXX.jpg      官方訓練影像
data/train/{EO,IR}/label/train_XXXX.json     官方 labelme 標註
data/test/{EO,IR}/image/test_XXX.jpg         官方測試影像（偵測、分類器推論用；訓練不用）
data/external/<資料夾>/                      外部資料集（只有 hotspot 分類器用；來源見 EXTERNAL.md）
```

## 1. 前置：切分與 YOLO 資料集

```bash
python preprocess/make_folds.py        --data-root data --out-dir data/splits       # 或直接用 preprocess/reference/ 的切分
python preprocess/make_yolo_dataset.py --data-root data --folds-csv data/splits/folds.csv --out-dir data/yolo
```

## 2. 偵測與幾何模型（細節：`detection/README.md`、`detection/geometry/README.md`）

| 模型（權重檔） | 指令 |
|---|---|
| EO 旋轉框（`eo_panel_obb_1280.pt`） | `python detection/train_yolo.py --modality EO --task obb --fold 4` |
| EO 分割（`eo_panel_seg_1280.pt`） | `python detection/train_yolo.py --modality EO --task seg --fold 4` |
| IR 旋轉框 960（`ir_panel_obb_960.pt`） | `python detection/train_yolo.py --modality IR --task obb --fold 4` |
| IR 分割 960（`ir_panel_seg_960.pt`） | `python detection/train_yolo.py --modality IR --task seg --fold 4` |
| IR 多尺度成員（四個） | 同上加 `--imgsz 640` 或 `--imgsz 1280`，並指定 `--out-dir`（見 `detection/README.md` 1.1） |
| EO crack（`eo_crack_seg.pt`） | `python detection/crack/train_crack.py --data-root data --work-dir work/crack_ds --out-dir runs/crack --copy-to weights/detection/eo_crack_seg.pt` |
| EO 單類模組幾何（`eo_geometry_seg.pt`） | `python detection/geometry/make_geo_dataset.py …` 後接 `python detection/geometry/train_geometry.py …`（參數見 `detection/geometry/README.md`；這兩支沒有重跑過） |

## 3. hotspot 分類器（細節：`training/hotspot_classifiers/`）

| 模型 | 位置 | 備註 |
|---|---|---|
| ConvNeXt-T（b、c、d）、cnx112、DINOv2-S／B、ViT-S（七個熱斑分類器） | `training/hotspot_classifiers/modal_retrain_cls.py`（資料包建法見 `src/build_crops.py`、`src/build_test_crops.py`） | 外部資料預訓練加官方 IR 微調 |
| 自訓 CNN（cnn_em 系列） | `training/hotspot_classifiers/modal_retrain_cnn.py`；或 `ranking/cnn/selftrain.py`（下一節） | 偽標籤自訓 |
| F2A | `training/hotspot_classifiers/modal_retrain_f2a.py` | 灰階 hotspot 來源之一 |
| 第二、第三個 ConvNeXt-T（成績反推模型的特徵 D、C，各 6 個）與 YOLOv8s 模組偵測器 | `training/hotspot_branch/run_pipeline.sh`（整理版；比賽期間原檔在 `training/hotspot_classifiers/second_third_convnext/`） | 權重 `weights/hotspot_branch/`（重訓，與原分數不是逐位相同，`WEIGHTS.md` 第 6 節）；每個約 200–300 秒（Modal L4）；偵測器為原檔 |

## 4. 排序訊號（細節：`ranking/README.md` 第 3 節）

```bash
python ranking/cnn/build_crop_pack.py {train,ext,test} && python ranking/cnn/merge_pack_meta.py     # crop 包
python ranking/cnn/train_t4.py  --run M0_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960      # 自訓 CNN 的初始權重（M1 用 --norm img）
python ranking/cnn/train_ctx.py --run ctx_i_s0 --seed 0 --ext_val                                    # 上下文 CNN（seed 0、1）
python ranking/cnn/train_f2a.py --run F2A_full_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960 --ext_keep assets/ranking/ext_keep_F2_full.npy   # seed 0–4
python ranking/cnn/selftrain.py --labels hard --variants crop_m0,img_m1 --seeds 0,1                  # 自訓 CNN base
python ranking/cnn/selftrain.py --labels hard --variants small_crop_in,small_img_in --seeds 0,1,2    # S3
python ranking/llp/llp_soft_labels.py --rows 48                                                      # 軟標籤
python ranking/cnn/selftrain.py --labels soft --label_file work/ranking/llp/p_clean48.npy --label_tag softclean --variants crop_m0,img_m1 --seeds 0,1,2
python ranking/fuse/train_nnpu.py --run PU15_s0 --norm crop --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pu --pu_prior_mult 1.5    # seed 0、1
python ranking/fuse/build_rect_pack.py all && python ranking/fuse/train_rect.py --run RECT_s0 --norm rect --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4   # seed 0、1
OMP_NUM_THREADS=4 python ranking/llp/llp_fit.py base64                                               # LLP（使用 Public 成績，見 README 第 7 節）
```

## 5. 硬體與時間

各模型的硬體、時間與超參數出處見 `detection/README.md`（YOLO 與 crack）、`ranking/README.md` 第 3 節（排序模型）、`training/hotspot_classifiers/README.md`（分類器）。比賽期間沒有紀錄的標「TODO：未留紀錄」；本檔不補估計值。
