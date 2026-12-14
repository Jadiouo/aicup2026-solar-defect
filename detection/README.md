# detection/：EO／IR 偵測器（訓練與推論）

目標：找出每一片太陽能模組的四邊形，並判斷是否為瑕疵（EO：`crack`；IR：`hotspot`）。這裡產生「原始偵測 JSON」，
後續門檻、類別整併、多模型融合與文字都在 `postprocess/` 處理。

| 檔案 | 用途 |
|---|---|
| `train_yolo.py` | EO／IR 共用的訓練腳本（YOLO11m-seg 或 YOLO11m-obb），`--modality EO\|IR --task seg\|obb --imgsz --fold …` |
| `infer_raw_detections.py` | 用權重對整個影像資料夾推論，輸出原始偵測 JSON（含偽色 IR 還原選項） |
| `crack/train_crack.py` | EO 裂痕偵測器（YOLO11s-seg 兩類）訓練 |
| `crack/infer_crack.py` | EO 裂痕偵測器推論，輸出 crack 的輪廓與信心 |

環境：Python 3.12、`ultralytics==8.4.175`（crack 模型是 8.4.197 訓練的，見下）、opencv-python、numpy、scipy、shapely；
`--with-contour` 另需 scikit-image。預訓練權重 `yolo11m-seg.pt`、`yolo11m-obb.pt`、`yolo11s-seg.pt` 由 Ultralytics 官方下載，
**不隨本套件提供**。工作目錄為 PKG 根目錄，競賽資料放法見 `preprocess/README.md`。

## 1. 模型表

提交最終檔用到的全部偵測權重。sha256 前 12 碼供核對。GPU 非決定性，重訓不保證得到相同權重。

| 本套件檔名（`weights/detection/`） | 用途 | sha256 前 12 碼 | 大小 |
|---|---|---|---|
| `eo_panel_obb_1280.pt` | EO 模組旋轉框（提交的 EO panel 與 polygon 底稿；另外也是多尺度成員） | `a8c5a7ab40d8` | 42.3 MB |
| `eo_panel_seg_1280.pt` | EO 模組分割（polygon 集成成員；推論 imgsz 1280 與 1536 都用這個權重） | `2af6ba2b8fe7` | 45.2 MB |
| `ir_panel_seg_960.pt` | IR 模組與 hotspot 分割（提交的 IR panel 與 hotspot 底稿） | `1e4939430ccb` | 45.2 MB |
| `ir_panel_obb_960.pt` | IR 旋轉框（IR polygon 角點平均成員） | `3d9688d4031c` | 42.3 MB |
| `ir_panel_seg_640.pt` | IR 多尺度成員 | `b2e8b073a06e` | 45.2 MB |
| `ir_panel_seg_1280.pt` | IR 多尺度成員 | `f076f6359f56` | 45.3 MB |
| `ir_panel_obb_640.pt` | IR 多尺度成員 | `aa64a8416207` | 42.2 MB |
| `ir_panel_obb_1280.pt` | IR 多尺度成員 | `64f138ea6c1c` | 42.4 MB |
| `eo_crack_seg.pt` | EO 裂痕偵測（提交檔內全部 crack 物件的來源） | `3eea7460596c` | 20.6 MB |

### 1.1 EO／IR 模組偵測器（前八列）

| 項目 | EO（obb／seg） | IR（obb／seg） |
|---|---|---|
| 架構與預訓練 | YOLO11m-obb／YOLO11m-seg，Ultralytics 官方預訓練 | 同左 |
| 類別 | `solar_panel`、`crack` | `solar_panel`、`hotspot` |
| 訓練資料 | 官方訓練集 fold != 4 的 866 組 EO 影像（`data/yolo/EO_*`） | 同左的 866 組 IR 影像（`data/yolo/IR_*`；train 22,651 個實例、val 4,050 個，取自訓練時的資料集統計） |
| imgsz | 1280 | 960（基礎）；640、1280（多尺度成員，同一份設定只改 imgsz） |
| 共同超參數 | epochs 80、patience 20、close_mosaic 10、seed 0、AMP、fliplr 0.5、flipud 0.5、degrees 0、cache=ram、optimizer=auto、batch=-1（AutoBatch）、其餘為 Ultralytics 8.4.175 預設 | 同左 |
| HSV 增強 | h 0.0075、s 0.35、v 0.2 | h 0、s 0、v 0.2 |
| 出處 | 訓練時各模型的 `args.yaml`（不隨包）與本資料夾 `train_yolo.py` 的 `hyp()` | 同左；多尺度成員只改 imgsz、batch |
| 驗證折 | fold 4（180 組），best.pt 以該折 fitness 挑選 | 同左 |

逐模型的硬體與時間（有出處才列；「訓練 + 推論」含訓練完在驗證折與測試集上的推論，分開的時間沒有紀錄）：

| 權重 | 平台與 GPU | 實際 batch | 實際 epoch（best） | 訓練 + 推論時間 | 出處 |
|---|---|---|---|---|---|
| EO obb 1280 | Kaggle T4×2（每模型占一張卡，未用 DDP） | 2 | 80（67） | 9,103 秒（152 分） | 訓練當時的計時紀錄（不隨包） |
| EO seg 1280 | 同上 | 2 | 73（72） | 12,542 秒（209 分） | 同上 |
| IR seg 960 | 同上 | 4 | 80（77） | 7,546 秒（126 分） | 同上 |
| IR obb 960 | 同上 | 4 | 63（43） | 4,069 秒（68 分） | 同上 |
| IR seg 640 | Modal L4 24GB（4 個 container 平行，workers 4） | 16 | TODO：未留紀錄 | 18 分（只含中斷後續跑的那段） | 訓練當時的 Modal 紀錄（不隨包） |
| IR seg 1280 | 同上 | 3 | TODO | 116 分（同上） | 同上 |
| IR obb 640 | 同上 | 18 | TODO | 7 分（同上） | 同上 |
| IR obb 1280 | 同上 | 4 | TODO | 71 分（同上） | 同上 |

備註：
- 四個基礎模型（EO obb／seg、IR seg／obb 960）合計牆鐘約 5.62 小時（兩張 T4 平行）。EO 的 AutoBatch 只有 2，是訓練變慢的主因之一（推論，未驗證）。
- IR 640／1280 訓練曾被中斷，從 Modal 儲存空間的 `last.pt` 續跑；`args.yaml` 因此顯示 `optimizer: AdamW`、`lr0: 0.001667`，
  那是續跑時把 `auto` 解析後的值，不是另外調過的超參數（逐項比對 `IR_seg_640` 與 IR seg 960 的 args，只有 optimizer、lr0、
  warmup_bias_lr、resume 路徑與 imgsz／batch／workers 不同；`optimizer=auto` 在 Ultralytics 會依迭代次數選 AdamW，是否與
  IR seg 960 實際選到的相同：未驗證，那份 args 只記 `auto`）。
- AutoBatch 取決於顯存，Kaggle T4 與 Modal L4 的 batch 不同，跨平台比較含 batch 差異。
- fold 4 上的 Ultralytics mAP50 約 0.995、本地 F1 近 0.999，已飽和，不能用來估計測試分數。

訓練指令（提交所用的四個基礎模型；多尺度成員另加 `--imgsz`、`--out-dir`）：

```bash
python preprocess/make_folds.py      --data-root data --out-dir data/splits          # 或直接用 preprocess/reference/ 的切分
python preprocess/make_yolo_dataset.py --data-root data --folds-csv data/splits/folds.csv --out-dir data/yolo

python detection/train_yolo.py --modality EO --task obb --fold 4      # imgsz 預設 1280
python detection/train_yolo.py --modality EO --task seg --fold 4
python detection/train_yolo.py --modality IR --task obb --fold 4      # imgsz 預設 960
python detection/train_yolo.py --modality IR --task seg --fold 4
# IR 多尺度成員
python detection/train_yolo.py --modality IR --task seg --imgsz 640  --out-dir runs/ir_640
python detection/train_yolo.py --modality IR --task seg --imgsz 1280 --out-dir runs/ir_1280
python detection/train_yolo.py --modality IR --task obb --imgsz 640  --out-dir runs/ir_640
python detection/train_yolo.py --modality IR --task obb --imgsz 1280 --out-dir runs/ir_1280
# 產物：runs/.../<modality>_<task>/weights/best.pt，改名放進 weights/detection/（見上表）
```

### 1.2 EO crack 偵測器（`eo_crack_seg.pt`）

| 項目 | 內容 |
|---|---|
| 架構與預訓練 | YOLO11s-seg，Ultralytics 官方預訓練 `yolo11s-seg.pt` |
| 類別 | `solar_panel`（0）、`crack`（1）；整張 EO 影像分割 |
| 訓練資料 | 官方訓練集**全部 1046 張 EO**（不切折，`val=False`），影像縮到 1280x720；EO 標註內共 352 個 crack、29,553 個 solar_panel |
| 超參數 | epochs 60、imgsz 1280、batch 8、workers 8、seed 0、AMP、cache=ram、val=False、flipud 0.5、fliplr 0.5、close_mosaic 5、plots=False；其餘為 Ultralytics 預設（optimizer 實際為 AdamW、lr0 0.001667、hsv 0.015/0.7/0.4、mosaic 1.0、patience 100） |
| 出處 | 權重內嵌的 `train_args`（用 `torch.load` 讀出，ultralytics 8.4.197、日期 2026-11-02）；原訓練啟動器與訓練腳本不隨包 |
| 硬體與時間 | Modal L40S；訓練加兩次推論共 2,042 秒（約 0.57 GPU 小時；出處：當時 Modal 執行紀錄的總秒數） |
| 環境 | ultralytics 8.4.197、torch 2.8.0、torchvision 0.23.0、numpy<2.3（出處：當時 Modal 啟動器的映像設定） |

```bash
python detection/crack/train_crack.py --data-root data --work-dir work/crack_ds --out-dir runs/crack \
    --copy-to weights/detection/eo_crack_seg.pt
```

crack 管線全貌（本資料夾只涵蓋前兩步）：
1. `crack/infer_crack.py`：測試集 EO 推論，imgsz 1280，conf 0.05、iou 0.6 → `crack_raw_1280.json`（只留 crack 類）。
2. 後處理把每個 crack 輪廓與「同一片模組」配對（IoU >= 0.3），模組的最高 crack 信心當分數，門檻 conf >= 0.7（提交所用）；
   最終 54 個 crack 物件、分布在 53 張 EO 影像。
3. crack 位置換成該模組的四邊形外框，套固定句子。這一步用的模組四邊形來自另一個單類幾何模型（YOLO11s-seg，EO 1280）的
   預測；該模型的訓練、推論與配對程式在 `detection/geometry/`（說明見該資料夾 README）。最終 crack 結果也已快取於 `assets/`，
   `postprocess/` 直接讀取，不需重跑。手工特徵／ResNet 分類器路線在排行榜上失敗，沒有採用。

## 2. 推論：產生原始偵測 JSON

```bash
python detection/infer_raw_detections.py --modality EO|IR --task seg|obb --weights <權重> --imgsz <N> \
    [--restore-pseudocolor [--only-pseudocolor]] [--with-contour] [--conf 0.1] [--iou 0.7] [--half] [--device 0|cpu] [--out <檔>]
```

推論設定與提交所用相同：conf 0.1、iou 0.7、agnostic NMS（同一片模組只留一個類別）、`retina_masks=True`、max_det 300、
batch 8、GPU 上用 `--half`（FP16）。以下五組對應 `assets/raw_detections/` 下的五個資料夾（`postprocess/` 讀取的就是這些）：

```bash
# (a) baseline：測試集 EO／IR 原圖直接推論（不還原偽色；IR 偽色圖在這份裡是壞的，之後由 (b) 取代）
for MOD_TASK in "EO obb 1280 eo_panel_obb_1280" "EO seg 1280 eo_panel_seg_1280" "IR obb 960 ir_panel_obb_960" "IR seg 960 ir_panel_seg_960"; do
  set -- $MOD_TASK
  python detection/infer_raw_detections.py --modality $1 --task $2 --imgsz $3 --weights weights/detection/$4.pt --half \
      --out assets/raw_detections/baseline/raw_test_$1_$2.json
done

# (b) ir_pseudocolor_restored：只對 200 張偽色 IR，還原成灰階後以 imgsz 960 推論（提交所用是 CPU 跑的）
for TASK in seg obb; do
  python detection/infer_raw_detections.py --modality IR --task $TASK --imgsz 960 --weights weights/detection/ir_panel_${TASK}_960.pt \
      --restore-pseudocolor --only-pseudocolor --device cpu \
      --out assets/raw_detections/ir_pseudocolor_restored/raw_IR_${TASK}_norm.json
done

# (c) multiscale：9 組（EO 3 組、IR 6 組），IR 一律先還原偽色；seg 帶次像素 contour
python detection/infer_raw_detections.py --modality EO --task obb --imgsz 1280 --weights weights/detection/eo_panel_obb_1280.pt --half --out assets/raw_detections/multiscale/test_EO_obb_1280.json
python detection/infer_raw_detections.py --modality EO --task seg --imgsz 1280 --weights weights/detection/eo_panel_seg_1280.pt --half --with-contour --out assets/raw_detections/multiscale/test_EO_seg_1280.json
python detection/infer_raw_detections.py --modality EO --task seg --imgsz 1536 --weights weights/detection/eo_panel_seg_1280.pt --half --with-contour --out assets/raw_detections/multiscale/test_EO_seg_1536.json
for SZ in 640 960 1280; do
  python detection/infer_raw_detections.py --modality IR --task obb --imgsz $SZ --weights weights/detection/ir_panel_obb_$SZ.pt --restore-pseudocolor --half --out assets/raw_detections/multiscale/test_IR_obb_$SZ.json
  python detection/infer_raw_detections.py --modality IR --task seg --imgsz $SZ --weights weights/detection/ir_panel_seg_$SZ.pt --restore-pseudocolor --half --with-contour --out assets/raw_detections/multiscale/test_IR_seg_$SZ.json
done

# (d) polygon_average：低信心門檻 0.05，只跑 EO seg 1280 與 IR obb 960（IR 先還原偽色）
python detection/infer_raw_detections.py --modality EO --task seg --imgsz 1280 --weights weights/detection/eo_panel_seg_1280.pt --half --conf 0.05 --out assets/raw_detections/polygon_average/raw_test_EO_seg.json
python detection/infer_raw_detections.py --modality IR --task obb --imgsz 960 --weights weights/detection/ir_panel_obb_960.pt --restore-pseudocolor --half --conf 0.05 --out assets/raw_detections/polygon_average/raw_test_IR_obb.json

# (e) crack：見 1.2
python detection/crack/infer_crack.py --weights weights/detection/eo_crack_seg.pt --imgsz 1280 --half --out assets/raw_detections/crack_raw_1280.json
```

注意：
- (a)(c)(d) 是當時分別在 Kaggle T4（baseline）與 Modal T4（multiscale、polygon_average）跑的；(b) 在 CPU 跑。三個環境的 FP16／FP32
  與 CUDA 版本不同，**重跑後框數與低分框的分數會有微小差異**。實例：同一權重、同設定，(a) 的 `raw_test_EO_obb.json` 有
  37,707 個框，(c) 的 `test_EO_obb_1280.json` 有 37,705 個。差異集中在 conf 接近 0.1 的低分框，對最終提交（用高門檻）影響極小，
  但**未做逐框驗證**。要逐位元重現最終檔，請直接用 `assets/raw_detections/` 隨附的 JSON。
- `(b)` 的 `--only-pseudocolor` 只輸出被判為偽色的 200 張；後處理用它取代 (a) 內相同 key 的結果（(a) 的 IR obb 因為偽色圖產生
  大量極小假框而偏多，70,657 個）。

### 2.1 原始偵測 JSON 格式（schema）

```json
{
  "test/IR/image/test_001.jpg": [
    {"label": "solar_panel", "score": 0.96337890625,
     "points": [[496.0, 406.0], [496.0, 463.0], [529.0, 463.0], [529.0, 406.0]],
     "contour": [[529.44, 463.5], [527.5, 463.99], "..."]},
    ...
  ],
  "test/IR/image/test_002.jpg": []
}
```

| 欄位 | 型別 | 說明 |
|---|---|---|
| key | 字串 | `<split>/<EO\|IR>/image/<檔名>`，與提交檔 key 同格式；每張影像都有 key，沒偵測到就是 `[]`（全部 696 張） |
| `label` | 字串 | EO：`solar_panel`／`crack`；IR：`solar_panel`／`hotspot` |
| `score` | 浮點 | 0–1，信心；原始偵測已含低於最終門檻的低分框（conf >= 0.1，polygon_average 為 >= 0.05） |
| `points` | 4×2 浮點 | 四邊形頂點（像素座標，已 clip 到影像範圍，小數 2 位）。obb 直接取旋轉框 4 角點；seg 為遮罩最大輪廓 → `approxPolyDP`（epsilon 取周長的 0.01／0.02／0.03／0.04／0.06 倍，由小到大，第一個得到 4 點的就用），否則 `minAreaRect` |
| `contour` | N×2 浮點或 null | 只有 `multiscale/` 內的 seg 檔才有：次像素輪廓（遮罩裁到外框 + 6 px、高斯平滑 sigma 1、`skimage.find_contours(0.5)`、最大輪廓、`approxPolyDP` 0.3 px）；遮罩無有效輪廓的框整個被略過（不會輸出） |

檔案實況（檢查過 `assets/raw_detections/` 內的檔案，欄位與上表一致）：baseline 四檔、multiscale 九檔、polygon_average 兩檔各 696 個 key；
ir_pseudocolor_restored 兩檔 200 個 key；欄位只有 `label`、`score`、`points`（multiscale 的 seg 檔多 `contour`）。

crack 檔（`crack_raw_<imgsz>.json`）格式不同，沿用當時的欄位名：

```json
{"test/EO/image/test_001.jpg": [{"conf": 0.8123, "pts": [[x, y], ...]}], "test/EO/image/test_002.jpg": []}
```

`pts` 是實例輪廓（Ultralytics `masks.xy`，原圖像素、1 位小數、>= 3 點），只含 crack 類。

### 2.2 偽色 IR 的處理順序

1. `preprocess/restore_ir_pseudocolor.py` 的判斷（色度比例 > 0.02）決定一張 IR 是不是偽色。
2. 偽色圖還原成灰階，存成 JPEG（quality 98）後才餵模型；灰階圖原樣使用。
3. `infer_raw_detections.py --restore-pseudocolor` 會在 `--stage-dir`（預設 `work/ir_restored/IR`）建立這個 stage 資料夾
   （偽色還原、灰階原樣複製），再對 stage 推論。

## 3. 已知的不確定性

- **逐位元重現不保證**：訓練（GPU 非決定性、AutoBatch 隨顯存變）與推論（FP16、不同卡）都一樣。提交所用的權重與原始偵測 JSON
  都已隨套件提供，請以它們為準。
- ultralytics 版本：EO／IR 模組偵測器用 8.4.175 訓練與推論；crack 偵測器是 8.4.197 訓練與推論。兩版預設超參數是否完全相同：未驗證。
- EO／IR 偵測器只用 fold != 4 的 866 組訓練，沒有用全部 1046 組重訓；`train_yolo.py` 沒有「全部資料」選項（要用需自行改折清單，未驗證）。
- 四個基礎權重（EO obb／seg、IR seg／obb 960）的 `optimizer=auto` 實際選到哪個優化器：`args.yaml` 只記 `auto`，未留紀錄（TODO）。
- 預訓練權重的預訓練資料集（COCO 或 DOTA 等）：未逐一查證，只確定來自 Ultralytics 官方下載。
- Kaggle 與 Modal 啟動器（含帳號資訊）沒有搬進來；當時四個基礎模型在 Kaggle 的 GPU kernel 上、其餘在 Modal 上執行，核心訓練與推論邏輯就是
  本資料夾的腳本。
- 官方偵測／評分以外的外部資料（hotspot 分類用）不在本資料夾，見 `training/`。
