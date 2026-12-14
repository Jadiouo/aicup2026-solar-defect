# 第二、第三個 ConvNeXt-T 熱斑分類器的重訓（hotspot_branch）

最終提交檔（`sub123_dcaColor12`）的 hotspot 選取，間接用到兩組 ConvNeXt-T 分類器的逐框分數：

| 名稱 | tag | 模型數 | 輸入 | 程式 |
|---|---|---|---|---|
| 第二分類器 D（成績反推模型的特徵 `clf_D`／`fused_D`／`p_clf_D`） | `D{h}s{s}` | 6（HF 半邊 h∈{0,1} × seed s∈{0,1,2}） | 模組縮成 128×64，三通道：依模組第 1／99.5 百分位拉伸、減整張影像中位數、減模組中位數 | `train20.py` |
| 第三分類器 C（上下文版，`ctx`／`p_ctx`） | `C{h}s{s}` | 6 | 以模組為中心取 3 倍邊長視窗（112×112），四通道（上述三通道加本模組遮罩，stem 第 4 通道零初始化） | `train21.py` |

比賽期間**只保存了逐框分數、沒有保存權重**（分數在 `assets/scores/nodes_phys.parquet` 的 `clf_D`、`fused_D`、`ctx` 欄，見 `ranking/README.md`）。本資料夾是補救：用原設定、原程式、原資料來源重訓這 12 個 full 模型並存下 fp16 權重，與原分數的差異量化在套件根目錄 `WEIGHTS.md` 第 6 節（重訓；**不保證與原分數逐位相同**）。權重放在 `weights/hotspot_branch/`（含 `SHA256SUMS`）。

另外附上切模組用的 YOLOv8s 偵測器（`weights/hotspot_branch/orig_zenodo_yolov8s_module_det.pt`，原訓練的 `best.pt`，與原檔位元組相同）。

## 檔案

| 檔 | 說明 |
|---|---|
| `common.py` | 共用函式（讀官方訓練標註、舊／新擬合色盤的偽色↔灰階互轉）；路徑只吃環境變數 `HSB_*` |
| `prep10.py` | 外部資料集（sUAS、ThermoSolar、Raptor）切成 96×48 小圖與 4 個變體；`warp`、`stretch`、`roundtrip` 等共用函式 |
| `seg_hf.py`、`prep_hf.py` | HF（Manishsahu53）影像的模組分割：偵測器 → 暗線分割 → 模組表、96×48 小圖、半邊切分 |
| `prep22.py` | D 的資料（`data22/`、`data22h/`；偽色變體用新色盤） |
| `prep21.py` | C 的資料（`data21/`；全部舊色盤） |
| `train20.py`、`train21.py` | 訓練（原檔逐字，僅加存權重、計時與 GPU 峰值記憶體；訓練迴圈沒動） |
| `infer.py` | 用 fp16 權重算逐框 logit（驗證與日後使用） |
| `compare_scores.py` | 重訓分數與原分數的差異（Spearman、Pearson、前 N 名重疊，分偽色／灰階） |
| `run_pipeline.sh` | 從原始資料到權重的完整順序（路徑用變數） |
| `assets/` | 小檔：色盤、官方 train／test 的模組表、test 的模組四邊形、HF 偵測結果與切半表、`train_seeds.csv`（官方 train 每張影像的拉伸亂數種子，見下）、`train_ab.csv` |
| `detector/` | 偵測器訓練的 `args.yaml` 與 `results.csv` |

## 資料需求

1. **官方資料**：`$DATA/train/IR/{image,label}/`、`$DATA/test/IR/image/`（`HSB_TRAIN_IR`、`HSB_TEST_ROOT`）。
2. **外部資料**（本包不附，來源與授權見 `EXTERNAL.md`）：
   - sUAS：`PV_Fault_Classification_Dataset/{1,2,8}/*.jpg`（`HSB_SUAS`）
   - Raptor：`InfraredSolarModules/{module_metadata.json,images/}`（`HSB_RAPTOR`）
   - ThermoSolar（Kaggle pkdarabi）：`ImageSet/{train,valid}/{images,labels}/`（`HSB_TS`；要原始 YOLO 格式的 `labels/*.txt`）
   - HF Manishsahu53：`embedded/`（Plot_16）、`embedded2/`（Plot_17、18）的 PNG 與 `boxes.json`（`HSB_HF`；取得方式見 `EXTERNAL.md`）
3. **偵測器權重**：`weights/hotspot_branch/orig_zenodo_yolov8s_module_det.pt`（用 Zenodo 16420123 訓練；訓練指令見 `detector/args.yaml`：`yolov8s.pt` 起、60 epoch、imgsz 640、batch 16、`degrees=90`、上下左右翻轉；驗證 mAP50 0.988）。
4. `assets/` 內的檔（`test_modules_v2.json` 是 IR 模組偵測器對 test 的四邊形輸出，D、C 都以它切 test 的小圖）。

## 官方 train 的基礎 patch（`prep10.py train` 由官方影像重建，包內不含任何官方影像像素）

D 的官方 train 小圖有 4 個變體：灰階、擬合色盤＋隨機拉伸＋JPEG 往返、INFERNO、類 ironbow。變體 0 是官方影像的灰階小圖；變體 1～3 先對整張影像做亂數拉伸 (a,b)。原資料產生時，每張影像的亂數器用 `np.random.default_rng(abs(hash(fid)) % 2**31)`，Python 的 `hash(str)` 每次執行不同，原種子沒有保留。
處理方式：種子空間只有 2^31，事後用原小圖把每張影像的種子反推出來，存成 `assets/train_seeds.csv`（`frame,seed,exact`），`prep10.py train` 照原流程（`default_rng(seed)`，`stretch` 依序抽 6 個均勻亂數）由官方影像重建。反推方法：先用 INFERNO、ironbow 兩個變體對灰階小圖擬合每張影像的 (a,b)，再把 numpy 的 SeedSequence＋PCG64 用 C 重寫（與 numpy 輸出逐位相同），掃遍 2^31 個種子找出落在擬合區間內的候選，最後逐候選重新渲染，與原小圖四個變體逐像素比對，**全部相同才收**。
- `exact=1`：981／1005 張影像（9,907／10,444 列）的四個變體與原訓練用的小圖逐位相同（變體 0～3 的像素相等比例 1.0、最大差 0；逐幀中位數 fmed 最大差 0）。
- `exact=0`：24 張影像（537 列，5.1%）沒找到完全吻合的種子。這些影像的種子是「最接近的候選」，變體 0 仍與原檔逐位相同，但變體 1～3 的小圖與當時訓練用的不同（像素相等比例：變體 1 為 0.27、變體 2 為 0.73、變體 3 為 0.74；全部 10,444 列合計的最大差，變體 1 為 166 個灰階，變體 2、3 為 9 個灰階）。本包的 12 個重訓權重與原權重的差異（見 `compare_D.json`）是用原小圖訓練的，**未用這 24 張影像的重建版重訓**。
- 核對檔：`results/train_base_rebuild_check.json`（`prep10.py train` 的輸出對原資料）、`results/data22_train_fmed_check.json`（`prep22.py train` 的 fmed 對原檔）。
- 變體 1（偽色色盤的路徑）：`prep22.py train` 用 `assets/train_ab.csv` 的逐幀拉伸參數 (a,b)（從原小圖對灰階迴歸還原的近似值，原 D 訓練就是用這組，不是真實拉伸參數）再走新色盤。
C 的官方 train 視窗全部由原始影像重建（種子用 `zlib.crc32(fid)`，可重現，逐幀中位數與原檔逐位相同）。

## 指令（細節與路徑變數見 `run_pipeline.sh`）

```bash
# 資料（CPU；各段實測 1 秒到 5 分鐘不等，Modal 8 核心；最慢的是 HF 模組表約 4.5 分鐘；外部資料若放在慢速儲存，讀取時間會遠大於計算）
python prep10.py ext $BASE                       # 外部 crop（舊色盤）
python prep_hf.py det  $WEIGHTS/orig_zenodo_yolov8s_module_det.pt det1_new.json det2.json
python prep_hf.py table det1.json det2.json $BASE ; python prep_hf.py folds $BASE $ASSETS/rext2_folds.csv
python prep22.py train && python prep22.py ext && python prep22.py hf && python prep22.py test    # D
python prep21.py train && python prep21.py test && python prep21.py hf && python prep21.py hfS && python prep21.py ext   # C

# 訓練（需要支援 bfloat16 的 GPU；D 每個模型約 200 秒、C 約 295 秒（Modal L4 實測）；D：train20.py，C：train21.py）
DATA_DIR=.../data22/ DATA2_DIR=.../data22h/ OUT_DIR=.../ EXTSET=raptor,suas,ts,hfS$h LR=2e-4 SEED=$s FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny RH=128 ST=0 HFH=$h  python train20.py D${h}s${s} 8 full
DATA_DIR=$BASE/ DATA2_DIR=$BASE/ DATA21=.../data21/ OUT_DIR=.../ EXTSET=raptor,suas,ts,hfS$h LR=2e-4 SEED=$s FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny HFH=$h  python -I train21.py C${h}s${s} 8 full

# 推論（logit；D 用 data22/test_patch.npy，C 用 data21/test_win.npy 與 test_msk.npy）
python infer.py --kind D --weights retrain_D0s0_full.pt --patch data22/test_patch.npy --fmed data22/test_fmed.npy --out z.npy
python infer.py --kind C --weights retrain_C0s0_full.pt --patch data21/test_win.npy --mask data21/test_msk.npy --fmed data21/test_fmed.npy --out z.npy

# 與原分數比較
python compare_scores.py --orig ORIG_DIR --new NEW_DIR --test-meta assets/test_meta.csv --kind D --out result_D.json
```

`prep_hf.py det` 的灰階化方式兩批不同（用原結果核對出來的）：Plot_16 用 `cv2.imread(png,0)`，Plot_17、18 用 `cv2.cvtColor(..., BGR2GRAY)`，都再存成單通道 JPEG（品質 95）讀回；詳見該檔 docstring。

## 資料重建的核對結果（用比賽期間留下的資料逐位核對）

重訓前用本資料夾的程式從原始資料重建全部訓練資料，再和比賽期間留下的對照檔（原 `fmed` 陣列、原基礎 patch、原偵測結果）核對。對照檔不隨包（本包只附 `assets/` 的小檔），核對結果記在這裡：

| 資料 | 核對結果 |
|---|---|
| 外部 crop（sUAS、ThermoSolar、Raptor；舊色盤；`prep10.py ext`） | patch 與 fmed 共 6 個陣列，與原檔逐位相同 |
| 偵測器對 Plot_16（494 張） | 框與信心值與原偵測結果逐一相同 |
| 偵測器對 Plot_17、18 | 原偵測結果檔已不在；重跑後（灰階化改用 `cvtColor`，見上）HF 模組表 66,494 列，`frame、mi、y、ncell、group` 五欄與原表逐位相同，`hf_patch`（66,494×96×48）與 `hf_fmed` 與原檔逐位相同，`hfS0／hfS1` 的 `y、w` 與原檔相同 |
| D：官方 train 基礎小圖（`prep10.py train`） | 10,444 列、4 個變體：變體 0 逐位相同（10,444／10,444 列）；`exact=1` 的 9,907 列四個變體逐位相同，fmed 最大差 0；`exact=0` 的 537 列只有變體 0 相同（變體 1：像素相等比例 0.27、變體 2：0.73、變體 3：0.74） |
| D：官方 train（`prep22.py train`） | 重建的 fmed 與原 `data22/train_fmed.npy`：逐項相同比例 0.9978、最大差 1（差異都在 `exact=0` 那 537 列的變體 2、3；變體 0、1 全部相同；`exact=1` 的列全部相同）；變體 1 用 `train_ab.csv` 的 (a,b)（見上） |
| D：外部 crop 新色盤版（`prep22.py ext`） | 變體 0、2、3 與舊檔逐位相同；變體 1（新色盤）依設計不同；fmed 與原 `data22/*_fmed.npy` 逐位相同 |
| D：HF（`prep22.py hf`） | `hfS0／hfS1` 變體 0 與 fmed 與原檔逐位相同 |
| D：test（`prep22.py test`） | `test_fmed` 與原檔逐位相同；灰階列與舊 `test_patch` 相同，偽色列依設計不同（新色盤） |
| C：官方 train、test、HF、`hfS0／hfS1`（`prep21.py`） | 各 fmed 與原 `data21/*_fmed.npy` 逐位相同；C 的 HF 視窗（66,494×112×112）由重建的模組表產生 |

沒有逐位核對到的：D 的官方 train 變體 1（走新色盤那一版）的 patch 本身（原檔已刪，只能由 fmed 相同間接支持）；`exact=0` 那 24 張影像的變體 1～3（見上，與當時訓練用的小圖不同）；C 的外部視窗與官方 train／HF 視窗的像素內容（只核對 fmed）。

## 限制

- **重訓不是逐位相同**：12 個模型與原分數的差異見套件根目錄 `WEIGHTS.md` 第 6 節；對照基準是比賽期間「同一半邊、不同 seed」的差異（重訓與原分數的相關度高於這個基準，但不是 1）。原訓練在本機 RTX 5070 Ti，重訓在 Modal L4；torch 版本相同（2.10.0+cu128），GPU 型號與 cuDNN 路徑不同。
- 變體 1 的拉伸亂數是還原值，不是原亂數（見「官方 train 的基礎 patch」）；變體 0、2、3 用原資料的複本。
- 偵測器對 Plot_17、18 的原結果檔不在，是重跑；重跑的結果經模組表逐位核對相同，但這是「結果相同」而非「用了同一個檔」。
- `train20.py`、`train21.py` 的存檔 `meta` 原本寫入 `torch.__version__`（`TorchVersion` 物件，`weights_only=True` 讀不進來）；程式已改成 `str(...)`，隨包的 12 個權重已用同一個 state_dict 重新存檔（逐張量相同），所以隨包檔的 sha256 與訓練當下的檔不同（兩者都記在 `WEIGHTS.md`）。
- 權重是 fp16（`state_dict` 轉半精度）；載入後轉回 fp32 推論，與訓練當下的 fp32 輸出在 3,000 個 test 模組上最大差 0.1 以內（logit 標準差約 2.9）。
- 訓練的 `OUT_DIR`／`DATA_DIR`／`DATA2_DIR`／`DATA21` 要以 `/` 結尾（程式直接字串相接）。
