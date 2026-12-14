# training/hotspot_classifiers/：hotspot 分類器的訓練、重訓與核對

本資料夾放 hotspot 排序用的 ConvNeXt／DINOv2／ViT 分類器的訓練程式、賽後重訓的 Modal 啟動器，以及與原分數的核對程式與結果。
權重與差異量化見套件根目錄的 `WEIGHTS.md`、`weights/hotspot/README.md`；時間與硬體以最終報告的訓練時間表為準（下表「硬體與時間」欄抄自該表）。
所有指令都以套件根目錄（含 `README.md` 的那一層）為工作目錄，輸出預設放在 `work/` 底下。

## 1. 資料夾內容

| 路徑 | 內容 |
|---|---|
| `src/` | 七個熱斑分類器 b、c、d、cnx112、dino、dinob、vits 的訓練程式（比賽期間程式的逐字複本）與資料準備：`build_crops.py`、`build_test_crops.py`、`train_cnx.py`（b、d 的基本版）、`train_cnx_rt.py`＋`rt_aug.py`（c，偽色往返增強）、`train_gen.py`（cnx112、dino、dinob、vits）、`pseudo.npz`（d 的偽標籤正負列索引）、`decode_table.npy`、`ir_palette_lut.npy` |
| `modal_retrain_cls.py` | 在 Modal T4 重訓七個分類器（`--names b,c,d,cnx112,dino,dinob,vits`），存 fp16 權重並驗證 |
| `cnn_em/` | 自訓 CNN：`train_t4.py`（M0／M1 初始權重的訓練）、`selftrain_cnn2.py`（偽標籤自訓，交叉擬合）、`agg2.py`（聚合成 cnn_em；包內的整理版在 `ranking/cnn/`） |
| `modal_retrain_cnn.py` | 在 Modal T4 重訓 cnn_em 的 80 個模型（`--groups base,softclean,S3`），用上面 `cnn_em/` 的程式 |
| `f2a/`、`modal_retrain_f2a.py` | F2A_full_s0–s4（`train_r63.py` 與 Modal 啟動器；不在最終檔的選取鏈上） |
| `second_third_convnext/` | 第二、第三個 ConvNeXt-T 分類器（成績反推模型的特徵）在比賽期間用的原始腳本，保留供對照。**可執行、已整理、附權重的版本在 `training/hotspot_branch/`**（見該資料夾 `README.md`）；本資料夾的腳本仍寫著當時的子目錄名稱（`work/hotspot/v10` 等），不能直接在包內執行 |
| `compare_cls.py`、`compare_cnn.py`、`results/f2a/compare_f2a.py` | 重訓權重的分數與原分數的比較（只讀 npy、parquet，CPU） |
| `verify_original_weights.py`、`convert_original_fp16.py` | 原始權重（A 類）的 CPU fp32 核對與 fp16 轉檔 |
| `results/` | 已跑完的核對輸出（JSON、log）：`cls/`、`cnn_em/`、`f2a/`、`original/` |

## 2. 每個程式的輸入檔由誰產生

預設位置都可以用環境變數或參數覆寫（見各程式檔頭）。「不隨包」的檔案是比賽期間的輸出，重訓不需要；只有比較腳本才需要它們。

| 輸入檔（預設位置） | 用在 | 由誰產生 |
|---|---|---|
| `work/hotspot_classifiers/crops112.npz`（環境變數 `CROPS112`） | `modal_retrain_cls.py` | `python training/hotspot_classifiers/src/build_crops.py . work/hotspot_classifiers/crops112.npz`（第一個參數是含 `data/` 的根目錄）。需要 `data/train/IR`、`data/splits/folds.csv`（`preprocess/make_folds.py` 的輸出，或 `preprocess/reference/folds_used_for_submission.csv`）、外部資料 `data/external/raptor_infrared/extracted/InfraredSolarModules` 與 `data/external/suas_pv_fault/extracted/PV_Fault_Classification_Dataset`（來源見 `EXTERNAL.md`） |
| `work/hotspot_classifiers/test_crops112.npz`（`TEST_CROPS112`） | `modal_retrain_cls.py`、`compare_cls.py` | `PYTHONPATH=. python training/hotspot_classifiers/src/build_test_crops.py work/hotspot_classifiers/test_crops112.npz`。需要 `data/test/IR/image` 與 `work/chain/sub03_hs_C.json`（`python final/build_submission.py --to s02` 產生） |
| `work/ranking/crop_pack/{train_crop,ext_crop,test_crop,test_img}.npy`、`pack_meta.parquet`（`PACK`） | `modal_retrain_cnn.py`、`modal_retrain_f2a.py`、`cnn_em/`、`f2a/` | `python ranking/cnn/build_crop_pack.py {train,ext,test} --polys work/chain/sub48_best.json`（test 才需要 `--polys`），再 `python ranking/cnn/merge_pack_meta.py`；說明見 `ranking/cnn/build_crop_pack.py` 檔頭 |
| `work/ranking/nodes/nodes.parquet`（`NODES`；原流程稱 `nodes_aligned.parquet`，列序須與 crop 包 test 列序相同） | `modal_retrain_cnn.py`、`cnn_em/selftrain_cnn2.py` | `ranking/nodes/build_nodes.py`（說明見 `ranking/README.md` 第 2 節）。這份表需要歷史提交檔的 hotspot 標籤，見 `ranking/README.md` 第 1 節 |
| `work/ranking/llp/p_clean48.npy`（`P_CLEAN48`） | `modal_retrain_cnn.py` 的 softclean 組 | `python ranking/llp/llp_soft_labels.py --rows 48`。這一步用 Public 排行榜成績擬合（`ranking/README.md` 第 1 節），沒有那些成績時無法重做 |
| `work/ranking/runs/M0_s0/last.pt`、`M1_s0/last.pt`（`T4_RUNS`） | `modal_retrain_cnn.py`、`cnn_em/selftrain_cnn2.py` 的 base 與 softclean 組初始化 | `python ranking/cnn/train_t4.py --run M0_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960`（M1 加 `--norm img`）；或直接把 `weights/hotspot/orig_M0_s0.pt`、`orig_M1_s0.pt` 複製成這兩個路徑（兩者都是純 `state_dict`） |
| `work/ranking/crop_pack/r63_meta.parquet`（`R63_META`） | `modal_retrain_f2a.py`、`f2a/train_r63.py` | `python ranking/cnn/prep_f2a_meta.py --pack work/ranking/crop_pack --folds assets/ranking/folds_v2.csv --out work/ranking/crop_pack/r63_meta.parquet` |
| `assets/ranking/ext_keep_F2_full.npy`（`EXT_KEEP`） | `modal_retrain_f2a.py` | 隨包 |
| `work/ranking/weights/convnext_small.in12k_ft_in1k.safetensors` | `cnn_em/selftrain_cnn2.py` 的 S3 組（`--small_w`） | 自 Hugging Face（timm）下載 `convnext_small.in12k_ft_in1k`，sha256 `eb6f6171daa484fac5e74c28cba90de9328939c03ee96d7e163a0c421898280e` |
| `work/hotspot_classifiers/original/…`（`HSC_ORIG`、`ORIG_T4`、`ORIG_SCHOOL`、`ORIG_NNPU`） | `compare_cls.py`、`compare_cnn.py`、`results/f2a/compare_f2a.py`、`verify_original_weights.py` | **不隨包**：比賽期間在訓練機器上產生的原始 logits、原始 `.npy`、原始 `last.pt`。比較結果已存在 `results/` 內 |
| `assets/scores/nodes_phys.parquet`（`NODES_PHYS`） | `compare_cnn.py`、`cnn_em/agg2.py` | 隨包 |

## 2.1 各分類器的骨幹與預訓練權重

| 分類器 | 骨幹（建立方式） | 預訓練權重 |
|---|---|---|
| b、c、d | `timm.create_model("convnext_tiny", pretrained=True)`（`src/train_cnx.py`、`train_cnx_rt.py`） | timm 的 `convnext_tiny` 預設權重（最終報告記為 `convnext_tiny.in12k_ft_in1k`） |
| cnx112 | `convnext_tiny`，輸入 112（`src/train_gen.py`） | 同上 |
| dino、dinob | `vit_small_patch14_dinov2.lvd142m`、`vit_base_patch14_dinov2.lvd142m`，輸入 154 | timm／Meta AI DINOv2 權重 |
| vits | `vit_small_patch16_224.augreg_in21k_ft_in1k`，輸入 160 | timm 權重 |
| 自訓 CNN base、softclean | `timm.create_model("convnext_tiny")`，從 M0／M1 權重初始化 | M0／M1 為本隊訓練（`orig_M0_s0.pt`、`orig_M1_s0.pt`） |
| 自訓 CNN S3 | `convnext_small.in12k_ft_in1k` | timm 權重（Hugging Face `timm/convnext_small.in12k_ft_in1k`） |
| M0、M1、上下文 CNN、F2A、nnPU、RECT | `convnext_tiny`（9 個輸出頭；ctx 為 4 通道輸入） | timm 預設權重 |
| 第二、第三分類器 D、C | torchvision `convnext_tiny(IMAGENET1K_V1)` | torchvision 權重（`training/hotspot_branch/`） |

`src/train_gen.py` 的設定表還列了 `effb2`、`effb2b`、`res50`（`efficientnet_b2`、`resnet50.a1_in1k`）：比賽期間試過，驗證時不穩定，沒有進最終集成，本包沒有它們的權重。

## 3. 指令與預期輸出

先在 Modal 登入（`modal setup`；本包不含任何帳號或 token）。Modal 啟動器的映像會自己安裝 torch／timm 版本（寫在各檔 `pip_install` 內：七個分類器 torch 2.8.0、timm 1.0.20；cnn_em 與 F2A torch 2.6.0、timm 1.0.30）。

```bash
# (1) 七個分類器（每個家族 seed 0、1）。輸出：work/hotspot_classifiers/retrain_out/<name>_test_logits.npy、<name>_result.json；權重存在 Modal 儲存空間（檔名 <name>_s<seed>.pt），需自行下載
modal run training/hotspot_classifiers/modal_retrain_cls.py --names b,c,d,cnx112,dino,dinob,vits
# (2) cnn_em 的 80 個模型（三組各一個 T4 容器並行）
modal run training/hotspot_classifiers/modal_retrain_cnn.py --groups base,softclean,S3
# (3) F2A（選用）
modal run training/hotspot_classifiers/modal_retrain_f2a.py --seeds 0,1,2,3,4
# (4) 與原分數比較（需要不隨包的原始輸出，見上表）
python training/hotspot_classifiers/compare_cls.py work/hotspot_classifiers/retrain_out work/hotspot_classifiers/retrain_out/compare_cls.json
python training/hotspot_classifiers/compare_cnn.py <重訓 npy 根目錄> work/hotspot_classifiers/retrain_out/compare_cnn.json
```

| 項目 | 硬體與時間（比賽期間與賽後重訓的紀錄） |
|---|---|
| 七個分類器重訓（Modal T4） | 每種子約 121–431 秒（b 142／121、c 182／166、d 196／166、cnx112 331／332、dino 200／193、dinob 411／403、vits 179／174；逐項見 `WEIGHTS.md` 第 2 節） |
| cnn_em 80 個重訓（Modal T4） | 每個約 50–84 秒（base、softclean 約 50 秒，S3 約 80–84 秒）；三組並行 |
| F2A 重訓（Modal T4） | 每個約 1,160–1,190 秒 |
| 原始訓練（參考） | M0／M1 各約 530 秒、上下文 CNN 各約 945 秒、自訓 CNN 120 個共 4.78 小時（學校 RTX 8000-12Q） |

## 4. 已實測與未實測

- 已實測（賽後重訓時各跑一次完整流程，輸出與差異在 `results/` 與 `WEIGHTS.md`）：`modal_retrain_cls.py` 全部七個家族、`modal_retrain_cnn.py` 三組、`modal_retrain_f2a.py` 五個 seed、`compare_*.py`、`verify_original_weights.py`、`convert_original_fp16.py`。
- **本次整理（把預設路徑改成包內路徑）後沒有重新執行**上列需要 Modal 或原始輸出的程式；改動只有路徑與註解，訓練迴圈、超參數與門檻沒有動。`python -m compileall` 與 `--help`／import 的檢查結果記在最終回報。
- 從資料到權重的整條鏈（`build_crops.py` → `modal_retrain_cls.py` → 推論 → 後處理）**沒有從頭到尾連續跑過**：重訓當時的 crop 資料檔是比賽期間產生的，不是由本包的 `build_crops.py` 重建的；`build_crops.py` 與比賽期間版本是否產生逐位元相同的 `crops112.npz`：未驗證。
- 第二、第三個 ConvNeXt-T 分類器的重訓與核對見 `training/hotspot_branch/`，不在本資料夾。
