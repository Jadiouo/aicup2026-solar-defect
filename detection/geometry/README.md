# detection/geometry/：EO 單類模組幾何模型與 crack 物件

提交檔內全部 54 個 crack 物件（EO）的位置，是這一條管線產生的：crack 偵測器（`detection/crack/`）找出裂痕遮罩，
本資料夾的單類模組幾何模型找出每一片模組的四邊形，再把遮罩對到「同一片模組」，輸出該模組的四邊形當 crack 的 polygon。
IR 端沒有用到這條管線（`finalIR` 幾何模型沒有進最終檔，所以不收）。

```
data/train/EO ─ make_geo_dataset.py ─> train_geometry.py ─> weights/detection/eo_geometry_seg.pt
data/test/EO  ─ infer_geometry.py ─> work/geometry/test_finalEO.json（原始多邊形，conf>=0.05）
              ─ build_eo_modules.py ─> work/geometry/eo_modules_v2.json、eo_modules_v3.json
crack_raw_1280.json（detection/crack/infer_crack.py）
              ─ crack_from_modules.py ─> work/intermediate/crack54.json（54 個 crack 物件）
```

| 檔案 | 做什麼 | 輸入 | 輸出 |
|---|---|---|---|
| `make_geo_dataset.py` | 官方 EO 訓練影像縮成 1280x720，所有 shape 標成類別 0（單類「模組」） | `data/train/EO` | `work/geometry/ds/EO1280/` |
| `train_geometry.py` | 訓練 YOLO11s-seg（全部 1046 張，約 1 小時） | 上列資料集 | `weights/detection/eo_geometry_seg.pt` |
| `infer_geometry.py` | 測試集 EO 原始解析度推論，imgsz 1920、conf 0.05 | 權重、`data/test/EO/image` | `work/geometry/test_finalEO.json` |
| `build_eo_modules.py` | 剪掉黑區、取最大連通塊的凸包，擬合四邊形並做 NMS：v2 是 minAreaRect，v3 是面積 >= 4000 px 者改用外包四邊形 | 原始預測、測試 EO 影像（讀像素） | `work/geometry/eo_modules_v{2,3}.json` |
| `crack_from_modules.py` | crack 遮罩與 v2 模組 IoU >= 0.3 者配對，模組分數（最高 conf）>= 0.7 的模組判為 crack，points 換成同序號的 v3 四邊形，reason 用固定 crack 句 | `assets/raw_detections/crack_raw_1280.json`、v2、v3 | `work/intermediate/crack54.json` |

## 驗證（已實際執行，CPU）

- 以隨包的原始預測 `assets/raw_detections/geometry_eo_raw.json` 與測試 EO 影像跑 `build_eo_modules.py`：696 張影像的 v2、v3 四邊形，與比賽期間產物逐框、逐座標相同（696/696 張，35,758 個模組）。
- 以 `crack_raw_1280.json` 跑 `crack_from_modules.py`：得到 54 個 crack、53 張影像，輸出檔與比賽期間的 54 個 crack 檔逐位元相同。
- `final/build_submission.py` 的 s13b、s13c 兩步執行這兩個腳本，s14 讀它的輸出。

## 設定與來源

- 幾何模型：YOLO11s-seg（預訓練 `yolo11s-seg.pt`，Ultralytics 官方下載，不隨包），單類，imgsz 1280，batch 4，time 1.0 小時，AdamW lr0 0.002，seed 0，AMP，flipud 0.5、fliplr 0.5、close_mosaic 5，val=False；Ultralytics 8.4.197 訓練（權重內嵌的 `train_args`）。本機 RTX 5070 Ti，約 3,690 秒。
- `weights/detection/eo_geometry_seg.pt` sha256 `34bed999a2d16c9735d4456883f39e931f33288fe6fae1ce51e82dcb0ea30141`。
- 隨包的 `geometry_eo_raw.json` 是上述權重在本機 GPU（FP16，imgsz 1920）的輸出；重新推論的框數與低分框可能有微小差異，要逐位元重現請用隨包檔。
- 與比賽期間程式的對應：`build_eo_modules.py` 只保留 EO、conf 0.25、NMS 0.5、rect 與 hyb4000 兩種擬合，邏輯未改；`crack_from_modules.py` 是比賽期間評估程式的 `assign()` 與組檔程式的 crack 段；`make_geo_dataset.py`、`train_geometry.py`、`infer_geometry.py` 是比賽期間資料準備、訓練與推論程式的整理版（原程式不隨包）。
- 未驗證：`make_geo_dataset.py` 與 `train_geometry.py` 沒有重新執行過（沒有 GPU 時間）；資料集部分與原程式的差別是只做 EO、直接讀 labelme JSON。
- crack 偵測器 `weights/detection/eo_crack_seg.pt` 的訓練與推論見 `detection/README.md`。
