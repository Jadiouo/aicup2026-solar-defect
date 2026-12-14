# preprocess/：資料前處理

本資料夾自成一體（不引用 PKG 以外的路徑）。工作目錄一律是 PKG 根目錄；競賽資料集不隨附，請依下列位置放：

```
data/train/{EO,IR}/image/train_XXXX.jpg      官方訓練影像（EO 1920x1080、IR 640x512）
data/train/{EO,IR}/label/train_XXXX.json     官方 labelme 標註
data/test/{EO,IR}/image/test_XXX.jpg         官方測試影像
```

## 檔案

| 檔案 | 做什麼 | 輸入 | 輸出 |
|---|---|---|---|
| `restore_ir_pseudocolor.py` | 把偽色（調色盤）IR 還原成灰階 | IR 影像資料夾 | 還原後的 JPEG（quality 98） |
| `ir_palette_lut.npy` | 調色盤查找表（256x3，index 0 = 冷，255 = 熱），上面那支用 | — | — |
| `make_folds.py` | 5 折 StratifiedGroupKFold（近重複場景連成群，EO／IR 聯合） | `data/train` | `data/splits/folds.csv`、`fold_report.md` |
| `make_yolo_dataset.py` | labelme 轉 YOLO seg／obb 標註，並寫出每折影像清單 | `data/train`、`folds.csv` | `data/yolo/{EO,IR}_{seg,obb}/` |
| `reference/folds_used_for_submission.csv` | 提交所用的切分結果（1046 列：stem, fold, group_id, …） | — | 訓練偵測器時建議直接用它 |

## 1. 偽色紅外線還原

測試集 IR 有 200／696 張是偽色調色盤（紫 → 品紅 → 橘 → 黃 → 白，黑底），官方訓練集 IR 全是灰階。偵測模型只看過灰階，
所以推論前先把偽色圖還原成灰階（熱 = 亮）。

```bash
# 只輸出被還原的圖
python preprocess/restore_ir_pseudocolor.py write --src data/test/IR/image --dst work/ir_restored_only
# 偽色還原、灰階原樣複製（偵測推論用的完整 stage；detection/infer_raw_detections.py 的 --restore-pseudocolor 內建同樣流程）
python preprocess/restore_ir_pseudocolor.py write --src data/test/IR/image --dst work/ir_restored/IR --copy-gray
```

- 判斷是否彩色：色度 `max(R,G,B)-min(R,G,B) > 20` 的像素比例 > 0.02（實測彩色圖 >= 0.18，灰階圖 = 0，中間沒有圖），不看檔名。
- 還原：每個像素的顏色到 LUT 做最近鄰（KD-tree）反查，得到 0–255 的熱度。
- 重建 LUT（通常不需要，隨附的就是提交所用的）：
  ```bash
  python preprocess/restore_ir_pseudocolor.py build-lut --images data/test/IR/image --lut-out work/ir_palette_lut_rebuilt.npy
  ```
  統計來源是測試集 200 張彩色影像自己的顏色（逐灰階階層取 RGB 中位數、再輕微平滑），**只用影像、不用任何標註**。
  重建結果是否與隨附 LUT 逐位元相同：未驗證。
- 本檔是 `common/ir_normalize.py` 的複本，多一個 `--copy-gray` 與 `--lut-out` 選項。

## 2. 5 折切分

```bash
python preprocess/make_folds.py --data-root data --out-dir data/splits
```

- 官方訓練集 1046 組 EO／IR 有大量近重複場景（同一次拍攝連拍），隨機或連號切法會嚴重洩漏。
- 群組：EO、IR 各自縮圖後算 dHash（16x16），Hamming 距離 <= 16 連通；同編號 EO 與 IR 連在一起。
- 切分：`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`，分層 = 無／只有 crack／只有 hotspot／兩者皆有。
- 驗證：本套件已在 PKG 外的暫存位置重跑一次，輸出與 `reference/folds_used_for_submission.csv` **逐位元相同**
  （環境：scikit-learn 1.9.1、imagehash、Pillow）。換版本後若不同，以隨附參考檔為準。
- 提交所用偵測器皆以 fold != 4（866 組）訓練、fold == 4（180 組）驗證。

## 3. 轉 YOLO 格式

```bash
python preprocess/make_yolo_dataset.py --data-root data --folds-csv preprocess/reference/folds_used_for_submission.csv \
    --out-dir data/yolo --verify
```

- 類別：EO `{0: solar_panel, 1: crack}`；IR `{0: solar_panel, 1: hotspot}`。
- seg：多邊形頂點正規化並 clip 到 [0,1]；obb：`cv2.minAreaRect` 轉 4 角點。
- 影像用 symlink 指回 `data/train`，不複製。`--verify` 會核對物件數（EO 29,905、IR 26,701 個 shape，無略過）與 obb 對原
  polygon 的 IoU（中位數 0.982）；`--draw-checks DIR` 存疊圖範例。
- 本套件已在 PKG 外重跑，四個資料夾的 `labels/` 與比賽期間產物逐檔相同。

## 依賴

numpy、pandas、opencv-python、Pillow、scipy（KD-tree）、imagehash、scikit-learn；`--verify` 另需 shapely。
