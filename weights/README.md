---
license: agpl-3.0
language: zh
tags:
- solar-panel
- defect-detection
- thermal-imaging
- ultralytics
- timm
---

# weights/：權重總覽與下載

| 資料夾 | 內容 | 個數 | 大小 | 說明 |
|---|---|---|---|---|
| `detection/` | EO／IR 模組偵測器、crack 偵測器、EO 幾何模型（Ultralytics YOLO） | 10 | 0.39 GB | `detection/README.md` |
| `hotspot/` | 七個 hotspot 分類器（重訓）、自訓 CNN cnn_em（重訓）、F2A（重訓）、T4 初始權重與上下文 CNN（原檔） | 103 | 7.0 GB | `hotspot/README.md`、`SHA256SUMS` |
| `hotspot_branch/` | 第二、第三個 ConvNeXt-T 分類器（重訓各 6 個）與 YOLOv8s 模組偵測器（原檔） | 13 | 0.66 GB | `../WEIGHTS.md` 第 6 節、`SHA256SUMS` |
| `ranking/` | nnPU 與 RECT（FUSE 訊號） | 4 | 0.43 GB | `ranking/README.md` |

合計 130 個 `.pt`，約 8.4 GB。哪些是原檔、哪些是賽後重訓、重訓與原分數差多少，見程式碼根目錄的 [`WEIGHTS.md`](https://github.com/Jadiouo/aicup2026-solar-defect/blob/main/WEIGHTS.md)；訓練資料與第三方授權見 [`THIRD_PARTY.md`](https://github.com/Jadiouo/aicup2026-solar-defect/blob/main/THIRD_PARTY.md)。部分 hotspot 分類器的訓練資料含標示為非商業使用或授權不明的外部資料集，使用權重前請先看該檔第 4 節。

## 權重下載

權重檔不放在程式碼的版本庫裡（`.gitignore` 排除 `weights/**/*.pt`），請由下面的連結下載後放回 `weights/` 對應的子資料夾，保持資料夾結構不變。

- 權重：https://huggingface.co/LexHo/aicup2026-solar-defect-weights
- 程式碼與完整說明：https://github.com/Jadiouo/aicup2026-solar-defect

在程式碼的根目錄執行，會保持資料夾結構放進 `weights/`（約 8.4 GB）：

```bash
python -m pip install -U huggingface_hub
hf download LexHo/aicup2026-solar-defect-weights --local-dir weights
# 只要偵測器：hf download LexHo/aicup2026-solar-defect-weights --include "detection/*" --local-dir weights
```

下載後核對（在 `weights/` 資料夾內執行；全部檔案的 sha256 在 `weights/SHA256SUMS`）：

```bash
cd weights
sha256sum -c SHA256SUMS            # 每一行應顯示 OK；沒有下載的檔案會顯示 FAILED open or read
```

只想核對單一資料夾：進入該資料夾執行 `sha256sum -c SHA256SUMS`（`hotspot/`、`hotspot_branch/` 內各有一份）。

`.pt` 檔的載入格式：`orig_*.pt` 是純 `state_dict`；`retrain_*.pt` 與 `weights/hotspot_branch/` 內的檔案是 `{"state_dict": fp16, "meta": {...}}`，請用 `torch.load(path, weights_only=True)` 載入（細節見 `WEIGHTS.md`）。Ultralytics 權重用 `YOLO(path)` 載入。
