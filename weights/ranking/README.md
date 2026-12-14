# weights/ranking：FUSE 成員的 CNN 權重

這四個檔是最終提交的 FUSE 排序訊號的成員（FUSE＝nnPU 與 RECT 兩個 CNN 的百分位等權平均，見 `ranking/README.md`）。
最終提交檔 `sub123_dcaColor12` 之所以加上 30 個 hotspot 分身框，就是依這四個權重在 test 偽色框上的分數排序（`ranking/fuse/`）。

| 檔名 | 原 run | 用途 | 大小（bytes） | sha256 |
|---|---|---|---|---|
| `nnpu_PU15_s0.pt` | PU15_s0 | nnPU（類先驗倍率 1.5），seed 0 | 111,366,239 | `7e527786a836fca11e9eb55359ffa0a8fa60286cdff58ac58c026a8864f0886d` |
| `nnpu_PU15_s1.pt` | PU15_s1 | nnPU（類先驗倍率 1.5），seed 1 | 111,366,239 | `83af604e89d221cfe79677f04055acba9a0e2c16fd83bf65d0b3a90577115f0c` |
| `rect_RECT_s0.pt` | RECT_s0 | 透視攤平 crop 輸入的 T4 配方，seed 0 | 111,366,239 | `2d789d5495f0771134080be730f15e36eb75bf0483b7c0311a2630d7dbbf9eb6` |
| `rect_RECT_s1.pt` | RECT_s1 | 透視攤平 crop 輸入的 T4 配方，seed 1 | 111,366,239 | `79021a19563a5c4eb5fe7b44d2c116fbf3706ebaffb8cec57ab482e60e2e5109` |

合計約 425 MB。

## 格式與用法

- 內容是 `torch.save(model.state_dict())`：timm `convnext_tiny`，分類頭 9 個輸出（`local_spot`、`cell`、`diode`、`whole_hot`、`vegetation`、`shadow`、`crack_break`、`soiling`、`other_anomaly`），輸入為單通道 112x112 crop 放大到 128，由程式複製成 3 通道。
- 建模型：`ranking/cnn/train_t4.py` 的 `make_model()`（需要 timm 與其預訓練權重的下載，只為建立架構，載入後會被本權重覆蓋）。
- 推論：`train_t4.py` 的 `predict(model, arr)` 與 `train_nnpu.py` 的 `predict2`；FUSE 取各頭的 `local_spot`（sigmoid 後的機率）。
- 輸入資料：PU15 吃 `ranking/cnn/build_crop_pack.py` 的 crop 包（norm=crop）；RECT 吃 `ranking/fuse/build_rect_pack.py` 的攤平包。
- 這四個權重在 test 27,536 個 IR 模組上的 `local_spot` 分數已存為 `assets/ranking/fuse_member_scores/<run>/test_scores.parquet`（`ranking/fuse/fuse_rank.py` 的預設輸入），不重新推論也能重現 FUSE。

## 訓練指令與超參數

兩個成員的訓練指令與超參數在 `ranking/fuse/train_nnpu.py`、`ranking/fuse/train_rect.py` 的檔頭，完整說明在 `ranking/README.md` 的「訓練指令」。
超參數出處：原 run 的 `train.log` 第一行（含完整 ARGS 與 CFG）與 `result.json`。重點：
`--epochs 20 --per_epoch 40960 --bs 128 --workers 4 --holdout_fold -1`（不留出，全部官方 train 加外部資料）、
lr 2e-4、wd 0.05、drop_path 0.1、warmup 5%、clip 1.0；PU15 另加 `--pu --pu_prior_mult 1.5`（π＝0.03292）；seed 0 與 1。

## 訓練環境

四個 run 都在本機一張 RTX 5070 Ti 上完成，torch 2.10.0+cu128；`train_time_s` 約 299 秒（PU15）、293 秒（RECT）。

## 限制

- 單次訓練、固定 seed，不保證逐位元重現；換 seed 排序會改變，因此 FUSE 用兩個 seed 平均。
- 這四個權重只用於 FUSE 排序。`ranking/` 裡其他 CNN（T4、F2A、ctx、自訓 cnn_em）的權重沒有隨包提供，只保留它們的測試分數（`assets/scores/`）。
