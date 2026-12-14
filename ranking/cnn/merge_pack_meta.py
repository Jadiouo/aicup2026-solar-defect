"""把 build_crop_pack.py 的 train／ext／test 三份 meta 合併成 pack_meta.parquet，並印出數量與檢查。

用途
  train_t4.py、train_f2a.py、selftrain.py 等都從 pack_meta.parquet 讀列序（split＋offset 對應 {split}_crop.npy 的列）。
輸入  --pack  build_crop_pack.py 的輸出資料夾（含 train_meta、ext_meta、test_meta）
輸出  --pack/pack_meta.parquet
指令範例  python ranking/cnn/merge_pack_meta.py --pack work/ranking/crop_pack
記錄的數量（建包時的記錄）：train 26,701、ext 115,602、test 27,536；ok=0 為 0 筆。
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--pack", default="work/ranking/crop_pack"); a = ap.parse_args()
m = pd.concat([pd.read_parquet(f"{a.pack}/{s}_meta.parquet") for s in ("train", "ext", "test")], ignore_index=True)
m.to_parquet(f"{a.pack}/pack_meta.parquet", index=False)
print(m.groupby("split").size().to_string())
print("ok=0 筆數:", m.groupby("split").ok.apply(lambda s: int((s == 0).sum())).to_dict())
print("img_norm_fallback=1:", m.groupby("split").img_norm_fallback.sum().to_dict())
t = m[m.split == "test"]
print("test entity_id(v2)對到:", int((t.entity_id >= 0).sum()), "/", len(t), " entity_id_v3(僅偽色圖):", int((t.entity_id_v3 >= 0).sum()), " test is_color 物件:", int((t.is_color == 1).sum()))
