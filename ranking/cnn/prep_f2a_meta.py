"""F2A 訓練用的輔助表 r63_meta.parquet：逐列對齊 pack_meta 的 split／offset。

用途
  train_f2a.py 需要每列的官方拍攝組（group，僅 train）、模組對比量 cn、高對比未標旗標（hc_unl）、外部 local_spot 正例旗標。
  欄位：split, offset, group, cn, hc_unl（cn >= 0.26776 且非熱斑）, is_hot, ext_lsp, source, def_group, ok。
輸入  --pack crop 包資料夾（pack_meta.parquet）；--folds assets/ranking/folds_v2.csv（欄 stem, official_group）
輸出  --out  r63_meta.parquet
指令範例  python ranking/cnn/prep_f2a_meta.py --pack work/ranking/crop_pack --folds assets/ranking/folds_v2.csv --out work/ranking/crop_pack/r63_meta.parquet
已知不確定性  THR=0.26776 是「已標熱斑 cn 的第 10 百分位」，比賽期間預先寫死（s5_label 實驗）。
"""
import argparse, pandas as pd, numpy as np
THR = 0.26776  # s5_label：已標熱斑 cn 的第 10 百分位（預先寫死）
ap = argparse.ArgumentParser(); ap.add_argument("--pack"); ap.add_argument("--folds"); ap.add_argument("--out"); a = ap.parse_args()
m = pd.read_parquet(f"{a.pack}/pack_meta.parquet")
f = pd.read_csv(a.folds)[["stem", "official_group"]]
m["stem"] = m.image_key.str.extract(r"([^/]+)\.jpg$")[0]
tr = m.split == "train"
m = m.merge(f, on="stem", how="left")
m["group"] = np.where(tr, m.official_group, "")
assert m.loc[tr, "group"].ne("").all() and m.loc[tr, "group"].notna().all()
m["cn"] = (m.g_max - m.g_median) / (m.img_hi - m.img_lo)
m["is_hot"] = ((m.split == "train") & (m.is_hotspot == 1)).astype(int)
m["hc_unl"] = ((m.split == "train") & (m.is_hotspot == 0) & (m.cn >= THR)).astype(int)
m["ext_lsp"] = ((m.split == "ext") & (m.def_group == "local_spot")).astype(int)
out = m[["split", "offset", "group", "cn", "is_hot", "hc_unl", "ext_lsp", "source", "def_group", "ok"]]
out.to_parquet(a.out)
t = out[out.split == "train"]
print(t.groupby("group").agg(n=("is_hot", "size"), hot=("is_hot", "sum"), hc=("hc_unl", "sum")))
print("ext local_spot positives by source:\n", out[out.ext_lsp == 1].groupby("source").size())
print("train rows", len(t), "ok==0:", (t.ok == 0).sum())
