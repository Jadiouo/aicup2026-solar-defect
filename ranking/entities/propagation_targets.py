"""偽色跨幀傳播：由「高信心偽色 hotspot」所屬實體，挑出同實體其他幀的模組當傳播目標。

用途
  把底檔裡「集成分數（score_ens）全域名次 <= T 的偽色 hotspot」所屬的實體找出來，同實體內底檔不是
  hotspot 的模組就是傳播目標（只加不刪）。最終提交鏈用 T=300（sub88a／sub90a，300 個來源實體傳播）；
  T=600 與「全部來源」是當時用來量邊際精確率的對照層。
  本腳本只輸出目標清單，不改提交檔；套用到提交（panel → hotspot＋B 句）屬後處理。
輸入
  --base-labels  底檔 JSON（比賽期間為 sub86a_ctxEnt300；key＝影像路徑，值＝物件陣列，需有 label）
  --meta         crop 包 test_meta.parquet（image_key, obj_idx, is_color）
  --entities     entities_test_color.parquet（build_entities.py --split test --modality color）
  --scores       集成分數表 scores_ens.csv（image_key, obj_idx, score_ens）；來自 hotspot 分類器集成
  --tops         逗號分隔的 T 值，預設 300,600,all
輸出（--out）
  propagation_targets.csv：image_key, obj_idx, entity_new, tier（tier 值：t300、t600、all，包含關係為累進，
  即 t600 內含 t300 的目標）
指令範例
  python ranking/entities/propagation_targets.py --base-labels work/chain/sub86a_ctxEnt300.json \\
      --meta work/ranking/crop_pack/test_meta.parquet --entities work/ranking/entities/entities_test_color.parquet \\
      --scores assets/scores/scores_ens.csv
已知不確定性
  - 實體表串接可能把相鄰相似模組錯併；目標在 Public 上的批次精確率約 .40（T=300 的第一層），
    後續層更低（比賽期間的實驗紀錄，不隨包；數字依 Public 回報，推論）。
  - score_ens 缺 108 個灰階 forced 物件，不影響偽色。
"""
import argparse, json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--base-labels", required=True)
ap.add_argument("--meta", default="work/ranking/crop_pack/test_meta.parquet")
ap.add_argument("--entities", default="work/ranking/entities/entities_test_color.parquet")
ap.add_argument("--scores", default="assets/scores/scores_ens.csv")
ap.add_argument("--tops", default="300,600,all")
ap.add_argument("--out", default="work/ranking/entities/propagation_targets.csv")
a = ap.parse_args()

B = json.load(open(a.base_labels, encoding="utf-8"))
m = pd.read_parquet(a.meta); m = m[m.is_color == 1]
ent = pd.read_parquet(a.entities)
e = pd.read_csv(a.scores)
d = m.merge(ent, on=["image_key", "obj_idx"]).merge(e[["image_key", "obj_idx", "score_ens"]], on=["image_key", "obj_idx"], how="left")
d["hs"] = [B[k][i]["label"] == "hotspot" for k, i in zip(d.image_key, d.obj_idx)]
d["rk"] = d.score_ens.rank(ascending=False)
rows = []
for t in a.tops.split(","):
    src = d.hs if t == "all" else d.hs & (d.rk <= int(t))
    es = set(d[src].entity_new)
    tg = d[d.entity_new.isin(es) & ~d.hs]
    print("tier", t, "來源 hotspot", int(src.sum()), "目標", len(tg))
    for r in tg.itertuples():
        rows.append((r.image_key, int(r.obj_idx), int(r.entity_new), "all" if t == "all" else f"t{t}"))
out = pd.DataFrame(rows, columns=["image_key", "obj_idx", "entity_new", "tier"])
out.to_csv(a.out, index=False)
