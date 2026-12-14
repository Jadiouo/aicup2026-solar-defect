"""FUSE 候選池與前 30 名：從「Public 影像內、底檔沒選成 hotspot、從沒被選過、舊分數 >= .5」的池裡取 FUSE 最高的 30 個偽色框。

用途
  最終提交檔 sub123 裡，這 30 個框被加上 hotspot 標籤（同時保留原 panel 物件，稱「分身」）。選取全由程式規則決定：
  池   ＝ fuse_pool_candidates.csv 中 bt ∈ {b2,b3}、sel_base==0（底檔 sub117g 沒選成 hotspot）、sel102b==0（從沒被
         sub102b 選過）、score_old >= .5（自訓 CNN 的舊分數）的偽色框（共 98 個；b2、b3 是 Public 判讀出的影像批次）。
  排序 ＝ FUSE 降冪 → PU15m 降冪 → RECTm 降冪 → image_key 升冪 → obj_idx 升冪（固定的同分打破規則），取前 K（預設 30）。
  輸出 plan JSON（格式同 assets/public_dependent/hotspot_twins_fuse30.json：一個 group H1，op=H，select.objects 為
  image_key＋obj_idx；obj_idx 為偵測基準（sub48）的 IR 物件序號，後處理再對位到最終提交檔的物件）。
輸入
  --fuse    fuse_rank.py 的輸出 fuse_scores.parquet
  --pool    assets/ranking/fuse_pool_candidates.csv（欄 image_key, obj_idx, bt, sel_base, sel102b, score_old）
輸出  --out/fuse_pool_top30.csv（rank, image_key, obj_idx, FUSE, PU15m, RECTm, bt）、--out/fuse_pool_top30.json
指令範例  python ranking/fuse/select_fuse_pool.py
已知不確定性
  - 池的定義（b2／b3、sel_base、sel102b）來自 Public 排行榜的判讀（影像是否在 Public、哪些框曾被選），
    屬於「使用 Public 排行榜成績的部分」（見 ranking/README.md）；fuse_pool_candidates.csv 是發布的結果表。
  - 比賽期間另有「推廣到不在 Public 影像」的規則，最終提交沒有使用，本檔不含。
  - 預期前 30 與 assets/public_dependent/hotspot_twins_fuse30.json 相同（本包未在此環境重跑核對，推論）。
"""
import argparse, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--fuse', default='work/ranking/fuse/fuse_scores.parquet')
ap.add_argument('--pool', default='assets/ranking/fuse_pool_candidates.csv')
ap.add_argument('--k', type=int, default=30)
ap.add_argument('--out', default='work/ranking/fuse')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

f = pd.read_parquet(a.fuse); f['obj_idx'] = f.obj_idx.astype(int)
p = pd.read_csv(a.pool)
pool = p[(p.sel_base == 0) & (p.sel102b == 0) & (p.score_old >= .5) & p.bt.isin(['b2', 'b3'])]
pool = pool.merge(f[['image_key', 'obj_idx', 'FUSE', 'PU15m', 'RECTm']], on=['image_key', 'obj_idx'], validate='1:1')
print('池大小', len(pool))
top = pool.sort_values(['FUSE', 'PU15m', 'RECTm', 'image_key', 'obj_idx'], ascending=[False, False, False, True, True], kind='mergesort').head(a.k).copy()
top.insert(0, 'rank', range(1, len(top) + 1))
top[['rank', 'image_key', 'obj_idx', 'FUSE', 'PU15m', 'RECTm', 'bt']].to_csv(f'{a.out}/fuse_pool_top30.csv', index=False)
plan = {'description': f'FUSE 排序前 {a.k} 框（Public 影像內、底檔沒選成 hotspot 的偽色框）加 hotspot 分身',
        'groups': [{'id': 'H1', 'op': 'H', 'select': {'objects': [{'image_key': r.image_key, 'obj_idx': int(r.obj_idx)} for r in top.itertuples()]}}]}
json.dump(plan, open(f'{a.out}/fuse_pool_top30.json', 'w'), indent=1, ensure_ascii=False)
print('第 30、31 名 FUSE', float(top.FUSE.iloc[-1]))
