"""FUSE 分數：nnPU（PU15）與 RECT 兩個 CNN 的百分位等權平均，只在偽色（is_color）框內排名。

用途
  FUSE ＝ 0.5·pct(mean(PU15_s0, PU15_s1)) + 0.5·pct(mean(RECT_s0, RECT_s1))
  其中 mean 是兩個 seed 的 local_spot 機率平均，pct 是在「偽色框」集合內的百分位排名（rank(pct=True)，平均名次）。
  灰階框不排名（欄位 FUSE 為 NaN）。本程式也輸出平均後的 PU15m、RECTm，供 select_fuse_pool.py 當同分打破用。
輸入
  --runs-dir  含 PU15_s0、PU15_s1、RECT_s0、RECT_s1 四個資料夾，每個有 test_scores.parquet（image_key, obj_idx, local_spot, …）
              預設 assets/ranking/fuse_member_scores（發布的分數）；重新訓練後改指到 work/ranking/runs
  --nodes     節點表（取 is_color），預設 assets/scores/nodes_phys.parquet
輸出  --out/fuse_scores.parquet（image_key, obj_idx, is_c, PU15m, RECTm, FUSE）
指令範例  python ranking/fuse/fuse_rank.py
已知不確定性
  - 發布的 test_scores.parquet 來自 4 個訓練 run（本機 GPU，單次訓練，不保證可重現）；程式本身是確定性的。
  - 公式出處：比賽期間的評估腳本（不隨包），本檔的 fuse() 是其逐項重寫。
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--runs-dir', default='assets/ranking/fuse_member_scores')
ap.add_argument('--nodes', default='assets/scores/nodes_phys.parquet')
ap.add_argument('--out', default='work/ranking/fuse')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

nodes = pd.read_parquet(a.nodes, columns=['image_key', 'obj_idx', 'is_color'])
nodes['obj_idx'] = nodes.obj_idx.astype(int)
D = nodes.copy()
for n in ('PU15', 'RECT'):
    for s in (0, 1):
        sc = pd.read_parquet(f'{a.runs_dir}/{n}_s{s}/test_scores.parquet', columns=['image_key', 'obj_idx', 'local_spot'])
        sc['obj_idx'] = sc.obj_idx.astype(int)
        D = D.merge(sc.rename(columns={'local_spot': f'{n}_s{s}'}), on=['image_key', 'obj_idx'], validate='1:1')
D['is_c'] = D.is_color.values == 1
col = D.is_c.values
pct = lambda x: pd.Series(np.where(col, x, np.nan)).rank(pct=True).values
D['PU15m'] = 0.5 * (D.PU15_s0 + D.PU15_s1).values
D['RECTm'] = 0.5 * (D.RECT_s0 + D.RECT_s1).values
D['FUSE'] = 0.5 * pct(D.PU15m.values) + 0.5 * pct(D.RECTm.values)
D[['image_key', 'obj_idx', 'is_c', 'PU15m', 'RECTm', 'FUSE']].to_parquet(f'{a.out}/fuse_scores.parquet', index=False)
print('偽色框', int(col.sum()), 'FUSE 範圍', float(np.nanmin(D.FUSE)), float(np.nanmax(D.FUSE)))
