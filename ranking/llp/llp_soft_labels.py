"""LLP 軟標籤：用 Public 提交方程式擬合出的每框機率 p，作為 CNN 自訓（selftrain.py --labels soft）的目標。

用途
  兩版（比賽期間的 softclean 與 softall）：
  clean  只用歷史提交前 48 列擬合（--rows 48），不含之後被 Public 判讀過的提交；最終提交鏈用的是這一版（softclean）。
  all    用前 54 列全部擬合（--rows 54）；比賽期間稱 softall，只用於比較。
  輸出每個節點的 p（P 版 LLP，乘以 TH=.92 縮放，float32，與節點表同列序）。
輸入  環境變數同 llp_model.py（LLP_PQ／LLP_H／LLP_M／LLP_OUT）；--rows 48 或 54
輸出  $LLP_OUT/p_clean48.npy（--rows 48）或 $LLP_OUT/p_all54.npy（--rows 54）
指令範例
  OMP_NUM_THREADS=4 python ranking/llp/llp_soft_labels.py --rows 48
  OMP_NUM_THREADS=4 python ranking/llp/llp_soft_labels.py --rows 54
已知不確定性
  - 讀 Public 排行榜成績（見 ranking/README.md「使用 Public 排行榜成績的部分」）；軟標籤的 CNN 因此間接依賴 Public 成績。
  - all 版在比賽期間由 r94 的 refit_next.py 以 llp2 版本擬合；本程式以 llp_model.py 的 fit 重寫，兩者模型相同，未做逐位元核對。
"""
import argparse, os, sys
import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument('--rows', type=int, choices=[48, 54], default=48)
args = ap.parse_args()
os.environ['LLP_NROWS'] = str(max(args.rows, 54))   # 載入 54 列（llp_model 的 S），訓練只用前 args.rows 列
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llp_model as L

o = {'P': 1}
th = L.fit(o, np.arange(args.rows)); q = L.unpack(th, o)
p = (torch.sigmoid(torch.where(L.C > 0, q['b'] + L.X @ q['w'], q['bg'] + L.GXn @ q['wg'])) * L.TH).numpy()
tag = 'clean48' if args.rows == 48 else 'all54'
np.save(f'{L.OUT}/p_{tag}.npy', p.astype(np.float32))
print('sum p color', float(p[L.col].sum()), 'n>.5', int((p[L.col] > .5).sum()), '->', f'{L.OUT}/p_{tag}.npy')
