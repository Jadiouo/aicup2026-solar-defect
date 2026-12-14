"""重新推論的 cnn_em 原始分數（ranking/infer_scores.py --family cnnem 的輸出）與 assets/scores/nodes_cnn*.parquet 比對；不覆寫 assets。
聚合規則同 training/hotspot_classifiers/cnn_em/agg2.py：每個 variant 對 seed 取平均；有訓練標籤的節點取其 fold 的 held-out 模型，其餘取 5 折平均。
用法：python ranking/compare_cnnem_raw.py work/infer/scores_raw/cnnem_raw assets/scores work/ranking/crop_pack/test_meta.parquet [輸出 csv]"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
RAW, A, META = sys.argv[1:4]
OUTCSV = sys.argv[4] if len(sys.argv) > 4 else 'work/infer/cnnem_compare.csv'
d = pd.read_parquet(f'{A}/nodes_cnn.parquet'); s3 = pd.read_parquet(f'{A}/nodes_cnn_s3.parquet'); sc = pd.read_parquet(f'{A}/nodes_cnn_softclean.parquet')
meta = pd.read_parquet(META).sort_values('offset').reset_index(drop=True)
print('node order same as crop pack:', (meta.image_key.values == d.image_key.values).all() and (meta.obj_idx.values == d.obj_idx.values).all())
fold = d.fold.values; N = len(d)
def build(labtag, v, seeds, lab):
    S = np.zeros((5, N))
    for f in range(5):
        S[f] = np.mean([np.load(f'{RAW}/s_{labtag}_{v}_s{s}_f{f}.npy') for s in seeds], 0)
    out = S.mean(0)
    for f in range(5):
        m = (fold == f) & lab; out[m] = S[f][m]
    return out
hard = (d.pl.values >= 0); soft = (d.is_color.values == 1)
res = {}
cases = [('hard', 'crop_m0', [0, 1], hard, d, 'score_crop_m0'), ('hard', 'img_m1', [0, 1], hard, d, 'score_img_m1'),
         ('hard', 'small_crop_in', [0, 1, 2], hard, s3, 'score_hard_small_crop_in'), ('hard', 'small_img_in', [0, 1, 2], hard, s3, 'score_hard_small_img_in'),
         ('softclean', 'crop_m0', [0, 1, 2], soft, sc, 'score_softclean_crop_m0'), ('softclean', 'img_m1', [0, 1, 2], soft, sc, 'score_softclean_img_m1')]
rows = []
for lt, v, seeds, lab, ref, col in cases:
    try:
        n = build(lt, v, seeds, lab)
    except FileNotFoundError as e:
        print('missing', lt, v, e); continue
    o = ref[col].values
    rows.append((col, float(np.abs(n - o).max()), float(np.abs(n - o).mean()), float(spearmanr(n, o)[0]), float(np.corrcoef(n, o)[0, 1])))
    res[col] = n
    print(col, 'max|d| %.3f mean|d| %.4f spearman %.4f pearson %.4f' % rows[-1][1:], flush=True)
# 最終檔用的 cnn_em（final 版）：各 variant 的平均，再依 entity 取平均；與 nodes_cnn_s3 的 cnn_em 比較前 N 名重疊
base = np.mean([res['score_crop_m0'], res['score_img_m1']], 0) if 'score_crop_m0' in res else None
if 'score_hard_small_crop_in' in res:
    s3n = np.mean([res['score_hard_small_crop_in'], res['score_hard_small_img_in']], 0)
    e = d.entity_new.values
    cn = pd.Series(s3n).groupby(e).transform('mean').values
    o = s3['score'].values; print('S3 組 score 與 assets score 的 spearman', spearmanr(s3n, o)[0])
    oc = s3['cnn_em'].values
    print('S3 組 cnn_em 重算 vs assets: spearman %.4f, top1000 overlap %d' % (spearmanr(cn, oc)[0], len(set(np.argsort(-cn)[:1000]) & set(np.argsort(-oc)[:1000]))))
pd.DataFrame(rows, columns=['column', 'max_abs', 'mean_abs', 'spearman', 'pearson']).to_csv(OUTCSV, index=False)
