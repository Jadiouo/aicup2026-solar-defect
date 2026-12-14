"""v10 評估共用：每幀前 k 選取、模組級 F1 = 2TP/(N+G)、幀/群 bootstrap（成對）。"""
import numpy as np, pandas as pd
from scipy.stats import rankdata

def pct(x):
    x = np.asarray(x, float); return rankdata(x) / len(x)

def topk_per_frame(frames, score, k=4, nmax=None):
    """回傳 bool 選取遮罩。frames: 每列的幀名；每幀分數最高的 k 個；nmax 時再取全域前 nmax。"""
    df = pd.DataFrame(dict(f=frames, s=score)); df['r'] = df.groupby('f').s.rank(ascending=False, method='first')
    sel = (df.r <= k).values
    if nmax is not None and sel.sum() > nmax:
        idx = np.where(sel)[0]; keep = idx[np.argsort(-df.s.values[idx])[:nmax]]; sel = np.zeros(len(df), bool); sel[keep] = True
    return sel

def frame_counts(frames, sel, y):
    """每幀 (N,TP,G)。回傳 (frame_ids, N, TP, G)"""
    df = pd.DataFrame(dict(f=frames, sel=sel.astype(int), tp=(sel & (y == 1)).astype(int), g=(y == 1).astype(int)))
    a = df.groupby('f').sum(); return a.index.values, a.sel.values, a.tp.values, a.g.values

def f1_from(N, TP, G): return 2 * TP.sum() / max(N.sum() + G.sum(), 1)

def boot_diff(cnts_a, cnts_b, cluster, B=2000, seed=0):
    """cnts_*: (N,TP,G) 陣列，列對齊；cluster: 每列的群標籤（幀或場景群）。成對 bootstrap：重抽群。回傳 (dF1, lo, hi, f1a, f1b)"""
    rng = np.random.default_rng(seed); cl = pd.factorize(cluster)[0]; nc = cl.max() + 1
    def agg(c): return np.stack([np.bincount(cl, weights=c[i], minlength=nc) for i in range(3)])
    A, Bm = agg(cnts_a), agg(cnts_b)
    f = lambda M, w: 2 * (M[1] * w).sum() / max(((M[0] + M[2]) * w).sum(), 1)
    w0 = np.ones(nc); d0 = f(Bm, w0) - f(A, w0); ds = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(float); ds.append(f(Bm, w) - f(A, w))
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), f(A, w0), f(Bm, w0)

def boot_single(cnts, cluster, B=2000, seed=0):
    rng = np.random.default_rng(seed); cl = pd.factorize(cluster)[0]; nc = cl.max() + 1
    M = np.stack([np.bincount(cl, weights=cnts[i], minlength=nc) for i in range(3)])
    f = lambda w: 2 * (M[1] * w).sum() / max(((M[0] + M[2]) * w).sum(), 1)
    d = [f(np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(float)) for _ in range(B)]
    return f(np.ones(nc)), np.percentile(d, 2.5), np.percentile(d, 97.5)
