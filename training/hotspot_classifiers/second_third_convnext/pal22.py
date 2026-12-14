"""A: 新色盤。從 test 偽色像素統計（pix22.npz，gather22.py）擬合主曲線，兩端外推讓端點不成為吸附點，弧長參數化成 256 階。
輸出 palette_fit22.npy（256x3 float32 BGR，與 palette_fit.npy 同格式）、palette22.log。不改 common.py / palette_fit.npy。
函式：lut_fit22()、pseudo_to_gray_v22(bgr,mask)、gray_to_pseudo_v22(gray,quality) —— 同 common.py 的 v2 版，只換色盤。"""
import sys, os
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
R = './'; V = R + 'work/hotspot/v22/'
def resample(C, step=1.0):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step); return np.stack([np.interp(s, seg, C[:, c]) for c in range(3)], 1).astype(np.float32)
def extend(C, e, k=30):
    """沿端點切線（最後 k 個節點的方向）外推 e 個節點（1 單位間距）"""
    t1 = C[-1] - C[-1 - k]; t1 /= np.linalg.norm(t1) + 1e-9; t0 = C[0] - C[k]; t0 /= np.linalg.norm(t0) + 1e-9
    top = C[-1] + np.arange(1, e + 1)[:, None] * t1; bot = C[0] + np.arange(1, e + 1)[:, None] * t0
    return np.clip(np.concatenate([bot[::-1], C, top]), 0, 255).astype(np.float32)   # 外推點夾在 RGB 立方體內（無夾制時白端切線外推出立方體，把曲線拖歪，見 notes）
def init_curve(P, sigma=2.0, mincnt=30):
    """初始曲線：像素亮度 Y（BT.601，P 為 BGR）每一整數階取 RGB 中位數、平滑。純像素統計，不手動挑點；Y 沿曲線單調（由構造）。"""
    Y = (0.114 * P[:, 0] + 0.587 * P[:, 1] + 0.299 * P[:, 2]); b = np.round(Y).astype(int); ok = np.bincount(b, minlength=256) >= mincnt
    lv = np.where(ok)[0]; med = np.stack([[np.median(P[b == l, c]) for l in lv] for c in range(3)], 1).astype(np.float32)
    return gaussian_filter1d(med, sigma, axis=0, mode='nearest')
def fit(P, C0, iters=40, width=8.0, ext=80, mincnt=30, sigma=1.5, log=print):
    """P: (n,3) RGB 或 BGR 的像素（顏色空間與 C0 一致）。回傳弧長 1 單位間距的曲線。"""
    u, cnt = np.unique(P.astype(np.uint8), axis=0, return_counts=True); u = u.astype(np.float32); log(f'unique colours {len(u)} of {len(P)}')
    C = resample(C0.astype(np.float32))
    for it in range(iters):
        E = extend(C, ext); t = cKDTree(E); d, j = t.query(u, workers=4)
        b = (j // int(width)).astype(int); nb = b.max() + 1
        w = np.bincount(b, weights=cnt, minlength=nb); M = np.stack([np.bincount(b, weights=cnt * u[:, c], minlength=nb) / np.maximum(w, 1) for c in range(3)], 1)
        good = np.where(w >= mincnt)[0]; lo, hi = good.min(), good.max(); idx = np.arange(lo, hi + 1)
        M = np.stack([np.interp(idx, good, M[good, c]) for c in range(3)], 1)
        M = gaussian_filter1d(M, sigma, axis=0, mode='nearest')
        Cn = resample(M, 1.0)
        e = float(np.average(d, weights=cnt)); L0 = len(C); C = Cn
        if it % 5 == 0 or it == iters - 1: log(f'iter {it} err {e:.3f} bins {lo}-{hi} of {nb} curve length {len(C)}')
    return C
def to_256(C):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s = np.linspace(0, seg[-1], 256)
    return np.stack([np.interp(s, seg, C[:, c]) for c in range(3)], 1).astype(np.float32)
# ---- 使用端（同 common.py 的 v2 函式，只換色盤） ----
_PAL = None; _TREE = None
def lut_fit22():
    global _PAL
    if _PAL is None: _PAL = np.load(R + 'work/hotspot/v22/palette_fit22.npy')
    return _PAL
def pseudo_to_gray_v22(bgr, mask=None):
    global _TREE
    if _TREE is None: _TREE = cKDTree(lut_fit22())
    if mask is None: mask = bgr.max(2) > 10
    g = np.zeros(bgr.shape[:2], np.uint8); rec = np.zeros_like(bgr)
    idx = _TREE.query(bgr[mask].astype(np.float32), workers=4)[1]
    g[mask] = idx.astype(np.uint8); rec[mask] = np.clip(lut_fit22()[idx], 0, 255).astype(np.uint8)
    return g, rec, mask
def gray_to_pseudo_v22(gray, quality=95):
    m = gray > 0; col = np.zeros((*gray.shape, 3), np.uint8); col[m] = np.clip(lut_fit22()[gray[m]], 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1), m
if __name__ == '__main__':
    lf = open(V + 'palette22.log', 'w')
    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); lf.write(s + '\n'); lf.flush()
    Z = np.load(V + 'pix22.npz'); P = Z['P']                      # BGR uint8
    C0 = init_curve(P); log('Y-median curve nodes', len(C0), 'top RGB', C0[-1][::-1].round(0).tolist(), 'bottom RGB', C0[0][::-1].round(0).tolist())
    # 主曲線迭代 fit()（兩端外推）在低端（<1% 像素、雜訊大）不穩，曲線長度持續增長並折返（見 notes/hotspot_v22.md「A 的過程」），改用亮度 Y 分階中位數曲線本身（單調、純像素統計）
    C = C0; L = to_256(resample(C, 0.25)); np.save(V + 'palette_fit22.npy', L); np.save(V + 'curve22_fine.npy', C0)
    log('top idx 255 RGB', L[255][::-1].round(1).tolist(), ' arc length', len(C))
    for i in (0, 1, 2, 5, 10, 20, 40, 80, 120, 160, 200, 230, 240, 245, 250, 255): log('idx', i, 'RGB', L[i][::-1].round(0).tolist())
