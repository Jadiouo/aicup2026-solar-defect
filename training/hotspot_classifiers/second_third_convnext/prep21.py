"""v21 鄰居脈絡輸入重切。用法: python prep21.py train|test|hf|hfS|ext   （輸出 data21/）
每個模組：以 minAreaRect（長邊直立）為中心，兩邊各外擴到 3 倍邊長（CTX=3.0）的視窗，warpAffine（框外常數 0 = 官方框外填黑），
縮成 112x112 uint8；另存本模組遮罩（多邊形經同一 warp，最近鄰，0/1）。
做法出處：視窗 3 倍、minAreaRect 長邊直立、warpAffine、112x112、遮罩通道，參考 ranking/cnn/build_ctx_pack.py（參考用）；
本檔為自寫，不含舊專案權重/資料。不同處：視窗存原始亮度（不預拉伸，拉伸留給 train21 的 make_input，以便沿用光度增強）；
變體（灰階/擬合色盤/INFERNO/iron）沿用 v10 prep10 的整幀往返，再切視窗；外部 crop（raptor/suas/ts）沒有整圖，貼進空白視窗中央 1/3x1/3（等同整幀只有一片模組）。"""
import sys, os, json, zlib
sys.path.insert(0, '.'); sys.path.insert(0, '.'); sys.path.insert(0, '.')
from common import *
import pandas as pd
import prep10
from prep10 import roundtrip, stretch, warp
from multiprocessing import Pool
cv2.setNumThreads(1)
O = R + 'work/hotspot/v21/data21/'; os.makedirs(O, exist_ok=True)
D10 = R + 'work/hotspot/v10/data10/'; D11 = R + 'work/hotspot/v11/data11/'; V11 = R + 'work/hotspot/v11/'
S = 112; CTX = 3.0

def window(g, poly):
    """g: uint8 整幀；poly: (n,2)。回傳 (win SxS uint8, mask SxS uint8 0/1)"""
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(poly, np.float32))
    if w > h: w, h, ang = h, w, ang + 90
    W2, H2 = max(w * CTX, 8.0), max(h * CTX, 8.0)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0); M[0, 2] += W2 / 2 - cx; M[1, 2] += H2 / 2 - cy
    dsz = (max(int(round(W2)), 2), max(int(round(H2)), 2))
    win = cv2.warpAffine(g, M, dsz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mk = np.zeros(g.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.asarray(poly, np.float32)).astype(np.int32)], 1)
    mw = cv2.warpAffine(mk, M, dsz, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ip = cv2.INTER_AREA if dsz[0] * dsz[1] > S * S else cv2.INTER_LINEAR
    return cv2.resize(win, (S, S), interpolation=ip), cv2.resize(mw, (S, S), interpolation=cv2.INTER_NEAREST)

def fmed_of(v): return float(np.median(v[v > 0])) if (v > 0).any() else 1.

def paste(patch):
    """96x48 外部 patch -> 空白視窗中央 (S/3)x(S/3) 區塊（模組在視窗中央 1/3x1/3，與真實視窗同幾何），遮罩 = 該區塊"""
    a = S // 3; o = (S - a) // 2
    w = np.zeros((S, S), np.uint8); m = np.zeros((S, S), np.uint8)
    w[o:o + a, o:o + a] = cv2.resize(patch, (a, a), interpolation=cv2.INTER_AREA); m[o:o + a, o:o + a] = 1
    return w, m

# ---------------- train ----------------
def train_frame(a):
    fid, rows = a; rng = np.random.default_rng(zlib.crc32(fid.encode()))
    g = cv2.imread(TR + 'image/%s.jpg' % fid)[:, :, 0].copy()
    sh = [s for s in load_shapes(fid) if s[0] in ('solar_panel', 'hotspot') and (s[1].max(0) - s[1].min(0)).min() >= 4]
    vs = prep10.variants(g, rng); fm = [fmed_of(v) for v in vs]; W = []; M = []
    for i in rows:
        ww = [window(v, sh[i][1]) for v in vs]; W.append(np.stack([x[0] for x in ww])); M.append(ww[0][1])
    return W, M, fm
def do_train():
    m = pd.read_csv(D10 + 'train_meta.csv'); by = {}
    for r, (f, i) in enumerate(zip(m.frame, m.idx)): by.setdefault(f, []).append((r, i))
    args = [(f, [i for _, i in v]) for f, v in by.items()]
    Wn = np.lib.format.open_memmap(O + 'train_win.npy', 'w+', np.uint8, (len(m), 4, S, S)); Mn = np.lib.format.open_memmap(O + 'train_msk.npy', 'w+', np.uint8, (len(m), S, S)); F = np.zeros((len(m), 4), np.float32)
    with Pool(4) as p:
        for (f, v), (W, M, fm) in zip(by.items(), p.imap(train_frame, args, chunksize=4)):
            for (r, _), w, mk in zip(v, W, M): Wn[r] = w; Mn[r] = mk; F[r] = fm
    Wn.flush(); Mn.flush(); np.save(O + 'train_fmed.npy', F); print('train', Wn.shape, 'nonzero frac', float((Wn[:200, 0] > 0).mean()), 'mask frac', float(Mn[:2000].mean()))

# ---------------- test ----------------
def test_frame(a):
    k, ps_, polys = a
    im = cv2.imread(R + 'data/raw/9_30_test_set/' + k); g = pseudo_to_gray_v2(im)[0] if ps_ else im[:, :, 0].copy()
    return [window(g, p) for p in polys], fmed_of(g)
def do_test():
    tm = pd.read_csv(R + 'work/hotspot/cnn2/test_meta.csv'); j = json.load(open(R + 'work/geo/test_modules_v2.json'))
    by = {}
    for r, (k, i, ps_) in enumerate(zip(tm.key, tm.idx, tm.ps)): by.setdefault(k, []).append((r, i, ps_))
    args = [(k, bool(v[0][2]), [np.array(j[k][i], np.float32) for _, i, _ in v]) for k, v in by.items()]
    Wn = np.lib.format.open_memmap(O + 'test_win.npy', 'w+', np.uint8, (len(tm), S, S)); Mn = np.lib.format.open_memmap(O + 'test_msk.npy', 'w+', np.uint8, (len(tm), S, S)); F = np.zeros(len(tm), np.float32)
    with Pool(4) as p:
        for (k, v), (ws, fm) in zip(by.items(), p.imap(test_frame, args, chunksize=4)):
            for (r, _, _), (w, mk) in zip(v, ws): Wn[r] = w; Mn[r] = mk; F[r] = fm
    Wn.flush(); Mn.flush(); np.save(O + 'test_fmed.npy', F); print('test', Wn.shape, 'mask frac', float(Mn[:2000].mean()))

# ---------------- HF ----------------
def hf_frames():
    """重做 rext2 的分割（確定性），回傳 {frame: (g(整幀灰階×keep), fm)}；用來切 HF 視窗。"""
    from seg_hf import segment
    t = pd.read_pickle(V11 + 'hf_table.pkl'); D1 = R + 'data/ext/hf_manishsahu_dji_thermal_subset/embedded/'; D2 = R + 'data/ext/hf_manishsahu_dji_thermal_subset/embedded2/'
    det = json.load(open(R + 'work/hotspot/v10/hf_det_pred.json')); det.update(json.load(open(V11 + 'hf_det_pred2.json')))
    b1 = json.load(open(D1 + 'boxes.json')); src = {k: D1 for k in b1}; b2 = json.load(open(D2 + 'boxes.json')); src.update({k: D2 for k in b2})
    return t, det, src, segment
def hf_frame(a):
    k, srcdir, dets, rows = a
    from seg_hf import segment
    im = cv2.imread(srcdir + k + '.png'); polys, g0 = segment(im, dets, conf=0.35)
    keep = np.zeros(g0.shape, np.uint8)
    for p in polys: cv2.fillPoly(keep, [p.astype(np.int32)], 1)
    g = g0 * keep; fm = fmed_of(g)
    return g, polys, fm
def hf_win_frame(a):
    k, srcdir, dets, rows = a   # rows: list of (row index, mi)
    g, polys, fm = hf_frame(a)
    return [(r, ) + window(g, polys[mi]) + (warp(g, polys[mi]),) for r, mi in rows], fm
def do_hf():
    t, det, src, _ = hf_frames(); by = {}
    for r, (f, mi) in enumerate(zip(t.frame, t.mi)): by.setdefault(f, []).append((r, int(mi)))
    args = [(k, src[k], det.get(k, []), v) for k, v in by.items()]
    Wn = np.lib.format.open_memmap(O + 'hf_win.npy', 'w+', np.uint8, (len(t), S, S)); Mn = np.lib.format.open_memmap(O + 'hf_msk.npy', 'w+', np.uint8, (len(t), S, S)); F = np.zeros(len(t), np.float32)
    old = np.load(D11 + 'hf_patch.npy', mmap_mode='r'); oldf = np.load(D11 + 'hf_fmed.npy'); bad = 0; n = 0; dmax = 0.
    with Pool(4) as p:
        for (k, v), (res, fm) in zip(by.items(), p.imap(hf_win_frame, args, chunksize=4)):
            for (r, w, mk, pw) in res:
                Wn[r] = w; Mn[r] = mk; F[r] = fm; n += 1
                dmax = max(dmax, float(np.abs(pw.astype(int) - old[r].astype(int)).mean()))
                if not np.array_equal(pw, old[r]): bad += 1
            assert abs(fm - oldf[v[0][0]]) < 1e-3, (k, fm, oldf[v[0][0]])
    Wn.flush(); Mn.flush(); np.save(O + 'hf_fmed.npy', F)
    print('hf', Wn.shape, '重現舊 96x48 patch 不完全相同:', bad, '/', n, '最大平均絕對差', dmax)
    assert dmax < 2.0

# ---------------- hfS ----------------
def stretch_ab(rng):
    a = rng.uniform(0.45, 1); b = rng.uniform(0, 255 * (1 - a)); return a, b
def one(a):
    w, fm, seed = a; r = np.random.default_rng(seed); vs = [w]; fms = [fm]
    for pal in ('fit', 'inferno', 'iron'):
        a_, b_ = stretch_ab(r); o = np.where(w > 0, np.clip(a_ * w.astype(np.float32) + b_, 1, 255), 0).astype(np.uint8)
        vs.append(prep10.roundtrip(o, pal)); fms.append(float(np.clip(a_ * fm + b_, 1, 255)))
    return np.stack(vs), fms
def do_hfS():
    t = pd.read_pickle(V11 + 'hf_table.pkl'); Wh = np.load(O + 'hf_win.npy', mmap_mode='r'); Mh = np.load(O + 'hf_msk.npy', mmap_mode='r'); Fh = np.load(O + 'hf_fmed.npy')
    fo = pd.read_csv(V11 + 'rext2_folds.csv').set_index('group').fold; t['fold'] = t.group.map(fo).values
    for k in (0, 1):
        d = t[t.fold == k]; pos = d.index[d.y == 1].values; neg = d.index[d.y == 0].values; neg = np.random.default_rng(100 + k).choice(neg, min(8000, len(neg)), replace=False)
        idx = np.concatenate([pos, neg]); y_old = np.load(D11 + f'hfS{k}_y.npy'); assert len(idx) == len(y_old) and (np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int) == y_old).all()
        with Pool(4) as p: res = p.map(one, [(np.array(Wh[i]), float(Fh[i]), int(1000 * k + j)) for j, i in enumerate(idx)], chunksize=64)
        np.save(O + f'hfS{k}_win.npy', np.stack([a for a, _ in res])); np.save(O + f'hfS{k}_msk.npy', np.stack([Mh[i] for i in idx])); np.save(O + f'hfS{k}_fmed.npy', np.array([b for _, b in res], np.float32))
        print(f'hfS{k}', len(idx), 'pos', len(pos))

# ---------------- ext ----------------
def do_ext():
    for e in ('raptor', 'suas', 'ts'):
        P = np.load(D10 + e + '_patch.npy'); W = np.zeros((len(P), 4, S, S), np.uint8); M = np.zeros((len(P), S, S), np.uint8)
        for i in range(len(P)):
            for v in range(4): W[i, v], M[i] = paste(P[i, v])
        np.save(O + e + '_win.npy', W); np.save(O + e + '_msk.npy', M); print(e, W.shape)

if __name__ == '__main__':
    {'train': do_train, 'test': do_test, 'hf': do_hf, 'hfS': do_hfS, 'ext': do_ext}[sys.argv[1]]()
