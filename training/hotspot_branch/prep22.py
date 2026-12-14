"""第二分類器（D）的訓練資料：v13 臂 2 的全部輸入，只把「擬合色盤」那條路（'fit' 變體，以及 test 偽色幀的反查）換成新色盤。
（原 v22/prep22.py；函式本體逐字保留，只改路徑與驗證。）
用法: python prep22.py train|ext|hf|test
環境變數：
  HSB_BASE  基礎資料夾（舊色盤時代的資料：train_patch.npy / train_fmed.npy / train_meta.csv、hf_table.pkl、hf_patch.npy、hfS{0,1}_y/_w.npy、
            以及 prep10.py ext 產生的舊色盤外部 crop）
  HSB_OUT   輸出根資料夾；本檔寫 $HSB_OUT/data22/（DATA_DIR）與 $HSB_OUT/data22h/（DATA2_DIR）
  HSB_FOLDS rext2_folds.csv；HSB_TEST_META test_meta.csv；HSB_TEST_MODULES test_modules_v2.json；HSB_TRAIN_AB train_ab.csv；HSB_PROCS（可選）平行程序數，預設 4
  HSB_CHECK （可選）一個資料夾，內有原 fmed 陣列（data22_*_fmed.npy），有就逐檔核對
train：基礎 train_patch 的 'fit' 變體（index 1）用舊色盤；這裡用 train_ab.csv 的拉伸 (a,b)（比賽期間從舊小圖迴歸出的近似值，原 D 訓練用的就是它）走新色盤重做。"""
import sys, os, glob, json
import numpy as np, pandas as pd, cv2
import prep10 as P10
from prep10 import warp, H, W
from common import *
import common
BASE = os.environ['HSB_BASE'].rstrip('/') + '/'; OUTR = os.environ['HSB_OUT'].rstrip('/') + '/'
O = OUTR + 'data22/'; OH = OUTR + 'data22h/'; D10 = BASE; D11 = BASE
os.makedirs(O, exist_ok=True); os.makedirs(OH, exist_ok=True)
CHECK = os.environ.get('HSB_CHECK', '')
def link(src, dst):
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(src, dst)
def use_new_palette():
    P10.use_new_palette()
def stretch_ab(g, a, b):
    o = g.astype(np.float32); return np.where(g > 0, np.clip(a * o + b, 1, 255), 0).astype(np.uint8)
def old_roundtrip(g): return P10.roundtrip(g, 'fit')
def check_fmed(name, arr):
    """與原 data22 的 fmed 陣列比對（有給 HSB_CHECK 才做）；回傳摘要字串"""
    f = os.path.join(CHECK, 'data22_' + name + '_fmed.npy') if CHECK else ''
    if not f or not os.path.exists(f): return 'fmed 未核對'
    o = np.load(f); d = np.abs(np.asarray(arr, np.float64) - o)
    return 'fmed 對原檔：形狀%s 最大差 %.6g 逐項相同比例 %.4f' % ('相同' if arr.shape == o.shape else '不同', d.max(), float((d == 0).mean()))
# ------------------------------------------------------------------ train
def train_frame(a):
    fid, rows, ab, use_new = a
    g = cv2.imread(TR + 'image/%s.jpg' % fid)[:, :, 0].copy()
    sh = [s for s in load_shapes(fid) if s[0] in ('solar_panel', 'hotspot') and (s[1].max(0) - s[1].min(0)).min() >= 4]
    if use_new: use_new_palette()
    v = P10.roundtrip(stretch_ab(g, ab[0], ab[1]), 'fit')
    return [warp(v, sh[i][1]) for i in rows], float(np.median(v[v > 0])) if (v > 0).any() else 1.
def run_train():
    """BASE 內的 train_patch.npy／train_fmed.npy 是 `prep10.py train` 做的舊色盤基礎小圖；變體 0、2、3 沿用，變體 1 用 HSB_TRAIN_AB（train_ab.csv）的拉伸 (a,b) 走新色盤重做。
    train_ab.csv 的 (a,b) 是比賽期間當時從舊小圖對灰階小圖迴歸出來的近似值（不是 train_seeds.csv 的真實拉伸參數）；原 D 模型訓練用的就是這組，
    所以這裡照用，重建的 fmed 與原 data22/train_fmed.npy 逐位相同（見 README）。"""
    m = pd.read_csv(D10 + 'train_meta.csv'); P = np.load(D10 + 'train_patch.npy', mmap_mode='r'); F = np.load(D10 + 'train_fmed.npy')
    by = {}
    for r, (f, i) in enumerate(zip(m.frame, m.idx)): by.setdefault(f, []).append((r, i))
    q0 = pd.read_csv(os.environ['HSB_TRAIN_AB']); ab = {r.frame: (r.a, r.b) for r in q0.itertuples()}
    print('拉伸參數 (a,b) 來自 HSB_TRAIN_AB：', len(ab), '幀')
    from multiprocessing import Pool
    with Pool(int(os.environ.get('HSB_PROCS', '4'))) as p: res = p.map(train_frame, [(f, [i for _, i in v], ab[f], True) for f, v in by.items()], chunksize=8)
    P2 = np.array(P, copy=True); F2 = F.copy()
    for (f, v), (pp, fm) in zip(by.items(), res):
        for (r, _), pa in zip(v, pp): P2[r, 1] = pa; F2[r, 1] = fm
    assert (P2[:, [0, 2, 3]] == np.asarray(P)[:, [0, 2, 3]]).all()
    np.save(O + 'train_patch.npy', P2); np.save(O + 'train_fmed.npy', F2); link(D10 + 'train_meta.csv', O + 'train_meta.csv')
    print('train', P2.shape, check_fmed('train', F2))
# ------------------------------------------------------------------ ext (raptor / suas / ts)
def run_ext():
    for w in ('suas', 'ts', 'raptor'):
        Pn, Fn, y = P10.build_ext(w, new_palette=True); Po = np.load(D10 + w + '_patch.npy'); Fo = np.load(D10 + w + '_fmed.npy')
        assert Pn.shape == Po.shape, (Pn.shape, Po.shape)
        same = [bool((Pn[:, v] == Po[:, v]).all()) for v in range(4)]
        print(w, Pn.shape, '變體 0/1/2/3 與舊檔逐位相同：', same, ' 變體1 不同的 patch 比例 %.3f' % float((Pn[:, 1] != Po[:, 1]).any((1, 2)).mean()), check_fmed(w, Fn))
        assert same[0] and same[2] and same[3] and np.allclose(Fn[:, [0, 2, 3]], Fo[:, [0, 2, 3]])
        np.save(O + w + '_patch.npy', Pn); np.save(O + w + '_fmed.npy', Fn)
        if os.path.exists(D10 + w + '_y.npy'): link(D10 + w + '_y.npy', O + w + '_y.npy')
# ------------------------------------------------------------------ hfS
def hf_one(a):
    g0, seed = a; r = np.random.default_rng(seed); vs = [g0] + [P10.roundtrip(P10.stretch(g0, r), p) for p in ('fit', 'inferno', 'iron')]
    return np.stack(vs), [float(np.median(v[v > 0])) if (v > 0).any() else 1. for v in vs]
def run_hf():
    use_new_palette(); t = pd.read_pickle(D11 + 'hf_table.pkl'); Pg = np.load(D11 + 'hf_patch.npy', mmap_mode='r'); fold = pd.read_csv(os.environ['HSB_FOLDS']).set_index('group').fold
    t['fold'] = t.group.map(fold); NEG = 8000
    for k in (0, 1):
        d = t[t.fold == k]; pos = d.index[d.y == 1].values; neg = d.index[d.y == 0].values; neg = np.random.default_rng(100 + k).choice(neg, min(NEG, len(neg)), replace=False)
        idx = np.concatenate([pos, neg]); from multiprocessing import Pool
        with Pool(int(os.environ.get('HSB_PROCS', '4'))) as p: res = p.map(hf_one, [(np.asarray(Pg[i]), int(1000 * k + j)) for j, i in enumerate(idx)], chunksize=64)
        Pn = np.stack([a for a, _ in res]); Fn = np.array([b for _, b in res], np.float32)
        print(f'hfS{k}', Pn.shape, '變體 0 = 灰階 patch：', bool((Pn[:, 0] == np.asarray(Pg)[idx]).all()), check_fmed(f'hfS{k}', Fn))
        np.save(OH + f'hfS{k}_patch.npy', Pn); np.save(OH + f'hfS{k}_fmed.npy', Fn)
        for s in ('_y.npy', '_w.npy'): link(D11 + f'hfS{k}' + s, OH + f'hfS{k}' + s)
    link(D11 + 'hf_patch.npy', OH + 'hf_patch.npy'); link(D11 + 'hf_fmed.npy', OH + 'hf_fmed.npy')
# ------------------------------------------------------------------ test
def run_test():
    tm = pd.read_csv(os.environ['HSB_TEST_META']); j = json.load(open(os.environ['HSB_TEST_MODULES']))
    Pn = np.zeros((len(tm), H, W), np.uint8); Fn = np.zeros(len(tm), np.float32); nps = 0
    for k, g in tm.groupby('key'):
        im = cv2.imread(TEST_ROOT + k)
        if g.ps.iloc[0]:
            gi = common.pseudo_to_gray_v22(im)[0]
        else:
            gi = im[:, :, 0].copy(); nps += 1       # 灰階幀：與 prep21.do_test 相同取第 0 通道
        fm = float(np.median(gi[gi > 0])) if (gi > 0).any() else 1.
        for r, i in zip(g.index, g.idx): Pn[r] = warp(gi, np.array(j[k][i], np.float32)); Fn[r] = fm
    np.save(O + 'test_patch.npy', Pn); np.save(O + 'test_fmed.npy', Fn)
    print('test', Pn.shape, '偽色列', int(tm.ps.sum()), '灰階幀', nps, check_fmed('test', Fn))
if __name__ == '__main__':
    w = sys.argv[1]
    {'train': run_train, 'ext': run_ext, 'hf': run_hf, 'test': run_test}[w]()
