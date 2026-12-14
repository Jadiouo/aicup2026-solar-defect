# -*- coding: utf-8 -*-
"""RECT 資料包：把每片模組用透視校正攤平成標準方向與大小的 112x112 crop（FUSE 成員 RECT 的輸入）。

用途
  做法：
  - 四邊形＝多邊形剛好 4 點就用它，否則 cv2.minAreaRect 四角（quad4）；長邊放水平（orient）。
  - 先 warpPerspective 到原生解析度（round(L) x round(S)，不外擴、全部像素都在模組內），再 resize 到 112 x round(112*S/L)
    （縮小 INTER_AREA、放大 INTER_CUBIC），置中在 112x112 內，上下補 0。
  - 亮度拉伸：只用攤平後矩形內像素的 p1-p99，(x-lo)/(hi-lo+1e-3)；補 0 區在拉伸後才補。
  - train 用 GT 多邊形；test 用 --polys（比賽期間 sub48_best.json）的 IR 物件多邊形（偽色先還原灰階，同 build_crop_pack.py）；
    ext 用 manifest 的 crop_quad（沒有 crop_quad 的 raptor／suas 整檔 crop 直接複製 crop 包那一列，fallback=1）。
  - 任何失敗（讀圖失敗、邊長 <1px）同樣複製 crop 包那一列、fallback=1。
  只用 CPU，逐張讀圖、memmap 寫入。
輸入  --pack crop 包（{split}_crop.npy、{split}_meta.parquet，列序以它為準）；data/train/IR/…、data/test/IR/image/…；
      assets/ranking/external_manifest.parquet；--polys test 多邊形提交 JSON
輸出  --out/{split}_rect.npy（uint8，(N,112,112)）、status_{split}.parquet（每列是否成功攤平）
指令範例  python ranking/fuse/build_rect_pack.py all --polys work/chain/sub48_best.json
已知不確定性  test 的 RECT 使用的是 sub48_best 的 IR polygon（未做後來的 IR 角點平均）；整張圖的偽色還原用 common.ir_normalize.decode。
"""
import sys, os, json, glob, time
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
R = '.'                                   # 工作目錄＝PKG 根（內含 data/）
PACK = 'work/ranking/crop_pack'; OUT = 'work/ranking/rect_pack'; S = 112
POLYS = 'work/chain/sub48_best.json'; MANIFEST = 'assets/ranking/external_manifest.parquet'
cv2.setNumThreads(1)

def quad4(points):
    """多邊形剛好 4 點就用它，否則 minAreaRect 四角；角點依對質心的角度排序。"""
    p = np.asarray(points, np.float32)
    if len(p) == 4:
        q = p
    else:
        q = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    c = q.mean(0); ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); return q[np.argsort(ang)]


def orient(q):
    """回傳 (4 個角點依 (0,0),(W,0),(W,H),(0,H) 順序, L, S)；長邊對 x 方向。"""
    e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    la, lb = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    if la >= lb: return q, la, lb
    return np.roll(q, -1, axis=0), lb, la



def rect_crop(gray, pts):
    """回傳 (112x112 uint8, info) 或 (None, reason)。"""
    q = quad4(pts)
    qq, L, Sh = orient(q)
    if Sh < 1.0 or L < 1.0: return None, 'tiny'
    Wn, Hn = max(int(round(L)), 2), max(int(round(Sh)), 2)
    M = cv2.getPerspectiveTransform(qq.astype(np.float32), np.array([[0, 0], [Wn, 0], [Wn, Hn], [0, Hn]], np.float32))
    P = cv2.warpPerspective(gray, M, (Wn, Hn), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Ht = int(np.clip(round(S * Hn / Wn), 1, S))
    P = cv2.resize(P, (S, Ht), interpolation=cv2.INTER_AREA if Wn > S else cv2.INTER_CUBIC)
    x = P.astype(np.float32) / 255
    lo, hi = np.quantile(x, 0.01), np.quantile(x, 0.99)
    y = np.rint(np.clip((x - lo) / (hi - lo + 1e-3), 0, 1) * 255).astype(np.uint8)
    out = np.zeros((S, S), np.uint8); t = (S - Ht) // 2; out[t:t + Ht] = y
    return out, dict(L=float(L), S=float(Sh))


def run(split, groups, n):
    """groups: list of (load_fn, [(row, pts_or_None)])。pts None 代表沒有多邊形（直接 fallback）。"""
    src = np.load(f'{PACK}/{split}_crop.npy', mmap_mode='r'); assert len(src) == n, (len(src), n)
    out = np.lib.format.open_memmap(f'{OUT}/{split}_rect.npy', mode='w+', dtype=np.uint8, shape=(n, S, S))
    for i in range(0, n, 8192): out[i:i + 8192] = src[i:i + 8192]  # 預設全部＝fallback（原 crop），成功的再覆蓋
    st = [dict(split=split, row=i, rect_ok=0, fallback=1, reason='no_polygon') for i in range(n)]
    t0 = time.time()
    for gi, (load, items) in enumerate(groups):
        todo = [(r, p) for r, p in items if p is not None]
        if not todo: continue
        try:
            gray = load()
            if gray is None: raise IOError('imread none')
        except Exception as e:
            for r, _ in todo: st[r]['reason'] = 'load:' + repr(e)[:60]
            continue
        for r, p in todo:
            try:
                y, info = rect_crop(gray, p)
            except Exception as e:
                y, info = None, 'err:' + repr(e)[:60]
            if y is None: st[r]['reason'] = info
            else: out[r] = y; st[r].update(rect_ok=1, fallback=0, reason='', **info)
        if gi % 2000 == 0: print(split, gi, len(groups), f'{time.time() - t0:.0f}s', flush=True)
    out.flush()
    d = pd.DataFrame(st); m = pd.read_parquet(f'{PACK}/{split}_meta.parquet', columns=['image_key', 'obj_idx'])
    d['image_key'] = m.image_key.values; d['obj_idx'] = m.obj_idx.values
    d.to_parquet(f'{OUT}/status_{split}.parquet', index=False)
    print(split, 'done', n, 'fallback', int(d.fallback.sum()), f'{d.fallback.mean():.4f}', f'{time.time() - t0:.0f}s', flush=True)


def build_train():
    m = pd.read_parquet(f'{PACK}/train_meta.parquet'); by = {}
    for r, (k, j) in enumerate(zip(m.image_key, m.obj_idx)): by.setdefault(k, []).append((r, int(j)))
    groups = []
    for k, items in by.items():
        stem = os.path.basename(k)[:-4]; sh = json.load(open(f'{R}/data/train/IR/label/{stem}.json'))['shapes']
        groups.append(((lambda p=f'{R}/data/train/IR/image/{stem}.jpg': cv2.imread(p, 0)), [(r, sh[j]['points']) for r, j in items]))
    run('train', groups, len(m))


def build_test():
    from common.ir_normalize import decode, is_color
    sub = json.load(open(POLYS))
    m = pd.read_parquet(f'{PACK}/test_meta.parquet'); by = {}
    for r, (k, j) in enumerate(zip(m.image_key, m.obj_idx)): by.setdefault(k, []).append((r, int(j)))
    def load(p):
        bgr = cv2.imread(p)
        return decode(bgr) if is_color(bgr) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    groups = [((lambda p=f'{R}/data/{k}': load(p)), [(r, sub[k][j]['points']) for r, j in items]) for k, items in by.items()]
    run('test', groups, len(m))


def build_ext():
    mf = pd.read_parquet(MANIFEST); mf = mf[mf.level == 'module']
    k = mf[(mf.keep_global == 1) & (mf.train_ok == 1)].reset_index(drop=True)
    m = pd.read_parquet(f'{PACK}/ext_meta.parquet')
    assert len(k) == len(m) and (k.uid.values == m.uid.values).all() and (k.orig_path.values == m.image_key.values).all(), 'ext manifest 與 pack 列序不符'
    by = {}
    for i, q in enumerate(k.crop_quad):
        by.setdefault(k.orig_path[i], []).append((i, json.loads(q) if isinstance(q, str) else None))
    groups = [((lambda p=p: cv2.imread(f'{R}/{p}', 0)), items) for p, items in by.items()]
    run('ext', groups, len(m))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['train', 'test', 'ext', 'all'])
    ap.add_argument('--pack', default=PACK); ap.add_argument('--out', default=OUT); ap.add_argument('--polys', default=POLYS); ap.add_argument('--manifest', default=MANIFEST)
    ap.add_argument('--root', default='.', help='資料根（內含 data/）')
    a = ap.parse_args(); PACK, OUT, POLYS, MANIFEST, R = a.pack, a.out, a.polys, a.manifest, a.root
    os.makedirs(OUT, exist_ok=True)
    for s in (['train', 'test', 'ext'] if a.split == 'all' else [a.split]):
        {'train': build_train, 'test': build_test, 'ext': build_ext}[s]()
