"""上下文 crop 資料包：每片模組取「模組為中心、兩邊各 3 倍邊長」的視窗，含鄰居，供 train_ctx.py 使用。

用途
  每個模組以 minAreaRect（長邊直立）為中心取視窗（框外常數 0，與官方「框外填黑」一致），縮成 112x112；
  輸出 uint8 (N,2,112,112)：ch0＝影像（視窗內非零像素的 p1-p99 拉伸，保留本模組與鄰居的相對亮度）、
  ch1＝本模組遮罩（0/255，本模組多邊形經同一個 warp 後最近鄰取樣）。ext 的 crop 集（raptor、suas）沒有整圖，遮罩全 255。
  列序與資料選擇完全沿用 build_crop_pack.py（會 assert 與 crop 包的 meta 逐列相同）。
  （比賽期間另有合成場景 sim 的 crop；最終提交鏈用的 ctx_i 不含 sim，本版移除該部分與遠端串流寫檔。）
輸入  build_crop_pack.py 同一組輸入與 --crop-pack（已建好的 crop 包 meta，用來核對列序）
輸出（--out）  {split}_ctx.npy、{split}_ctx_meta.parquet；執行 merge 子命令後得 ctx_meta.parquet
指令範例
  python ranking/cnn/build_ctx_pack.py train
  python ranking/cnn/build_ctx_pack.py ext
  python ranking/cnn/build_ctx_pack.py test
  python ranking/cnn/build_ctx_pack.py merge
已知不確定性  ext 的 ctx 包約 3 GB（115,602 x 2 x 112 x 112）；全程只用影像像素與多邊形，不看影像內容、不人工選取。
"""
import sys, os
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_crop_pack as bp
cv2.setNumThreads(1)
S = 112; CTX = 3.0

def ctx_window(gray, poly):
    """回傳 (img 112x112 uint8 拉伸後, mask 112x112 uint8 0/255, 統計 dict)。poly=None → 整檔當單一模組。"""
    if poly is None:
        g = bp.to112(gray); m = np.full((S, S), 255, np.uint8); nz = g[g > 0]
        sel = nz if nz.size >= 20 else g.reshape(-1)
    else:
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(poly, np.float32))
        if w > h: w, h, ang = h, w, ang + 90
        W2, H2 = max(w * CTX, 8.0), max(h * CTX, 8.0)
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0); M[0, 2] += W2 / 2 - cx; M[1, 2] += H2 / 2 - cy
        dsz = (max(int(round(W2)), 2), max(int(round(H2)), 2))
        win = cv2.warpAffine(gray, M, dsz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mk = np.zeros(gray.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.array(poly, np.float32)).astype(np.int32)], 255)
        mw = cv2.warpAffine(mk, M, dsz, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g = bp.to112(win); m = cv2.resize(mw, (S, S), interpolation=cv2.INTER_NEAREST)
        nz = g[g > 0]; sel = nz if nz.size >= 50 else g.reshape(-1)
    x = g.astype(np.float32) / 255; lo, hi = np.quantile(sel.astype(np.float32) / 255, [0.01, 0.99])
    im = np.rint(np.clip((x - lo) / (hi - lo + 1e-3), 0, 1) * 255).astype(np.uint8)
    return im, m, dict(ctx_nonzero=float((g > 0).mean()), ctx_lo=lo * 255, ctx_hi=hi * 255, mask_frac=float((m > 0).mean()))


class Writer:
    def __init__(self, split, n):
        self.split = split
        self.a = np.lib.format.open_memmap(f'{bp.OUT}/{split}_ctx.npy', mode='w+', dtype=np.uint8, shape=(n, 2, S, S))
    def put(self, i, c, m): self.a[i, 0] = c; self.a[i, 1] = m
    def close(self): self.a.flush()

def process_image(gray, polys, W, offs):
    res = []
    for off, p in offs:
        im, m, st = ctx_window(gray, p); res.append((off, im, m, st))
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['train', 'ext', 'test', 'merge'])
    bp.add_args(ap); ap.set_defaults(out='work/ranking/ctx_pack'); ap.add_argument('--crop-pack', default='work/ranking/crop_pack')
    args = ap.parse_args(); bp.configure(args)
    OUT = bp.OUT
    if args.split == 'merge':
        ms = [pd.read_parquet(f'{OUT}/{s}_ctx_meta.parquet') for s in ['train', 'ext', 'test']]
        m = pd.concat(ms, ignore_index=True); m.to_parquet(f'{OUT}/ctx_meta.parquet')
        print(m.groupby('split').agg(n=('offset', 'size'), ok=('ok', 'sum'), hot=('is_hotspot', lambda x: int((x == 1).sum()))))
    else:
        sp = args.split
        bp.process_image = process_image; bp.Writer = Writer
        {'train': bp.build_train, 'ext': bp.build_ext, 'test': bp.build_test}[sp]()
        old = pd.read_parquet(f'{args.crop_pack}/{sp}_meta.parquet'); new = pd.read_parquet(f'{OUT}/{sp}_meta.parquet')
        assert len(old) == len(new) and (old.image_key.values == new.image_key.values).all() and (old.obj_idx.values == new.obj_idx.values).all(), 'meta 與 crop 包不一致'
        new.to_parquet(f'{OUT}/{sp}_ctx_meta.parquet'); os.remove(f'{OUT}/{sp}_meta.parquet')
        print('meta matches crop pack', len(new))
