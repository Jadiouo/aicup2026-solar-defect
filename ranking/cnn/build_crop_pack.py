"""IR 模組 crop 資料包：官方 train、外部資料、test 三份，每片模組一個 112x112 灰階 crop（兩種亮度正規化）。

用途
  所有 ConvNeXt 系分類器（T4／F2A／自訓 CNN／nnPU）共用的輸入。每個 crop 112x112 uint8，兩版本：
  norm=crop：crop 內 p1-p99 拉伸（整個 112 crop 的像素，含外擴邊與黑底）；
  norm=img ：整張原圖所有模組多邊形聯集內像素的 p1-p99，套到未拉伸的 raw crop（保留圖內相對亮度）。
  裁切配方：minAreaRect 長邊直立、外擴 0.15、warpAffine、BORDER_REPLICATE、縮小 INTER_AREA／放大 INTER_CUBIC。
  test 的模組多邊形＝偵測基準提交檔的 IR 物件（27,536 個）；偽色 IR 先用 common.ir_normalize.decode 還原成灰階。
輸入（預設值見 --help；資料夾以 PKG 根為工作目錄）
  data/train/IR/{image,label}/、data/test/IR/image/、data/external/…（外部資料，不隨本包散布，來源見 ranking/README.md）
  assets/ranking/folds_v2.csv（官方 train 依拍攝組切的 fold_hs）
  assets/ranking/entities_v2_{train,test}_ir.parquet、entities_v3_test_ir_color.parquet（跨幀實體 id v2／v3）
  assets/ranking/external_manifest.parquet（外部資料每片模組的 crop 位置、類別、授權、去重分群）
  --polys 偵測基準提交 JSON（test 模組多邊形；比賽期間 sub48_best）
輸出（--out，預設 work/ranking/crop_pack）
  {split}_meta.parquet（欄位見 ranking/README.md）、{split}_crop.npy、{split}_img.npy（uint8，(N,112,112)）
  三份 meta 之後要合併成 pack_meta.parquet（ranking/cnn/merge_pack_meta.py）
指令範例
  python ranking/cnn/build_crop_pack.py train
  python ranking/cnn/build_crop_pack.py ext
  python ranking/cnn/build_crop_pack.py test --polys work/chain/sub48_best.json
已知不確定性
  - 外部資料集的 manifest 是已清理、對正常模組每圖最多抽 20 片的子取樣（建包時的記錄）。
  - raptor、suas 只有 crop 沒有整圖，norm=img 退回 norm=crop（img_norm_fallback=1，23,608 列）。
  - 記錄的列數（建包時的記錄）：train 26,701、ext 115,602、test 27,536。
"""
import sys, os, json, glob
import numpy as np, cv2, pandas as pd
R = '.'                       # 工作目錄＝PKG 根
ASSETS = 'assets/ranking'
POLYS = 'work/chain/sub48_best.json'
OUT = 'work/ranking/crop_pack'; S = 112
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
cv2.setNumThreads(1)

def crop(im, pts, ext=0.15):
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(pts, np.float32))
    if w > h: w, h, ang = h, w, ang + 90
    w, h = w * (1 + ext), h * (1 + ext)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx; M[1, 2] += h / 2 - cy
    return cv2.warpAffine(im, M, (max(int(round(w)), 2), max(int(round(h)), 2)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def to112(im): return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA if max(im.shape) > S else cv2.INTER_CUBIC)

def stretch_crop(raw):
    x = raw.astype(np.float32) / 255
    lo, hi = np.quantile(x, 0.01), np.quantile(x, 0.99)
    return np.rint(np.clip((x - lo) / (hi - lo + 1e-3), 0, 1) * 255).astype(np.uint8)
def stretch_img(raw, lo, hi):
    x = raw.astype(np.float32) / 255
    return np.rint(np.clip((x - lo) / (hi - lo + 1e-3), 0, 1) * 255).astype(np.uint8)

def poly_mask(shape, polys):
    m = np.zeros(shape, np.uint8)
    for p in polys: cv2.fillPoly(m, [np.round(np.array(p, np.float32)).astype(np.int32)], 1)
    return m

class Writer:
    def __init__(self, split, n):
        self.split = split
        self.a = {k: np.lib.format.open_memmap(f'{OUT}/{split}_{k}.npy', mode='w+', dtype=np.uint8, shape=(n, S, S)) for k in ('crop', 'img')}
    def put(self, i, c, m): self.a['crop'][i] = c; self.a['img'][i] = m
    def close(self):
        for a in self.a.values(): a.flush()

def process_image(gray, polys, W, offs):
    """gray: HxW uint8（已還原灰階）; polys: 該圖所有模組多邊形（None 代表整檔就是 crop）。
    offs: [(offset, poly_or_None)] 要輸出的 crop。回傳每個 crop 的 (row dict) 。"""
    res = []
    whole = polys is None
    if not whole:
        m_all = poly_mask(gray.shape, polys)
        pix = gray[m_all > 0]
        if pix.size < 10: whole = True
    else: pix = None
    if whole:
        lo = hi = np.nan; fb = 1; med = float(np.median(gray))
    else:
        lo, hi = np.quantile(pix.astype(np.float32) / 255, [0.01, 0.99]); fb = 0; med = float(np.median(pix))
    for off, p in offs:
        if p is None: raw = to112(gray); pm = gray.reshape(-1)
        else:
            raw = to112(crop(gray, p)); pm = gray[poly_mask(gray.shape, [p]) > 0]
            if pm.size == 0: pm = gray[gray > 0] if (gray > 0).any() else gray.reshape(-1)
        c = stretch_crop(raw)
        im = c if fb else stretch_img(raw, lo, hi)
        res.append((off, c, im, dict(g_mean=float(pm.mean()), g_median=float(np.median(pm)), g_max=float(pm.max()), g_p99=float(np.percentile(pm, 99)),
                    img_mod_median=med, img_lo=lo * 255, img_hi=hi * 255, img_norm_fallback=fb)))
    return res

def run_groups(split, groups, n, base_rows):
    """groups: list of (load_fn, polys_or_None, [(offset, poly_or_None)])；失敗的 offset 標 ok=0。"""
    w = Writer(split, n); stat = [None] * n; fail = {}
    for gi, (load, polys, offs) in enumerate(groups):
        try:
            gray = load()
            if gray is None: raise IOError('imread none')
            for off, c, im, st in process_image(gray, polys, None, offs):
                w.put(off, c, im); stat[off] = dict(st, ok=1)
        except Exception as e:
            for off, _ in offs: stat[off] = dict(ok=0); fail[off] = repr(e)[:80]
        if gi % 2000 == 0: print(split, gi, len(groups), flush=True)
    w.close()
    df = pd.DataFrame(base_rows)
    st = pd.DataFrame([s if s else dict(ok=0) for s in stat])
    for c in st.columns: df[c] = st[c].values
    df['fail_reason'] = [fail.get(i, '') for i in range(n)]
    df['shard'] = split; df['offset'] = np.arange(n)
    df.to_parquet(f'{OUT}/{split}_meta.parquet', index=False)
    print(split, 'done', n, 'fail', len(fail), flush=True)

def build_train():
    folds = pd.read_csv(f'{ASSETS}/folds_v2.csv').set_index('stem')
    ent = pd.read_parquet(f'{ASSETS}/entities_v2_train_ir.parquet').set_index(['image_key', 'obj_idx'])
    groups = []; rows = []
    for f in sorted(glob.glob(f'{R}/data/train/IR/label/*.json')):
        stem = os.path.basename(f)[:-5]; key = f'train/IR/image/{stem}.jpg'
        sh = json.load(open(f))['shapes']; polys = [s['points'] for s in sh]; offs = []
        for j, s in enumerate(sh):
            offs.append((len(rows), s['points']))
            e = ent.loc[(key, j)]
            assert e['label'] == s['label'], (key, j)
            rows.append(dict(split='train', source='official', image_key=key, obj_idx=j, label=s['label'], def_group='', is_hotspot=int(s['label'] == 'hotspot'),
                             entity_id=int(e['entity_id']), frame_group=int(e['frame_group']), fold_hs=int(folds.loc[stem, 'fold_hs']), dup_cluster='', is_color=0, n_pts=len(s['points'])))
        groups.append((lambda p=f'{R}/data/train/IR/image/{stem}.jpg': cv2.imread(p, 0), polys, offs))
    run_groups('train', groups, len(rows), rows)

def build_ext():
    m = pd.read_parquet(f'{ASSETS}/external_manifest.parquet'); m = m[m.level == 'module']
    allmods = {}  # orig_path -> 該圖所有模組多邊形（manifest 內全部 module 列，不論 keep）
    for p, q in zip(m.orig_path, m.crop_quad):
        if isinstance(q, str): allmods.setdefault(p, []).append(json.loads(q))
    k = m[(m.keep_global == 1) & (m.train_ok == 1)].reset_index(drop=True)
    rows = []; groups = {}
    for i, r in k.iterrows():
        rows.append(dict(split='ext', source=r.source, image_key=r.orig_path, obj_idx=int(r.mod_idx), label=r.orig_class, def_group=r.def_group, is_hotspot=-1,
                         entity_id=-1, frame_group=-1, fold_hs=-1, dup_cluster=r.dup_cluster, is_color=int(r.is_color), uid=int(r.uid), stored_gray=int(r.stored_gray)))
        q = json.loads(r.crop_quad) if isinstance(r.crop_quad, str) else None
        groups.setdefault(r.orig_path, []).append((i, q))
    G = [((lambda p=p: cv2.imread(f'{R}/{p}', 0)), allmods.get(p), offs) for p, offs in groups.items()]
    run_groups('ext', G, len(rows), rows)

def build_test():
    from common.ir_normalize import decode, is_color
    sub = json.load(open(POLYS))
    e2 = pd.read_parquet(f'{ASSETS}/entities_v2_test_ir.parquet').set_index(['image_key', 'obj_idx'])
    e3 = pd.read_parquet(f'{ASSETS}/entities_v3_test_ir_color.parquet').set_index(['image_key', 'obj_idx'])
    groups = []; rows = []
    def load(p):
        bgr = cv2.imread(p)
        return decode(bgr) if is_color(bgr) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for key in sorted(k for k in sub if 'test/IR/' in k):
        objs = sub[key]; offs = []
        for j, o in enumerate(objs):
            offs.append((len(rows), o['points']))
            e = e2.loc[(key, j)] if (key, j) in e2.index else None
            e_3 = e3.loc[(key, j)] if (key, j) in e3.index else None
            rows.append(dict(split='test', source='test', image_key=key, obj_idx=j, label=o['label'], def_group='', is_hotspot=-1, is_hs_sub48=int(o['label'] == 'hotspot'),
                             entity_id=int(e['entity_id']) if e is not None else -1, entity_id_v3=int(e_3['entity_id']) if e_3 is not None else -1,
                             frame_group=int(e['frame_group']) if e is not None else -1, fold_hs=-1, dup_cluster='', is_color=int(e['img_color']) if e is not None else -1, n_pts=len(o['points'])))
        groups.append((lambda p=f'{R}/data/{key}': load(p), [o['points'] for o in objs], offs))
    run_groups('test', groups, len(rows), rows)

def configure(args):
    """把命令列參數寫進模組全域（build_ctx_pack.py 也會呼叫）。"""
    global R, ASSETS, POLYS, OUT
    R, ASSETS, POLYS, OUT = args.root, args.assets, args.polys, args.out
    os.makedirs(OUT, exist_ok=True)

def add_args(ap):
    ap.add_argument('--root', default='.', help='資料根（內含 data/）')
    ap.add_argument('--assets', default=ASSETS)
    ap.add_argument('--polys', default=POLYS)
    ap.add_argument('--out', default=OUT)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['train', 'ext', 'test']); add_args(ap)
    args = ap.parse_args(); configure(args)
    {'train': build_train, 'ext': build_ext, 'test': build_test}[args.split]()
