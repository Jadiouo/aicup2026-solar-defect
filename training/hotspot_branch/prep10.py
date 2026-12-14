"""訓練資料的共用函式（原 v10/prep10.py 的 warp / stretch / roundtrip / ext_patches 逐字保留）與外部資料 crop 的建置（原 prep10 的 suas/ts/raptor 與 prep22.run_ext 的 ext()）。
外部資料 crop 的流程：每個外部影像 -> 4 個變體（灰階、擬合色盤＋隨機拉伸＋JPEG 往返、INFERNO、類 ironbow）-> 縮成 96x48 uint8，另存各變體的影像中位數。
色盤：build_ext(..., new_palette=False) 用舊色盤（原 data10/）；True 用新色盤（原 data22/；與 prep22.use_new_palette 相同，只換 'fit' 變體）。
官方 train 的基礎小圖（舊色盤；`train`）：每個官方 IR 影像 -> 4 個變體（原圖、以及 3 種「隨機拉伸＋色盤往返」）-> 對每個模組多邊形取 96x48 小圖。
  3 種拉伸的亂數原本來自 numpy 的 default_rng(abs(hash(影像編號)) % 2**31)（Python 字串雜湊每次執行不同），原檔已不可由程式重現；
  這裡改為讀 assets/train_seeds.csv（每張影像一個整數種子，是事後用原小圖反推出來的，反推方式見 README），其餘流程與原程式相同。
用法: python prep10.py ext OUT_DIR [--new-palette]    （需要環境變數 HSB_SUAS / HSB_TS / HSB_RAPTOR，見 README）
      python prep10.py train OUT_DIR                  （需要 HSB_TRAIN_IR、HSB_TRAIN_META（train_meta.csv）、HSB_TRAIN_SEEDS（train_seeds.csv））"""
import sys, os, glob, json
from common import *
import common

H, W = 96, 48
def warp(g, poly, margin=0.08):
    rect = cv2.minAreaRect(poly.astype(np.float32)); box = cv2.boxPoints(rect)
    e1 = np.linalg.norm(box[1] - box[0]); e2 = np.linalg.norm(box[2] - box[1])
    src = np.array([box[0], box[1], box[2], box[3]] if e1 >= e2 else [box[1], box[2], box[3], box[0]], np.float32)
    c = src.mean(0); src = c + (src - c) * (1 + 2 * margin)
    dst = np.array([[0, 0], [0, H - 1], [W - 1, H - 1], [W - 1, 0]], np.float32)
    return cv2.warpPerspective(g, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR)
def iron_lut():
    a = np.array([[0, 0, 0], [40, 0, 90], [190, 30, 60], [250, 140, 20], [255, 225, 60], [255, 255, 255]], np.float32)  # RGB
    xs = np.linspace(0, 255, len(a)); l = np.stack([np.interp(np.arange(256), xs, a[:, c]) for c in range(3)], 1)
    return l[:, ::-1].astype(np.uint8)  # BGR
LUTS = {'fit': None, 'inferno': lut('INFERNO'), 'iron': iron_lut()}
def stretch(g, rng):
    a = rng.uniform(0.45, 1); b = rng.uniform(0, 255 * (1 - a)); o = g.astype(np.float32)
    return np.where(g > 0, np.clip(a * o + b, 1, 255), 0).astype(np.uint8)
def roundtrip(g, pal):
    m = g > 0
    if pal == 'fit': col, _ = gray_to_pseudo_v2(g)
    else:
        col = np.zeros((*g.shape, 3), np.uint8); col[m] = LUTS[pal][g[m]]
        col = cv2.imdecode(cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1)
    if pal == 'fit': return pseudo_to_gray_v2(col, mask=m)[0]
    return np.where(m, np.maximum(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY), 1), 0).astype(np.uint8)  # inferno/iron 用 BT.601 轉回灰階
def variants(g, rng):
    return [g] + [roundtrip(stretch(g, rng), p) for p in ('fit', 'inferno', 'iron')]
def ext_patches(imgs, rng):
    P = []; F = []
    for g in imgs:
        g = np.maximum(g, 1); vs = [g] + [roundtrip(stretch(g, rng), p) for p in ('fit', 'inferno', 'iron')]
        P.append(np.stack([cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA if v.shape[0] > H else cv2.INTER_LINEAR) for v in vs])); F.append([float(np.median(v)) for v in vs])
    return np.stack(P), np.array(F, np.float32)

def use_new_palette():
    """與原 prep22.use_new_palette 相同：把 roundtrip 的 'fit' 變體換成新色盤。"""
    import sys as _s
    me = _s.modules[__name__]
    me.gray_to_pseudo_v2 = common.gray_to_pseudo_v22; me.pseudo_to_gray_v2 = common.pseudo_to_gray_v22
def use_old_palette():
    me = sys.modules[__name__]; me.gray_to_pseudo_v2 = common.gray_to_pseudo_v2; me.pseudo_to_gray_v2 = common.pseudo_to_gray_v2

def build_ext(which, new_palette=False):
    """回傳 (patch (n,4,96,48) uint8, fmed (n,4) float32, y 或 None)。原 prep22.run_ext 的 ext()；每個資料集各自用 default_rng(10)。"""
    (use_new_palette if new_palette else use_old_palette)()
    rng = np.random.default_rng(10); y = None
    if which == 'suas':
        dd = os.environ['HSB_SUAS'].rstrip('/') + '/'
        pos = sorted(glob.glob(dd + '1/*.jpg') + glob.glob(dd + '2/*.jpg')); neg = sorted(glob.glob(dd + '8/*.jpg')); neg = list(rng.choice(neg, min(1500, len(neg)), replace=False))
        ims = [cv2.imread(f, 0) for f in pos + neg]; y = np.array([int(f in pos) for f in pos + neg])
    elif which == 'ts':
        dd = os.environ['HSB_TS'].rstrip('/') + '/'; ims = []; boxes = []
        for sp in ('train', 'valid'):
            for lf in sorted(glob.glob(dd + sp + '/labels/*.txt')):
                for l in open(lf):
                    t = l.split()
                    if t[0] in ('2', '5'): v = np.array(t[1:], float); boxes.append((lf, v))
        sel = rng.choice(len(boxes), min(1800, len(boxes)), replace=False)
        for i in sel:
            lf, v = boxes[i]
            if len(v) == 4: x, y_, w, h = v; x0, y0, x1, y1 = x - w / 2, y_ - h / 2, x + w / 2, y_ + h / 2
            else: x0, y0, x1, y1 = v[0::2].min(), v[1::2].min(), v[0::2].max(), v[1::2].max()
            im = cv2.imread(lf.replace('labels', 'images').replace('.txt', '.jpg'), 0); cr = im[max(int(y0 * 640), 0):int(y1 * 640), max(int(x0 * 640), 0):int(x1 * 640)]
            if cr.shape[0] >= 8 and cr.shape[1] >= 8:
                if cr.shape[1] > cr.shape[0]: cr = cr.T[::-1]  # 長邊直立
                ims.append(cr)
    elif which == 'raptor':
        dd = os.environ['HSB_RAPTOR'].rstrip('/') + '/'; m = json.load(open(dd + 'module_metadata.json'))
        keys = [k for k, v in m.items() if v['anomaly_class'] in ('Hot-Spot', 'Hot-Spot-Multi')]; neg = [k for k, v in m.items() if v['anomaly_class'] == 'No-Anomaly']; neg = list(rng.choice(neg, 3000, replace=False))
        ims = [cv2.imread(dd + m[k]['image_filepath'], 0) for k in keys + neg]; y = np.array([1] * len(keys) + [0] * len(neg))
    P, F = ext_patches(ims, rng)
    return P, F, y

def train_frame(a):
    """原 v10/prep10.train_frame；亂數種子改由 train_seeds.csv 給。回傳 (各列小圖 [(4,H,W)...], 各列 4 個變體的影像中位數)。"""
    fid, rows, seed = a; rng = np.random.default_rng(int(seed))
    g = cv2.imread(TR + 'image/%s.jpg' % fid)[:, :, 0].copy()
    sh = [s for s in load_shapes(fid) if s[0] in ('solar_panel', 'hotspot') and (s[1].max(0) - s[1].min(0)).min() >= 4]
    vs = variants(g, rng); P = []; F = []
    for i in rows:
        P.append(np.stack([warp(v, sh[i][1]) for v in vs])); F.append([float(np.median(v[v > 0])) if (v > 0).any() else 1. for v in vs])
    return P, F

def build_train(out):
    import pandas as pd
    use_old_palette()
    m = pd.read_csv(os.environ['HSB_TRAIN_META']); sd = pd.read_csv(os.environ['HSB_TRAIN_SEEDS']).set_index('frame').seed.to_dict()
    by = {}
    for r, (f, i) in enumerate(zip(m.frame, m.idx)): by.setdefault(f, []).append((r, i))
    P = np.zeros((len(m), 4, H, W), np.uint8); F = np.zeros((len(m), 4), np.float32)
    for f, v in by.items():
        pp, ff = train_frame((f, [i for _, i in v], sd[f]))
        for (r, _), a, b in zip(v, pp, ff): P[r] = a; F[r] = b
    np.save(out + 'train_patch.npy', P); np.save(out + 'train_fmed.npy', F); m.to_csv(out + 'train_meta.csv', index=False); print('train', P.shape)

if __name__ == '__main__':
    if sys.argv[1] == 'train':
        out = sys.argv[2].rstrip('/') + '/'; os.makedirs(out, exist_ok=True); build_train(out)
    elif sys.argv[1] == 'ext':
        out = sys.argv[2].rstrip('/') + '/'; os.makedirs(out, exist_ok=True); newp = '--new-palette' in sys.argv
        for w in ('suas', 'ts', 'raptor'):
            P, F, y = build_ext(w, newp); np.save(out + w + '_patch.npy', P); np.save(out + w + '_fmed.npy', F)
            if y is not None: np.save(out + w + '_y.npy', y)
            print(w, P.shape)
