"""HF（Manishsahu53 熱像）模組表與小圖。三步：
  det     用 Zenodo 16420123 訓練的 YOLOv8s 模組偵測器（權重 weights/hotspot_branch/orig_zenodo_yolov8s_module_det.pt）對 HF 灰階圖推論 -> 偵測框 json
  table   原 v11/rext2.py：segment() 切模組 -> hf_table.pkl（每模組一列）、hf_patch.npy（96x48 灰階）、hf_fmed.npy（逐幀中位數）
  folds   原 v11/prep11.py 的 hfS{k}_y.npy／hfS{k}_w.npy（半邊 k 的正例＋隨機 8000 負例；負例權重 0.3）
用法:
  python prep_hf.py det   WEIGHTS.pt OUT_DET1.json OUT_DET2.json
  python prep_hf.py table DET1.json DET2.json OUT_DIR
  python prep_hf.py folds OUT_DIR FOLDS.csv        （FOLDS.csv = rext2_folds.csv：每個 Day_Plot 群屬於哪半邊）
環境變數：HSB_HF 指向含 embedded/（Plot_16）與 embedded2/（Plot_17、18）的資料夾，各有 boxes.json 與 PNG。"""
import sys, os, json
import numpy as np, pandas as pd, cv2
from common import *
from prep10 import warp
from seg_hf import segment
HF = os.environ.get('HSB_HF', '').rstrip('/') + '/'
D1 = HF + 'embedded/'; D2 = HF + 'embedded2/'
NEG = 8000; NEGW = 0.3

def run_det(weights, out1, out2, jpg_q=95):
    """偵測器輸入：灰階化 -> 單通道 JPEG（品質 95）-> 以彩色讀回（三通道相同）。灰階化的方式兩批不同（用原偵測結果核對出來的，原 hfgray*/ 影像已不在）：
      Plot_16（embedded/）：cv2.imread(png, 0)；用原結果核對，494 張影像的框與信心值逐一相同。
      Plot_17、18（embedded2/）：cv2.cvtColor(cv2.imread(png), COLOR_BGR2GRAY)；用原表的模組外接矩形核對（見 README）。"""
    from ultralytics import YOLO
    m = YOLO(weights)
    for d, out in ((D1, out1), (D2, out2)):
        box = json.load(open(d + 'boxes.json')); res = {}
        for k in sorted(box):
            g = cv2.imread(d + k + '.png', 0) if d == D1 else cv2.cvtColor(cv2.imread(d + k + '.png'), cv2.COLOR_BGR2GRAY)
            g = cv2.imdecode(cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, jpg_q])[1], 1)
            r = m.predict(g, imgsz=640, conf=0.25, verbose=False)[0]
            res[k] = [dict(b=[float(v) for v in x.xyxy[0]], c=float(x.conf[0])) for x in r.boxes]
        json.dump(res, open(out, 'w'))
        print(d, len(res), sum(len(v) for v in res.values()), flush=True)

def feats(gb, g, poly):
    c = poly.mean(0); pi = c + (poly - c) * 0.85; m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [pi.astype(np.int32)], 1)
    v = gb[m > 0]
    if len(v) < 30: return None
    po = c + (poly - c) * 1.25; mo = np.zeros(g.shape, np.uint8); cv2.fillPoly(mo, [po.astype(np.int32)], 1); ring = (mo > 0) & (m == 0) & (g > 5)
    med = np.median(v); p99 = np.percentile(v, 99); rg = np.median(g[ring]) if ring.sum() > 20 else med
    return dict(d_max=float(v.max() - med), loc=float(p99 - rg), d_p99=float(p99 - med))

def run_table(det1, det2, out):
    box = json.load(open(D1 + 'boxes.json')); det = json.load(open(det1)); src = {k: D1 for k in box}
    b2 = json.load(open(D2 + 'boxes.json')); det.update(json.load(open(det2))); box.update(b2); src.update({k: D2 for k in b2})
    rows = []; P = []; F = []
    for k in sorted(box):
        im = cv2.imread(src[k] + k + '.png'); polys, g0 = segment(im, det.get(k, []), conf=0.35)
        if not polys: continue
        keep = np.zeros(g0.shape, np.uint8)
        for p in polys: cv2.fillPoly(keep, [p.astype(np.int32)], 1)
        g = g0 * keep; gb = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5); fm = float(np.median(g[g > 0])) if (g > 0).any() else 1.
        cells = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in box[k]['boxes']]
        for mi, poly in enumerate(polys):
            f = feats(gb, g, poly)
            if f is None: continue
            nc = sum(cv2.pointPolygonTest(poly.astype(np.float32), (float(cx), float(cy)), True) >= -3 for cx, cy in cells)
            x0, y0 = poly.min(0); x1, y1 = poly.max(0); tk = k.split('_')
            rows.append(dict(frame=k, mi=mi, x0=x0, y0=y0, x1=x1, y1=y1, y=int(nc > 0), ncell=nc, nbox=len(cells), conf=1.0, group='_'.join(tk[:3]), plot='_'.join(tk[1:3]), src='p16' if src[k] == D1 else 'p1718', poly=poly, **f)); P.append(warp(g, poly)); F.append(fm)
    t = pd.DataFrame(rows); t['key'] = t.frame + '|' + t.mi.astype(str)
    os.makedirs(out, exist_ok=True); out = out.rstrip('/') + '/'
    t.to_pickle(out + 'hf_table.pkl'); np.save(out + 'hf_patch.npy', np.stack(P)); np.save(out + 'hf_fmed.npy', np.array(F, np.float32))
    print('frames', t.frame.nunique(), 'modules', len(t), 'pos', int(t.y.sum()))

def run_folds(out, folds_csv):
    out = out.rstrip('/') + '/'; t = pd.read_pickle(out + 'hf_table.pkl')
    fold = pd.read_csv(folds_csv).set_index('group').fold; t['fold'] = t.group.map(fold)
    for k in (0, 1):
        d = t[t.fold == k]; pos = d.index[d.y == 1].values; neg = d.index[d.y == 0].values; neg = np.random.default_rng(100 + k).choice(neg, min(NEG, len(neg)), replace=False)
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int); w = np.concatenate([np.ones(len(pos)), np.full(len(neg), NEGW)])
        np.save(out + f'hfS{k}_y.npy', y); np.save(out + f'hfS{k}_w.npy', w); print(f'hfS{k}', len(pos), 'pos', len(neg), 'neg')

if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'det': run_det(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == 'table': run_table(*sys.argv[2:5])
    elif c == 'folds': run_folds(*sys.argv[2:4])
