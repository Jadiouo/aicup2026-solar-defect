"""跨幀實體表：把近重複影像幀裡「同一片實體模組」連成同一個 entity。

用途
  test 影像的 IR 模組大量在鄰近幀重複出現（同一片陣列從不同位置拍）。本腳本對候選影像對做
  SIFT 特徵比對加 RANSAC 單應性，把 A 幀的模組多邊形投影到 B 幀，用凸包 IoU 加匈牙利一對一
  配對（IoU >= 0.5 成邊），再以 Kruskal 依邊權重串接成實體（同一影像不可在同一實體內出現兩次）。
  輸出的 entity_new 是後續「跨幀傳播」「節點圖」「實體平均 cnn_em」「LLP」的共同分群鍵。

輸入
  --split test|train
  --modality gray|color    只對 test 有意義：gray＝灰階 IR 496 張，color＝偽色 IR 200 張（先還原成灰階）
  --meta      模組 crop 包的 {split}_meta.parquet（欄位 image_key, obj_idx, source, is_color；
              由 ranking/cnn/build_crop_pack.py 產生）；用來決定影像清單與每張圖的模組數
  --polys     test 的模組多邊形來源 JSON（key＝影像相對路徑，值＝物件陣列）；預設為偵測基準提交檔
  --data-root 競賽資料夾（內含 train/、test/）
輸出（--out）
  edges_{split}_{modality}.parquet、pairs_{split}_{modality}.parquet、entities_{split}_{modality}.parquet
  （欄位 image_key, obj_idx, entity_new）

指令範例
  python ranking/entities/build_entities.py --split test --modality color --out work/ranking/entities
  python ranking/entities/build_entities.py --split test --modality gray  --out work/ranking/entities
  python ranking/entities/build_entities.py --split train                 --out work/ranking/entities

已知不確定性
  - 單執行緒，全自動；不看影像內容做人工挑選。
  - test 沒有 GT，串接正確率只能由 train 驗證（灰階 train 一致率 0.9856，來源：比賽期間的實驗紀錄（不隨包））推論；
    相鄰相似模組可能被錯併（偽色版最大實體 28 次出現）。
  - 比賽期間偽色版與灰階版在兩個獨立腳本內，演算法相同；這裡合併為 --modality 參數。
  - 灰階版另有一步「循環一致性」修剪（見 cycle_check.py），最終灰階實體表是修剪後的 v2。
"""
import argparse, json, os, re, sys
import numpy as np, cv2, pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
cv2.setNumThreads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["train", "test"])
ap.add_argument("--modality", default="gray", choices=["gray", "color"])
ap.add_argument("--meta", default=None, help="預設 work/ranking/crop_pack/{split}_meta.parquet")
ap.add_argument("--polys", default="work/chain/sub48_best.json")
ap.add_argument("--data-root", default="data")
ap.add_argument("--out", default="work/ranking/entities")
ap.add_argument("--k", type=int, default=12)
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--min_inl", type=int, default=25)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = f"{a.split}_{a.modality}" if a.split == "test" else "train"
META = a.meta or f"work/ranking/crop_pack/{a.split}_meta.parquet"
m = pd.read_parquet(META)
if a.split == "train":
    m = m[m.source == "official"]
else:
    m = m[m.is_color == (1 if a.modality == "color" else 0)]
keys = sorted(m.image_key.unique())
if a.limit:
    keys = keys[: a.limit]
kset = set(keys)
polys = {}
if a.split == "train":
    for k in keys:
        d = json.load(open(f'{a.data_root}/{k.replace("/image/", "/label/")[:-4]}.json'))
        polys[k] = [np.array(s["points"], np.float32) for s in d["shapes"]]
else:
    sub = json.load(open(a.polys, encoding="utf-8"))
    for k in keys:
        polys[k] = [np.array(o["points"], np.float32) for o in sub[k]]
for k, g in m[m.image_key.isin(kset)].groupby("image_key"):
    assert len(g) == len(polys[k]), k

if a.modality == "color" and a.split == "test":
    from common.ir_normalize import decode
    def load(k):
        return decode(cv2.imread(f"{a.data_root}/{k}", cv2.IMREAD_COLOR))
else:
    def load(k):
        return cv2.imread(f"{a.data_root}/{k}", cv2.IMREAD_GRAYSCALE)

sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
cl = cv2.createCLAHE(3.0, (8, 8))
F, TH, W, Hh = {}, {}, 640, 512
for k in keys:
    g = load(k); Hh, W = g.shape
    msk = cv2.dilate((g > 8).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)); msk = cv2.erode(msk, np.ones((9, 9), np.uint8))
    e = cl.apply(g); fs = []
    for img, mk in ((e, msk), (e[:, ::-1].copy(), msk[:, ::-1].copy())):
        kp, de = sift.detectAndCompute(img, mk)
        fs.append((np.float32([p.pt for p in kp]).reshape(-1, 2), None if de is None else de.astype(np.uint8)))
    F[k] = fs
    TH[k] = cv2.resize(g, (32, 26), interpolation=cv2.INTER_AREA).astype(np.float32)
print("feat done", len(keys), flush=True)

# 候選對：縮圖相關（取 4 種翻轉最大值）的 kNN，加檔號 ±3
T = np.stack([TH[k] for k in keys])
def z(x):
    x = x.reshape(len(x), -1); x = x - x.mean(1, keepdims=True); return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
vars_ = [T, T[:, ::-1], T[:, :, ::-1], T[:, ::-1, ::-1]]
Zs = [z(v) for v in vars_]; Z0 = Zs[0]
S = np.max([Z0 @ zz.T for zz in Zs], axis=0); np.fill_diagonal(S, -9)
num = {k: int(re.search(r"(\d+)\.jpg", k).group(1)) for k in keys}; byn = {v: k for k, v in num.items()}
pairs = set()
for i, k in enumerate(keys):
    for j in np.argsort(-S[i], kind="stable")[: a.k]:
        pairs.add(tuple(sorted((k, keys[j]))))
    for d in range(1, 4):
        if num[k] + d in byn:
            pairs.add(tuple(sorted((k, byn[num[k] + d]))))
pairs = sorted(pairs); print("pairs", len(pairs), flush=True)

bf = cv2.BFMatcher(cv2.NORM_L2)
def ptf(P, Hm):
    P = np.asarray(P, np.float64).reshape(-1, 2); q = np.c_[P, np.ones(len(P))] @ Hm.T; return (q[:, :2] / q[:, 2:3]).astype(np.float32)
def reg(ka, kb):
    best = None
    pa, da = F[ka][0]
    if da is None or len(pa) < 30: return None
    for flip in (0, 1):
        pb, db = F[kb][flip]
        if db is None or len(pb) < 30: continue
        mm = bf.knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
        good = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
        if len(good) < a.min_inl: continue
        s = pa[[x.queryIdx for x in good]]; d = pb[[x.trainIdx for x in good]]
        Hm, inl = cv2.findHomography(s, d, cv2.RANSAC, 3.0)
        if Hm is None: continue
        n = int(inl.sum())
        sc = float(np.sqrt(abs(np.linalg.det(Hm[:2, :2]))))
        if n < a.min_inl or not (0.5 < sc < 2) or abs(Hm[2, 0]) > 1e-3 or abs(Hm[2, 1]) > 1e-3: continue
        # 鏡像需要明顯更多內點才採用
        if best is None or n > best[0] * (1.0 if flip == 0 else 1.5): best = (n, Hm, flip)
    return best
def hull(P): return cv2.convexHull(P.astype(np.float32)).reshape(-1, 2)
def iou(P, Q):
    ar = cv2.contourArea(P); aq = cv2.contourArea(Q)
    if ar < 1 or aq < 1: return 0.0
    i, _ = cv2.intersectConvexConvex(P, Q)
    return float(i) / (ar + aq - i) if i > 0 else 0.0

rows = []; pq = []
for pi, (ka, kb) in enumerate(pairs):
    r = reg(ka, kb)
    if r is None: continue
    n, Hm, flip = r
    A = [hull(p) for p in polys[ka]]; B = [hull(p) for p in polys[kb]]
    PA = []
    for p in polys[ka]:
        q = ptf(p, Hm)
        if flip: q[:, 0] = W - 1 - q[:, 0]
        PA.append(hull(q))
    M = np.zeros((len(A), len(B)))
    for i, P in enumerate(PA):
        for j, Q in enumerate(B):
            if np.abs(P.mean(0) - Q.mean(0)).max() < 150: M[i, j] = iou(P, Q)
    ri, ci = linear_sum_assignment(-M); nm = 0
    for i, j in zip(ri, ci):
        if M[i, j] >= a.iou:
            nm += 1; srt = np.sort(M[i])[::-1]
            rows.append((ka, i, kb, j, float(M[i, j]), n, flip, float(srt[1]) if len(srt) > 1 else 0.0))
    pq.append((ka, kb, n, flip, nm))
    if pi % 500 == 0: print(pi, len(rows), flush=True)
E_ = pd.DataFrame(rows, columns=["xa", "ia", "xb", "ib", "iou", "n_inl", "flip", "second"])
E_.to_parquet(f"{a.out}/edges_{tag}.parquet")
pd.DataFrame(pq, columns=["a", "b", "n", "flip", "nm"]).to_parquet(f"{a.out}/pairs_{tag}.parquet")

# Kruskal 串接，同圖重複則拒絕
nodes = [(k, i) for k in keys for i in range(len(polys[k]))]; idx = {n: i for i, n in enumerate(nodes)}
par = list(range(len(nodes))); imgs = [{n[0]} for n in nodes]
def f(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
E_["w"] = E_.iou * E_.n_inl / (E_.n_inl + 50) * (1 - 0.3 * (E_.second > 0.3))
rej = 0
for r in E_.sort_values("w", ascending=False).itertuples():
    ra, rb = f(idx[(r.xa, r.ia)]), f(idx[(r.xb, r.ib)])
    if ra == rb: continue
    if imgs[ra] & imgs[rb]: rej += 1; continue
    if len(imgs[ra]) < len(imgs[rb]): ra, rb = rb, ra
    par[rb] = ra; imgs[ra] |= imgs[rb]
root = np.array([f(i) for i in range(len(nodes))]); _, ent = np.unique(root, return_inverse=True)
out = pd.DataFrame(nodes, columns=["image_key", "obj_idx"]); out["entity_new"] = ent
out.to_parquet(f"{a.out}/entities_{tag}.parquet")
print("edges", len(E_), "rejected", rej, "entities", len(set(ent)), "modules", len(nodes))
