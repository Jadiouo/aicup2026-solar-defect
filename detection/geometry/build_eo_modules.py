# -*- coding: utf-8 -*-
"""EO 模組四邊形：單類模組幾何模型（YOLO11s-seg）的原始預測 -> 剪黑區 -> 四邊形 -> NMS。

做兩種輸出（對同一份原始預測、同一批物件、同樣順序）：
  v2（rect）  ：非黑剪裁後最大連通塊的凸包，取 minAreaRect，依 conf 由大到小做 NMS（交集／較小面積 > 0.5 丟棄）。
                這組四邊形用來把 EO crack 遮罩對到「同一片模組」（序號即模組序號）。
  v3（hyb4000）：同一批物件，凸包面積 >= 4000 px 的改用「外包四邊形」（反覆刪去新增面積最小的邊、延伸相鄰邊求交點），
                其餘仍是 minAreaRect；框數與序號與 v2 相同。提交檔的 crack 四邊形用這一組。
輸入：work/geometry/test_finalEO.json（infer_geometry.py 的輸出，或隨包 assets/raw_detections/geometry_eo_raw.json）。
輸出：work/geometry/eo_modules_v2.json、eo_modules_v3.json（key 為 test/EO/image/test_XXX.jpg，值為四邊形清單）。
原始程式：幾何模型流程的快取、實驗、測試建置三支程式（不隨包）（只保留 EO、conf 0.25、NMS 0.5、rect 與 hyb4000 兩種擬合；邏輯未改）。

用法：python detection/geometry/build_eo_modules.py [--raw assets/raw_detections/geometry_eo_raw.json] [--img-dir data/test/EO/image] [--out-dir work/geometry]
"""
import argparse, json, os, sys
import cv2, numpy as np
from shapely.geometry import Polygon
from multiprocessing.pool import ThreadPool

def quad_from_hull(h, kind, area=None):
    h = np.asarray(h, np.float32)
    if kind.startswith("hyb"):   # hyb<T>: 面積(像素)>=T 用 encl4，否則 rect
        T = float(kind[3:]); return quad_from_hull(h, "encl4" if (area or 0) >= T else "rect", area)
    rect = cv2.boxPoints(cv2.minAreaRect(h))
    if kind == "rect": return rect
    if kind == "rect_area":
        ra = cv2.contourArea(rect.astype(np.float32)); f = min(1.0, max(0.9, np.sqrt(area / ra))) if ra > 0 and area else 1.0
        c = rect.mean(0); return (rect - c) * f + c
    if kind == "quad4":
        per = cv2.arcLength(h, True); lo, hi = 0.0, 0.3 * per
        best = None
        for _ in range(30):
            mid = (lo + hi) / 2; a = cv2.approxPolyDP(h, mid, True).reshape(-1, 2)
            if len(a) > 4: lo = mid
            else:
                hi = mid
                if len(a) == 4: best = a
        if best is None: return rect
        # reject if much worse than rect in area ratio to hull
        return best.astype(np.float32)
    if kind == "quad4_safe":   # quad4 but only if its area >= 0.97 hull area (not cutting corners) else rect
        q = quad_from_hull(h, "quad4"); ha = cv2.contourArea(h)
        if cv2.contourArea(q.astype(np.float32)) >= 0.97 * ha and Polygon(q).is_valid: return q
        return rect
    if kind == "hull": return h if len(h) >= 4 else rect
    if kind == "poly":
        a = cv2.approxPolyDP(h, 0.01 * cv2.arcLength(h, True), True).reshape(-1, 2).astype(np.float32)
        return a if len(a) >= 4 else rect
    if kind == "hull_s":
        a = cv2.approxPolyDP(h, 0.7, True).reshape(-1, 2).astype(np.float32)
        return a if len(a) >= 4 else (h if len(h) >= 4 else rect)
    if kind == "hull_s2":
        a = cv2.approxPolyDP(h, 1.5, True).reshape(-1, 2).astype(np.float32)
        return a if len(a) >= 4 else (h if len(h) >= 4 else rect)
    if kind == "encl4":
        q = enclosing_quad(h)
        return q if q is not None and Polygon(q).is_valid and cv2.contourArea(q.astype(np.float32)) <= 1.02 * cv2.contourArea(rect.astype(np.float32)) else rect
    if kind == "encl4_cut":   # smaller of enclosing quad (shrunk to hull-area+) -- uses quad4 vertices projected: pick min-area among rect/encl
        q = enclosing_quad(h)
        return q if q is not None and Polygon(q).is_valid and cv2.contourArea(q.astype(np.float32)) <= cv2.contourArea(rect.astype(np.float32)) else rect
    raise ValueError(kind)

def _isect(p1, p2, p3, p4):
    d1 = p2 - p1; d2 = p4 - p3; den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9: return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1

def enclosing_quad(h):
    """凸包 -> 反覆刪去「刪除後新增面積最小」的邊，延伸相鄰兩邊求交點，得到包住凸包的四邊形。"""
    P = [np.asarray(p, np.float64) for p in cv2.approxPolyDP(np.asarray(h, np.float32), 0.5, True).reshape(-1, 2)]
    if len(P) < 4: return None
    while len(P) > 4:
        n = len(P); best = None
        for i in range(n):
            a, b, c, d = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
            x = _isect(a, b, c, d)   # lines (a,b) and (c,d) ; removes edge b-c
            if x is None: continue
            # area of triangle b,x,c added
            add = 0.5 * abs((b[0] - x[0]) * (c[1] - x[1]) - (b[1] - x[1]) * (c[0] - x[0]))
            # x must lie on the outer side (beyond b and c) : check convexity sign
            if best is None or add < best[0]: best = (add, i, x)
        if best is None: return None
        _, i, x = best; n = len(P); j = (i + 1) % n
        newP = [P[k] for k in range(n) if k not in (i, j)]
        pos = i if i < j else 0
        newP.insert(min(i, len(newP)), x) if i < j else newP.append(x)
        P = newP
    return np.array(P, np.float32)

def nms_idx(rects, thr):
    """以 rect 四邊形做 NMS（同 v2），回傳保留的原始索引（依 conf 降序、穩定排序）。"""
    order = sorted(range(len(rects)), key=lambda i: -rects[i][0]); keep = []; polys = []
    for i in order:
        p = Polygon(rects[i][1])
        if not p.is_valid or p.area <= 0: continue
        if thr < 1 and any(p.intersection(r).area / min(p.area, r.area) > thr for r in polys): continue
        keep.append(i); polys.append(p)
    return keep



def proc_obj(pts, gray, thr=10):
    """原始多邊形 -> 非黑剪裁後最大連通塊的凸包與面積（原程式 v3/cache.py）。"""
    h, w = gray.shape
    p = np.asarray(pts, np.float32).round().astype(np.int32)
    x0 = max(p[:, 0].min() - 4, 0); y0 = max(p[:, 1].min() - 4, 0); x1 = min(p[:, 0].max() + 5, w); y1 = min(p[:, 1].max() + 5, h)
    if x1 <= x0 or y1 <= y0: return None
    q = p - [x0, y0]; sub = gray[y0:y1, x0:x1]
    m0 = np.zeros(sub.shape, np.uint8); cv2.fillPoly(m0, [q], 1)
    m = m0 & (sub > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return dict(hull=None)
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 30: return dict(hull=None)
    return dict(hull=(cv2.convexHull(c).reshape(-1, 2) + [x0, y0]).astype(np.float32), area=float(cv2.contourArea(c)))


CONF, NMS_THR = 0.25, 0.5


def make(args):
    key, raw, img_dir = args
    fid = os.path.basename(key)[:-4]
    gray = cv2.imread(f"{img_dir}/{fid}.jpg", 0)
    items = []
    for o in raw.get(fid, []):
        if o["conf"] < CONF or len(o["pts"]) < 3: continue
        d = proc_obj(o["pts"], gray)
        if d and d.get("hull") is not None: items.append((o["conf"], d))
    rects = [(c, quad_from_hull(d["hull"], "rect")) for c, d in items]
    keep = nms_idx(rects, NMS_THR)
    r = lambda q: [[round(float(x), 1), round(float(y), 1)] for x, y in q]
    v2 = [r(quad_from_hull(items[i][1]["hull"], "rect", items[i][1].get("area"))) for i in keep]
    v3 = [r(quad_from_hull(items[i][1]["hull"], "hyb4000", items[i][1].get("area"))) for i in keep]
    return key, v2, v3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="assets/raw_detections/geometry_eo_raw.json")
    ap.add_argument("--img-dir", default="data/test/EO/image")
    ap.add_argument("--out-dir", default="work/geometry")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    raw = json.load(open(a.raw))
    names = sorted(f for f in os.listdir(a.img_dir) if f.endswith(".jpg"))
    jobs = [(f"test/EO/image/{n}", raw, a.img_dir) for n in names]
    with ThreadPool(a.threads) as p:
        res = p.map(make, jobs)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({k: v2 for k, v2, _ in res}, open(f"{a.out_dir}/eo_modules_v2.json", "w"))
    json.dump({k: v3 for k, _, v3 in res}, open(f"{a.out_dir}/eo_modules_v3.json", "w"))
    print("EO images", len(res), "modules", sum(len(v2) for _, v2, _ in res))


if __name__ == "__main__":
    main()
