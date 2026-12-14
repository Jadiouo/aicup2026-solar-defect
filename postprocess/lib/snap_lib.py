# -*- coding: utf-8 -*-
"""r122：用黑色遮罩把預測 polygon 貼齊模組邊界。方法 M1 獨立塊替換、M2 分區貼邊、M3 只貼外緣、M4 組合。
座標慣例：連續座標，像素 (i,j) 覆蓋 [j,j+1]x[i,i+1]（與 r16 的 contour+0.5 一致）。
黑色 = 灰階 <= T。所有函式只讀取影像做像素運算。"""
import os, sys, json
import numpy as np, cv2
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from common import local_eval as L

CLS = ('solar_panel', 'hotspot', 'crack')


def img_path(k):
    for c in (k, 'data/' + k):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(k)


def pkey(pts):
    return json.dumps(pts)


# ---------------------------------------------------------------- r16 的向量式 clip（現行提交檔的規格）
def nonblack_vec(nb, buf=0.5):
    cs, _ = cv2.findContours(nb, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    u = unary_union([p.buffer(0) for p in (Polygon(c[:, 0, :] + 0.5) for c in cs if len(c) >= 3) if p.area > 0])
    return u.buffer(buf) if buf else u


def to_pts(g, max_pts=100):
    if g is None or g.is_empty:
        return None
    if g.geom_type != 'Polygon':
        g = max([x for x in getattr(g, 'geoms', []) if x.geom_type == 'Polygon'], key=lambda x: x.area, default=None)
        if g is None:
            return None
    pts = list(g.exterior.coords)[:-1]
    tol = 0.1
    while len(pts) > max_pts:
        pts = list(g.simplify(tol).exterior.coords)[:-1]
        tol *= 2
    return [[round(x, 2), round(y, 2)] for x, y in pts]


def clip_pts(pts, nbv):
    """r16 clip0.5：與 apply.py 相同的退回規則（交集後面積<0.5 倍或空 → 原樣）。"""
    p = L.make_polygon(pts)
    if p.is_empty:
        return pts
    q = to_pts(p.intersection(nbv))
    if q is None or len(q) < 3 or Polygon(q).area < 0.5 * p.area:
        return pts
    if Polygon(q).area < p.area - 1e-6:
        return q
    return pts


# ---------------------------------------------------------------- 四邊形擬合
def _approx4(cnt, peri):
    """approxPolyDP 掃 epsilon，回傳恰 4 點的結果，否則 None。"""
    eps = 0.6
    last = None
    while eps < 0.3 * peri:
        a = cv2.approxPolyDP(cnt.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
        if len(a) == 4:
            return a.astype(np.float64)
        if len(a) < 4:
            return None
        eps *= 1.12
    return None


def _line_intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    d = vx1 * vy2 - vy1 * vx2
    if abs(d) < 1e-6:
        return None
    t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / d
    return np.array([x1 + t * vx1, y1 + t * vy1])


def fit_quad(cnt, mode='refine'):
    """cnt：邊界像素中心座標 (N,2) float（任意單位）。回傳 (4x2 頂點 或 None, 方式標籤)。
    mode: approx（approxPolyDP→4；失敗退 minAreaRect）、refine（approx + 各邊重新擬合直線取交點）、rect（minAreaRect）"""
    cnt = np.asarray(cnt, np.float64)
    if len(cnt) < 4:
        return None, 'fail'
    peri = cv2.arcLength(cnt.astype(np.float32).reshape(-1, 1, 2), True)
    if mode == 'rect':
        r = cv2.minAreaRect(cnt.astype(np.float32))
        return cv2.boxPoints(r).astype(np.float64), 'rect'
    a = _approx4(cnt, peri)
    if a is None:
        hull = cv2.convexHull(cnt.astype(np.float32))
        r = cv2.minAreaRect(hull)
        return cv2.boxPoints(r).astype(np.float64), 'rect_fallback'
    if mode == 'approx':
        return a, 'approx4'
    # refine：每個輪廓點歸到最近的邊，丟掉兩端 15%
    lines = []
    for k in range(4):
        p0, p1 = a[k], a[(k + 1) % 4]
        d = p1 - p0
        ln = np.hypot(*d)
        if ln < 1e-6:
            return a, 'approx4'
        u = d / ln
        rel = cnt - p0
        tpar = rel @ u
        perp = rel @ np.array([-u[1], u[0]])
        sel = (tpar > 0.15 * ln) & (tpar < 0.85 * ln) & (np.abs(perp) < max(2.0, 0.08 * ln))
        # 只取這個邊最近的點（距其他邊更遠）
        if sel.sum() < 4:
            return a, 'approx4'
        pts = cnt[sel].astype(np.float32)
        lines.append(cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten().astype(np.float64))
    out = []
    for k in range(4):
        v = _line_intersect(lines[k - 1], lines[k])  # 邊 k-1 與邊 k 的交點 = 頂點 k
        if v is None or np.hypot(*(v - a[k])) > max(3.0, 0.2 * peri / 4):
            v = a[k]
        out.append(v)
    return np.array(out), 'refine4'


def quad_from_polygon(p):
    """任意 polygon → 4 點（approxPolyDP 到 4，否則 minAreaRect）。4 點的原樣回傳。"""
    pts = np.array(p.exterior.coords)[:-1]
    if len(pts) == 4:
        return pts
    a = _approx4(pts, cv2.arcLength(pts.astype(np.float32).reshape(-1, 1, 2), True))
    if a is not None:
        return a
    return cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(pts.astype(np.float32)))).astype(np.float64)


def outset(quad, r):
    """把輪廓通過邊界像素中心的四邊形外擴 r（mitre），還原成像素邊界。"""
    q = Polygon(quad)
    if not q.is_valid:
        q = q.buffer(0)
    b = q.buffer(r, join_style=2, mitre_limit=6)
    if b.geom_type == 'Polygon' and len(b.exterior.coords) == 5:
        return np.array(b.exterior.coords)[:-1]
    return np.array(q.exterior.coords)[:-1]


def mask_contour(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea if False else len)
    return c[:, 0, :].astype(np.float64)


def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


# ---------------------------------------------------------------- 影像層級快取
class Img:
    def __init__(self, key, T, delta=0.0):
        self.key, self.T, self.delta = key, T, delta
        self.g = cv2.imread(img_path(key), 0)
        self.H, self.W = self.g.shape
        self.nb = (self.g > T).astype(np.uint8)
        self._cc = None
        self._vec = None

    def cc(self):
        if self._cc is None:
            self._cc = cv2.connectedComponentsWithStats(self.nb, connectivity=4)
        return self._cc

    def vec(self, buf=0.5):
        if self._vec is None:
            self._vec = {}
        if buf not in self._vec:
            self._vec[buf] = nonblack_vec(self.nb, buf)
        return self._vec[buf]

    def lookup(self, xs, ys):
        """連續座標 → 非黑 (1) / 黑 (0)；影像外視為黑。"""
        xi, yi = np.floor(xs).astype(int), np.floor(ys).astype(int)
        ok = (xi >= 0) & (xi < self.W) & (yi >= 0) & (yi < self.H)
        out = np.zeros(len(xs), np.uint8)
        out[ok] = self.nb[yi[ok], xi[ok]]
        return out


# ---------------------------------------------------------------- M1 獨立塊替換
def m1(img, polys, d, fit='refine', min_iou=0.5):
    """polys: {pk: shapely}。回傳 {pk: (new_pts or None, tag)}。"""
    n, lab, stats, _ = img.cc()
    cnt = {}
    where = {}
    for k, p in polys.items():
        if p.is_empty:
            continue
        c = p.centroid
        xi, yi = int(np.floor(c.x)), int(np.floor(c.y))
        if not (0 <= xi < img.W and 0 <= yi < img.H):
            continue
        l = lab[yi, xi]
        if l == 0:
            continue
        where[k] = l
        cnt[l] = cnt.get(l, 0) + 1
    out = {}
    for k, l in where.items():
        if cnt[l] != 1:
            out[k] = (None, 'multi')
            continue
        x, y, w, h, a = stats[l]
        if a < 20:
            out[k] = (None, 'tiny')
            continue
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        m = (lab[y0:y + h + 2, x0:x + w + 2] == l)
        c = mask_contour(m)
        if c is None or len(c) < 4:
            out[k] = (None, 'nocnt')
            continue
        q, tag = fit_quad(c, fit)
        if q is None:
            out[k] = (None, 'fail')
            continue
        q = outset(q + np.array([x0, y0]) + 0.5, 0.5 - img.delta)
        newp = Polygon(q)
        if not newp.is_valid:
            newp = newp.buffer(0)
        P = polys[k]
        if newp.is_empty or newp.area <= 0 or iou(newp, P) < min_iou:
            out[k] = (None, 'iou_low')
            continue
        if d is not None and newp.difference(P.buffer(d)).area > 0.01 * newp.area:
            out[k] = (None, 'beyond_d')
            continue
        out[k] = ([[round(float(a_), 2), round(float(b_), 2)] for a_, b_ in q], tag)
    return out


# ---------------------------------------------------------------- M2 分區貼邊
S2 = 2


def _raster(poly_list, shape, x0, y0, S):
    r = np.zeros(shape, np.uint8)
    for p in poly_list:
        if p.is_empty:
            continue
        geoms = p.geoms if p.geom_type == 'MultiPolygon' else [p]
        for g in geoms:
            if g.geom_type != 'Polygon':
                continue
            pts = (np.array(g.exterior.coords)[:-1] - [x0, y0]) * S - 0.5
            cv2.fillPoly(r, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return r


def m2(img, polys, d, fit='refine', min_iou=0.5, margin=1.0):
    out = {}
    items = list(polys.items())
    for k, P in items:
        if P.is_empty:
            continue
        x0f, y0f, x1f, y1f = P.buffer(d + 3).bounds
        x0, y0 = max(int(np.floor(x0f)), 0), max(int(np.floor(y0f)), 0)
        x1, y1 = min(int(np.ceil(x1f)), img.W), min(int(np.ceil(y1f)), img.H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            out[k] = (None, 'small')
            continue
        S = S2
        shape = ((y1 - y0) * S, (x1 - x0) * S)
        nbc = cv2.resize(img.nb[y0:y1, x0:x1], (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        Pr = _raster([P], shape, x0, y0, S)
        box = P.buffer(d + 3)
        others = [q for k2, q in items if k2 != k and not q.is_empty and q.intersects(box) and iou(P, q) < 0.9]
        dP = cv2.distanceTransform((1 - Pr).astype(np.uint8), cv2.DIST_L2, 5)
        if others:
            Or = _raster(others, shape, x0, y0, S)
            dO = cv2.distanceTransform((1 - Or).astype(np.uint8), cv2.DIST_L2, 5)
        else:
            dO = np.full(shape, 1e9, np.float32)
        allowed = (nbc > 0) & (dP <= d * S) & (dP <= dO + 1e-3)
        core = cv2.erode(Pr, np.ones((3, 3), np.uint8), iterations=int(np.ceil(margin * S))) & nbc
        if core.sum() == 0:
            core = Pr & nbc
        if core.sum() == 0:
            out[k] = (None, 'nocore')
            continue
        n, lab = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
        ls = np.bincount(lab[core > 0], minlength=n)
        ls[0] = 0
        l = int(ls.argmax())
        if l == 0:
            out[k] = (None, 'nocore')
            continue
        m = (lab == l)
        c = mask_contour(m)
        if c is None or len(c) < 4:
            out[k] = (None, 'nocnt')
            continue
        q, tag = fit_quad(c, fit)
        if q is None:
            out[k] = (None, 'fail')
            continue
        q = outset(q, 0.5 - img.delta * S)          # 仍在放大格座標：邊界像素中心 → 像素邊界（放大格 0.5）
        q = (q + 0.5) / S + np.array([x0, y0]) - 0.5 / S * 0 - 0.0
        # 放大格像素 (i,j) 覆蓋 [j,j+1]/S，中心座標 j → 連續座標 (j+0.5)/S；outset 已把中心外擴 0.5 格
        newp = Polygon(q)
        if not newp.is_valid:
            newp = newp.buffer(0)
        if newp.is_empty or newp.area <= 0 or iou(newp, P) < min_iou:
            out[k] = (None, 'iou_low')
            continue
        out[k] = ([[round(float(a_), 2), round(float(b_), 2)] for a_, b_ in q], tag)
    return out


# ---------------------------------------------------------------- M3 只貼外緣
def m3(img, polys, d, rotate=False, min_frac=0.6, mad_max=1.0, max_deg=3.0):
    out = {}
    for k, P in polys.items():
        if P.is_empty:
            continue
        q = quad_from_polygon(P)
        # 轉成逆時針，使外法向 = (dy, -dx)
        if Polygon(q).exterior.is_ccw is False:
            q = q[::-1]
        lines = []   # 每條邊的 (點, 方向)
        moved = 0
        for e in range(4):
            a, b = q[e], q[(e + 1) % 4]
            dv = b - a
            ln = float(np.hypot(*dv))
            lines.append((a.copy(), dv / ln, ln))
        newlines = []
        for e in range(4):
            a, u, ln = lines[e]
            n_out = np.array([u[1], -u[0]])
            ts = np.arange(0.1 * ln, 0.9 * ln + 1e-9, 1.0)
            if len(ts) < 3:
                newlines.append((a, u))
                continue
            ss = np.arange(-d, d + 1e-9, 0.25)
            X = a[0] + ts[:, None] * u[0] + ss[None, :] * n_out[0]
            Y = a[1] + ts[:, None] * u[1] + ss[None, :] * n_out[1]
            v = img.lookup(X.ravel(), Y.ravel()).reshape(X.shape)
            # 外側 ≥2px 全黑、內側起點為非黑 → 邊界
            offs = []
            ok_t = []
            for i in range(len(ts)):
                row = v[i]
                if row[0] == 0:          # 內側 d 處已是黑：邊落在黑區深處，這個樣本不用
                    continue
                z = np.where(row == 0)[0]
                if len(z) == 0:
                    continue
                j = z[0]
                # 之後 2px（8 格）都要是黑，避免雜點
                tail = row[j:j + 8]
                if len(tail) < 8 and j + len(tail) < len(row):
                    continue
                if tail.sum() != 0:
                    continue
                offs.append(ss[j] - 0.125 - img.delta)   # 邊界位於 ss[j-1] 與 ss[j] 之間；再往內縮 δ（遮罩暈邊的系統偏移）
                ok_t.append(ts[i])
            if len(offs) < min_frac * len(ts):
                newlines.append((a, u))
                continue
            offs = np.array(offs)
            ok_t = np.array(ok_t)
            med = np.median(offs)
            if np.median(np.abs(offs - med)) > mad_max:
                newlines.append((a, u))
                continue
            inl = np.abs(offs - med) <= 1.5
            moved += 1
            slope = 0.0
            c0 = med
            if rotate and inl.sum() >= 4:
                A = np.vstack([ok_t[inl] - ln / 2, np.ones(inl.sum())]).T
                sl, ic = np.linalg.lstsq(A, offs[inl], rcond=None)[0]
                if abs(np.degrees(np.arctan(sl))) <= max_deg:
                    slope, c0 = sl, ic
                else:
                    c0 = float(np.median(offs[inl]))
            else:
                c0 = float(np.median(offs[inl])) if inl.any() else med
            # 新直線：過 a + (ln/2)u + c0 n，方向 u 旋轉 atan(slope)
            ang = np.arctan(slope)
            u2 = np.array([np.cos(ang) * u[0] - np.sin(ang) * u[1], np.sin(ang) * u[0] + np.cos(ang) * u[1]])
            # 偏移量 s 沿 n_out 為正；旋轉後方向 u2，法向仍近似 n_out
            pt = a + (ln / 2) * u + c0 * n_out
            newlines.append((pt, u2))
        if moved == 0:
            out[k] = (None, 'nomove')
            continue
        verts = []
        for e in range(4):
            l1, l2 = newlines[e - 1], newlines[e]
            v = _line_intersect(np.r_[l1[1], l1[0]], np.r_[l2[1], l2[0]])
            if v is None:
                verts = None
                break
            verts.append(v)
        if verts is None:
            out[k] = (None, 'degenerate')
            continue
        verts = np.array(verts)
        newp = Polygon(verts)
        if not newp.is_valid or newp.area <= 0 or not (0.5 <= newp.area / P.area <= 2.0) or iou(newp, P) < 0.5:
            out[k] = (None, 'invalid')
            continue
        out[k] = ([[round(float(a_), 2), round(float(b_), 2)] for a_, b_ in verts], 'm3_%d' % moved)
    return out


# ---------------------------------------------------------------- 套用到一張影像的物件列表
def snap_polys(im, polys, cfg):
    """polys: {pkey: shapely}；cfg: dict(method, d, fit/rotate, clip)。回傳 {pkey: (new_pts|None, tag)}。"""
    meth, d = cfg['method'], cfg.get('d')
    if meth == 'CLIP':
        r = {}
        v = im.vec(0.5 - im.delta)
        for kk, p in polys.items():
            pts = [list(c) for c in list(p.exterior.coords)[:-1]] if not p.is_empty and p.geom_type == 'Polygon' else None
            r[kk] = (clip_pts(pts, v), 'clip') if pts else (None, 'none')
        return r
    if meth == 'M1':
        r = m1(im, polys, d, cfg.get('fit', 'refine'))
    elif meth == 'M2':
        r = m2(im, polys, d, cfg.get('fit', 'refine'))
    elif meth == 'M3':
        r = m3(im, polys, d, rotate=cfg.get('rotate', False))
    elif meth == 'M4':
        r1 = m1(im, polys, d, 'refine')
        r3 = m3(im, polys, d, rotate=True)
        r = {kk: (r1[kk] if (kk in r1 and r1[kk][0] is not None) else r3.get(kk, (None, 'none'))) for kk in polys}
    else:
        raise ValueError(meth)
    return r


def snap_objs(im, objs, cfg):
    """回傳 (新物件列表, tag 計數)。同影像 points 相同的物件映到相同的新 points；只動 points。
    不合格（點數 <3 或 >100、無效、面積 <=0）者退回原樣。cfg['clip'] 為真時，新 polygon 再做一次 r16 clip0.5。"""
    polys = {}
    for o in objs:
        kk = pkey(o['points'])
        if kk not in polys:
            polys[kk] = L.make_polygon(o['points'])
    r = snap_polys(im, polys, cfg)
    final = {}
    tags = {}
    for kk, (new, tag) in r.items():
        if new is not None and cfg.get('clip'):
            new = clip_pts(new, im.vec(0.5 - im.delta))
        if new is not None:
            q = L.make_polygon(new)
            if not (3 <= len(new) <= 100) or q.is_empty or q.area <= 0 or not q.is_valid:
                new, tag = None, 'rejected'
        final[kk] = new
        tags[kk] = tag
    out = []
    cnt = {}
    for o in objs:
        kk = pkey(o['points'])
        new = final.get(kk)
        t = tags.get(kk, 'none')
        cnt[t] = cnt.get(t, 0) + 1
        out.append(dict(o, points=new) if new is not None else o)
    return out, cnt
