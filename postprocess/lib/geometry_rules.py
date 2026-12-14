# -*- coding: utf-8 -*-
"""r142（12/02）通用幾何規則：純程式、不看影像內容、不用任何分數。輸入輸出都是 {key: [obj,...]}（官方提交格式），
label／reason／物件順序與數量不動，只改 points。"""
import sys, math

from common import local_eval as L
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box as sbox
from shapely.strtree import STRtree
from shapely import affinity

BIG = 1.0e4

def halfplane(c_keep, c_other):
    """離 c_keep 比離 c_other 近的半平面（大多邊形）。"""
    mx, my = (c_keep[0] + c_other[0]) / 2, (c_keep[1] + c_other[1]) / 2
    nx, ny = c_keep[0] - c_other[0], c_keep[1] - c_other[1]
    n = math.hypot(nx, ny)
    if n < 1e-9:
        return None
    nx, ny = nx / n, ny / n
    tx, ty = -ny, nx
    pts = [(mx + tx * BIG, my + ty * BIG), (mx + tx * BIG + nx * BIG, my + ty * BIG + ny * BIG),
           (mx - tx * BIG + nx * BIG, my - ty * BIG + ny * BIG), (mx - tx * BIG, my - ty * BIG)]
    return Polygon(pts)

def to_pts(g, max_pts=100):
    if g is None or g.is_empty:
        return None
    if g.geom_type != 'Polygon':
        g = max([x for x in getattr(g, 'geoms', []) if x.geom_type == 'Polygon'], key=lambda x: x.area, default=None)
        if g is None:
            return None
    g = g.simplify(0.02)
    pts = list(g.exterior.coords)[:-1]
    tol = 0.1
    while len(pts) > max_pts:
        pts = list(g.simplify(tol).exterior.coords)[:-1]
        tol *= 2
    return [[round(x, 2), round(y, 2)] for x, y in pts]

def resolve_overlap(objs, classes=('solar_panel',), iou_max=0.3, min_frac=0.0, keep_area=0.8, min_area=1.0):
    """同一影像、同一類別，兩框相交且 IoU < iou_max（排除近重複框）時，把相交區依兩框重心的中垂線切開，各取靠近自己的一半。
    min_frac：相交面積占較小框面積的比例下限（0＝任何相交都切）。切後面積 < keep_area×原面積或無效 → 保留原框。回傳 (新 objs, 改動數)。"""
    polys = [L.make_polygon(o['points']) for o in objs]
    n = len(objs); out = [o for o in objs]; changed = 0
    for c in classes:
        idx = [i for i in range(n) if objs[i]['label'] == c and polys[i] is not None and polys[i].area > 0 and polys[i].is_valid]
        if len(idx) < 2:
            continue
        tree = STRtree([polys[i] for i in idx])
        cut = {i: [] for i in idx}
        cen = {i: (polys[i].centroid.x, polys[i].centroid.y) for i in idx}
        for a_ in range(len(idx)):
            i = idx[a_]
            for b_ in tree.query(polys[i]):
                j = idx[b_]
                if j <= i:
                    continue
                A, B = polys[i], polys[j]
                if not A.intersects(B):
                    continue
                I = A.intersection(B)
                if I.is_empty or I.area <= 0:
                    continue
                iou = I.area / (A.area + B.area - I.area)
                if iou >= iou_max or I.area / min(A.area, B.area) < min_frac or I.area < min_area:
                    continue
                hj = halfplane(cen[j], cen[i]); hi = halfplane(cen[i], cen[j])
                if hj is None:
                    continue
                cut[i].append(I.intersection(hj)); cut[j].append(I.intersection(hi))
        for i in idx:
            if not cut[i]:
                continue
            g = polys[i]
            for r in cut[i]:
                if not r.is_empty and r.area > 0:
                    g = g.difference(r)
            if g.is_empty or g.area < keep_area * polys[i].area:
                continue
            pts = to_pts(g)
            if pts is None or len(pts) < 3 or len(pts) > 100:
                continue
            q = L.make_polygon(pts)
            if q is None or not q.is_valid or q.area < keep_area * polys[i].area:
                continue
            out[i] = dict(objs[i], points=pts); changed += 1
    return out, changed

def buffer_obj(o, b):
    P = L.make_polygon(o['points'])
    if P is None or not P.is_valid or P.area <= 0:
        return o
    g = P.buffer(b, join_style=2, mitre_limit=3.0)
    pts = to_pts(g)
    if pts is None or len(pts) < 3 or len(pts) > 100:
        return o
    return dict(o, points=pts)

def dedupe(objs, classes=('solar_panel',), iou_min=0.5, mode='drop_smaller'):
    """同類別兩框 IoU ≥ iou_min 視為重複，丟掉面積較小的那個（這一版只用在探針評估；官方計分的重複框只留 s 最高者、其餘記 0 但計入分母）。回傳 (保留的 index 集合)。"""
    polys = [L.make_polygon(o['points']) for o in objs]
    drop = set()
    for c in classes:
        idx = [i for i in range(len(objs)) if objs[i]['label'] == c and polys[i] is not None and polys[i].area > 0]
        for a_ in range(len(idx)):
            i = idx[a_]
            if i in drop: continue
            for b_ in range(a_ + 1, len(idx)):
                j = idx[b_]
                if j in drop or not polys[i].intersects(polys[j]): continue
                it = polys[i].intersection(polys[j]).area
                if it / (polys[i].area + polys[j].area - it) >= iou_min:
                    drop.add(i if polys[i].area < polys[j].area else j)
    return drop

def clip_image(o, W, H):
    """把 polygon 與影像矩形 [0,W]x[0,H] 取交集（框溢出影像外的部分沒有 GT）。無變化或失敗回傳原物件。"""
    P = L.make_polygon(o['points'])
    if P is None or not P.is_valid or P.area <= 0:
        return o
    x0, y0, x1, y1 = P.bounds
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
        return o
    g = P.intersection(sbox(0, 0, W, H))
    if g.is_empty or g.area < 0.5 * P.area:
        return o
    pts = to_pts(g)
    if pts is None or len(pts) < 3 or len(pts) > 100:
        return o
    return dict(o, points=pts)

def dedupe_greedy(objs, cls='solar_panel', iou_min=0.5):
    """同影像、同類（預設 solar_panel）：依面積由大到小，與已保留框 IoU ≥ iou_min 就刪。其他類別不比對、不刪。
    回傳 (刪除的 index 集合, {刪除 index: 對應的保留 index})。"""
    idx = [i for i, o in enumerate(objs) if o['label'] == cls]
    P = {i: L.make_polygon(objs[i]['points']) for i in idx}
    idx = [i for i in idx if P[i] is not None and P[i].is_valid and P[i].area > 0]
    idx.sort(key=lambda i: (-P[i].area, i))
    kept = []; drop = {}
    for i in idx:
        hit = None
        for j in kept:
            if P[i].intersects(P[j]):
                it = P[i].intersection(P[j]).area
                if it / (P[i].area + P[j].area - it) >= iou_min: hit = j; break
        if hit is None: kept.append(i)
        else: drop[i] = hit
    return set(drop), drop
