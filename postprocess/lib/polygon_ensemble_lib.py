# -*- coding: utf-8 -*-
"""r10 共用：浮點輪廓 4 點擬合、角點對齊、多模型幾何融合（只換 points，不改物件集合與類別）。"""
import sys, numpy as np, cv2

from common import local_eval as L
EPS = (0.01, 0.02, 0.03, 0.04, 0.06)

def lines_quad(c0, q0, iters=2):
    """以 q0 為初值：輪廓點分配到最近邊 -> cv2.fitLine(Huber) -> 相鄰直線交點。失敗回 q0。"""
    pts = c0.reshape(-1, 2).astype(float); q = q0.copy()
    for _ in range(iters):
        d = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]; e = b - a; t = np.clip(((pts - a) @ e) / max(e @ e, 1e-9), 0, 1)
            d.append(np.linalg.norm(pts - (a + t[:, None] * e), axis=1))
        asg = np.argmin(np.stack(d), 0); L_ = []
        for i in range(4):
            sel = pts[asg == i]
            if len(sel) < 3: return q0
            vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel(); L_.append((np.array([x0, y0]), np.array([vx, vy])))
        nq = []
        for i in range(4):
            (p1, d1), (p2, d2) = L_[i - 1], L_[i]; A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) < 1e-6: return q0
            t = np.linalg.solve(A, p2 - p1); nq.append(p1 + t[0] * d1)
        q = np.array(nq)
    return q if np.isfinite(q).all() and abs(cv2.contourArea(q.astype(np.float32))) > 0.5 * abs(cv2.contourArea(q0.astype(np.float32))) else q0

def fit_quad(contour, how='approx'):
    c = np.asarray(contour, np.float32).reshape(-1, 1, 2)
    if how == 'lines': return lines_quad(c, fit_quad(contour, 'hull'))
    if how == 'rect': return cv2.boxPoints(cv2.minAreaRect(c)).astype(float)
    if how == 'hull': c = cv2.convexHull(c)
    peri = cv2.arcLength(c, True)
    for f in EPS:
        ap = cv2.approxPolyDP(c, f * peri, True)
        if len(ap) == 4: return ap.reshape(4, 2).astype(float)
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(float)

def iou(a, b):
    A, B = L.make_polygon(a), L.make_polygon(b)
    if A.is_empty or B.is_empty: return 0.0
    i = A.intersection(B).area; u = A.area + B.area - i; return i / u if u else 0.0

def align(src, ref):
    s = np.array(src, float); r = np.array(ref, float); best = None
    for rev in (0, 1):
        t = s[::-1] if rev else s
        for sh in range(4):
            u = np.roll(t, sh, 0); d = ((u - r) ** 2).sum()
            if best is None or d < best[0]: best = (d, u)
    return best[1]

def member_dets(raw, thr, kind):
    """raw: {key:[det]}；kind: 'legacy'(points) | 'float_approx' | 'float_hull' | 'float_rect'。回傳 {key:[(score, quad ndarray)]}"""
    out = {}
    for k, v in raw.items():
        res = []
        for d in v:
            if d['score'] < thr: continue
            if kind == 'legacy' or d.get('contour') is None: q = d['points']
            else: q = fit_quad(d['contour'], kind.split('_')[1])
            if len(q) == 4: res.append((d['score'], np.array(q, float)))
        out[k] = res
    return out

def fuse(anchor, members, mode='mean', iou_thr=0.5, extra_w=None):
    """anchor: {key:[obj]}（含 label/points）；members: list of {key:[(score,quad)]}。
    每個 anchor 物件與各 member 取 IoU 最高者（>=iou_thr，label 不分）；對齊角點後融合。無配對的 member 略過；全無配對則原樣。"""
    out = {}; nm = 0; nt = 0
    for k, v in anchor.items():
        res = []
        for o in v:
            nt += 1; P = np.array(o['points'], float)
            if len(P) != 4: res.append(o); continue
            qs = []; ws = []
            for mem in members:
                best = None
                for s, q in mem.get(k, []):
                    if q[:, 0].max() < P[:, 0].min() or q[:, 0].min() > P[:, 0].max() or q[:, 1].max() < P[:, 1].min() or q[:, 1].min() > P[:, 1].max(): continue
                    i = iou(P, q)
                    if best is None or i > best[0]: best = (i, s, q)
                if best and best[0] >= iou_thr: qs.append(align(best[2], P)); ws.append(best[1])
            if not qs: res.append(o); continue
            nm += 1; A = np.stack(qs)
            if mode == 'median': pts = np.median(A, 0)
            elif mode == 'wmean': pts = (A * np.array(ws)[:, None, None]).sum(0) / sum(ws)
            else: pts = A.mean(0)
            res.append(dict(o, points=pts.tolist()))
        out[k] = res
    return out, nm, nt

def fuse_by_class(anchor, spec, iou_thr=0.5):
    """spec: {label: (members, mode)}；依錨物件 label 選成員與模式；label 不在 spec 者原樣。"""
    out = {}; nm = {}
    for lab, (members, mode) in spec.items():
        sub = {k: [o for o in v if o['label'] == lab] for k, v in anchor.items()}
        g, m, t = fuse(sub, members, mode, iou_thr); nm[lab] = (m, t); out[lab] = g
    res = {}
    for k, v in anchor.items():
        idx = {lab: iter(out[lab][k]) for lab in out}
        res[k] = [next(idx[o['label']]) if o['label'] in idx else o for o in v]
    return res, nm
