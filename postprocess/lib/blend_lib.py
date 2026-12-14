# -*- coding: utf-8 -*-
"""r138 共用：貼邊步長 α 的角點內插（與 postprocess/lib/blend_lib.py 的 blend 相同，W、H 參數化；edge＝是否套「貼影像邊界的邊不內縮」）。"""
import sys

import numpy as np
from shapely.geometry import Polygon
from postprocess.lib.snap_lib import L, quad_from_polygon

def align(P4, Q4):
    best = None
    for rev in (False, True):
        q = Q4[::-1] if rev else Q4
        for sft in range(4):
            qq = np.roll(q, sft, axis=0); d = np.abs(P4 - qq).sum()
            if best is None or d < best[0]: best = (d, qq)
    return best[1]

def blend(p_pts, q_pts, al, W, H, edge=True, EDGE=1.0, st=None):
    """回傳新角點（4 點 list）或 None（失敗，呼叫端退回原框）。st：Counter 或 None。"""
    bump = (lambda k, n=1: st.__setitem__(k, st[k] + n)) if st is not None else (lambda k, n=1: None)
    P = L.make_polygon(p_pts)
    if P.is_empty or P.geom_type != 'Polygon' or len(q_pts) != 4: bump('blend_fail'); return None
    P4 = np.asarray(quad_from_polygon(P), float)
    if P4.shape != (4, 2): bump('blend_fail'); return None
    Q4 = align(P4, np.asarray(q_pts, float))
    R = P4 + al * (Q4 - P4)
    if edge:
        for ax, lim in ((0, W), (1, H)):
            near = (P4[:, ax] <= EDGE) | (P4[:, ax] >= lim - EDGE)
            if near.any(): bump('edge_axis_kept', int(near.sum())); R[near, ax] = P4[near, ax]
    Rc = np.stack([np.clip(R[:, 0], 0, W), np.clip(R[:, 1], 0, H)], 1)
    if not np.allclose(Rc, R): bump('clamped_corners', int((np.abs(Rc - R).sum(1) > 0).sum()))
    g = Polygon(Rc)
    if not (g.is_valid and g.area > 0): bump('blend_invalid'); return None
    return [[round(float(x), 2), round(float(y), 2)] for x, y in Rc]
