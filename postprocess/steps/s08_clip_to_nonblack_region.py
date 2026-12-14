# -*- coding: utf-8 -*-
"""把提交檔每個框溢出到黑色區域（灰階<=8）的部分剪掉，邊界外留 0.5px（fold4 最佳 clip0.5）。只改 points。
用法：apply.py <base.json> <out.json>"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, json, hashlib, subprocess

import cv2, numpy as np
from common import local_eval as L
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
BUF = 0.5
def nonblack(path):
    g = cv2.imread(path, 0); nb = (g > 8).astype(np.uint8)
    cs, _ = cv2.findContours(nb, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    u = unary_union([p.buffer(0) for p in (Polygon(c[:, 0, :] + 0.5) for c in cs if len(c) >= 3) if p.area > 0])
    return u.buffer(BUF)
def to_pts(g):
    if g.is_empty: return None
    if g.geom_type != 'Polygon':
        g = max([x for x in getattr(g, 'geoms', []) if x.geom_type == 'Polygon'], key=lambda x: x.area, default=None)
        if g is None: return None
    pts = list(g.exterior.coords)[:-1]; tol = 0.1
    while len(pts) > 100: pts = list(g.simplify(tol).exterior.coords)[:-1]; tol *= 2
    return [[round(x, 2), round(y, 2)] for x, y in pts]
base = json.load(open(sys.argv[1], encoding='utf-8')); out = {}; ch = 0
for k, objs in base.items():
    nb = nonblack('data/' + k); res = []
    for o in objs:
        p = L.make_polygon(o['points'])
        pts = to_pts(p.intersection(nb)) if not p.is_empty else None
        if pts is None or len(pts) < 3 or Polygon(pts).area < 0.5 * p.area: res.append(o); continue
        if Polygon(pts).area < p.area - 1e-6: res.append(dict(o, points=pts)); ch += 1
        else: res.append(o)
    out[k] = res
for k in base:
    for a, b in zip(base[k], out[k]): assert {x: a[x] for x in a if x != 'points'} == {x: b[x] for x in b if x != 'points'}
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
sha = hashlib.sha256(open(sys.argv[2], 'rb').read()).hexdigest()
json.dump(dict(status='local_candidate_not_uploaded', base=sys.argv[1], points_clipped=ch, buf=BUF, output_sha256=sha), open(sys.argv[2] + '.manifest.json', 'w'), indent=1)
print('clipped', ch, sha)
