# -*- coding: utf-8 -*-
"""以 sub07_b_t20_k4.json 為底，只改 points。IR：與 IR obb(test, conf>=0.3) 角點平均（label 不分，IoU>=0.5 才換，無配對保留原樣）。
EO：只對 crack，與 EO seg(test, conf>=0.1) 角點平均。輸出 work/chain/sub14_ir_obbavg.json、sub14_eo_crackavg.json（含 manifest）。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, sys, hashlib, numpy as np

from common import local_eval as L
BASE = 'work/chain/sub07_b_t20_k4.json'
base = json.load(open(BASE, encoding='utf-8'))
def iou(a, b):
    A, B = L.make_polygon(a), L.make_polygon(b); i = A.intersection(B).area; u = A.area + B.area - i; return i / u if u else 0
def align(src, ref):
    s = np.array(src, float); r = np.array(ref, float); best = None
    for rev in (0, 1):
        t = s[::-1] if rev else s
        for sh in range(4):
            u = np.roll(t, sh, 0); d = ((u - r) ** 2).sum()
            if best is None or d < best[0]: best = (d, u)
    return best[1]
def build(mod, rawf, pool, labels, out, tag):
    raw = json.load(open(rawf)); new = {}; nm = nt = 0
    for k, v in base.items():
        if L.modality(k) != mod: new[k] = v; continue
        pool_k = [q for q in raw.get(k, []) if q['score'] >= pool]; res = []
        for o in v:
            if o['label'] not in labels or len(o['points']) != 4: res.append(o); continue
            nt += 1
            c = [(iou(o['points'], q['points']), q) for q in pool_k]
            b = max(c, key=lambda x: x[0]) if c else None
            if b and b[0] >= 0.5:
                nm += 1; pts = ((np.array(o['points']) + align(b[1]['points'], o['points'])) / 2).round(2).tolist()
                res.append(dict(o, points=pts))
            else: res.append(o)
        new[k] = res
    json.dump(new, open(out, 'w'), ensure_ascii=False, separators=(',', ':'))
    # 驗證：只有 points 改變
    chg = 0
    assert new.keys() == base.keys()
    for k in base:
        assert len(new[k]) == len(base[k])
        for a, b in zip(base[k], new[k]):
            assert a.keys() == b.keys() and all(a[f] == b[f] for f in a if f != 'points'), 'non-points field changed'
            chg += a['points'] != b['points']
            if a['points'] != b['points']: assert len(b['points']) == 4 and L.modality(k) == mod
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    man = dict(status='local_candidate_not_uploaded', base=BASE, base_sha256=hashlib.sha256(open(BASE, 'rb').read()).hexdigest(),
               variant=tag, raw=rawf, raw_pool_conf=pool, labels_touched=sorted(labels), matched=nm, candidates=nt, points_changed=chg,
               verified_only_points_changed=True, output=out, output_sha256=sha, output_bytes=len(open(out, 'rb').read()))
    json.dump(man, open(out + '.manifest.json', 'w'), indent=1, ensure_ascii=False)
    print(tag, man['matched'], '/', nt, 'changed', chg, sha)
build('IR', 'assets/raw_detections/polygon_average/raw_test_IR_obb.json', 0.3, {'solar_panel', 'hotspot'}, 'work/chain/sub14_ir_obbavg.json', 'IR seg quad avg IR obb corners')
build('EO', 'assets/raw_detections/polygon_average/raw_test_EO_seg.json', 0.1, {'crack'}, 'work/chain/sub14_eo_crackavg.json', 'EO crack obb quad avg EO seg quad corners')
