# -*- coding: utf-8 -*-
"""r124 貼邊保護：貼邊前後 IoU < τ 的 EO 物件換回貼邊前的 points。IR 原樣複製，label/reason 不動。
用法：python postprocess/steps/s30b_snap_guard.py PRE.json POST.json OUT.json --tau 0.90 [--classes solar_panel,crack]"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, argparse
from common import local_eval as L
ap = argparse.ArgumentParser(); ap.add_argument('pre'); ap.add_argument('post'); ap.add_argument('out')
ap.add_argument('--tau', type=float, required=True); ap.add_argument('--classes', default='solar_panel,crack')
a = ap.parse_args(); cls = set(a.classes.split(','))
pre = json.load(open(a.pre, encoding='utf-8')); post = json.load(open(a.post, encoding='utf-8'))
assert pre.keys() == post.keys()
out = {}; kept = {}
for k in post:
    if L.modality(k) != 'EO':
        out[k] = pre[k] if False else post[k]; continue
    assert len(pre[k]) == len(post[k]); new = []
    for p, q in zip(pre[k], post[k]):
        assert p['label'] == q['label']
        if p['label'] in cls and p['points'] != q['points']:
            P, Q = L.make_polygon(p['points']), L.make_polygon(q['points']); u = P.union(Q).area
            if (P.intersection(Q).area / u if u > 0 else 0) < a.tau:
                new.append(p); kept[p['label']] = kept.get(p['label'], 0) + 1; continue
        new.append(q)
    out[k] = new
json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('reverted to pre-snap:', kept)
