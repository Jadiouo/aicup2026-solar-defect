# -*- coding: utf-8 -*-
"""sub03：只改 IR 的 hotspot 判定（EO 與 sub02_irseg 相同）。把被改判的 panel 的 label 換成 hotspot（同一片只輸出一個框）。
  A: seg hotspot conf>=0.1（sub02 為 0.6）
  B: A + 灰階圖上 obb 也判 hotspot（conf>=0.6）且與 seg panel IoU>0.5 的 panel 改判
  C: B + 灰階圖上「亮斑」分數 std+0.5*rel95>55 且面積>6000 的 panel 改判（賭「局部亮斑=hotspot」，val 證據不支持）
  python postprocess/steps/s02_hotspot_by_geometry_rules.py
需要 assets/baseline/hotspot_geometry_feats.pkl（亮斑幾何特徵）與 assets/baseline/ir_obb_promotion.json。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, os, pickle, sys
from common import reason_l1 as l1
base = json.load(open('work/chain/sub02_irseg.json'))
M = 'work/baseline/merged'
seg = json.load(open(f'{M}/raw_test_IR_seg.json'))
col = set(json.load(open('assets/raw_detections/ir_pseudocolor_restored/raw_IR_seg_norm.json')))
promo = json.load(open('assets/baseline/ir_obb_promotion.json'))   # [is_color, obb_conf, key, seg_idx]
Rt = pickle.load(open('assets/baseline/hotspot_geometry_feats.pkl', 'rb'))[1]
def build(seg_thr, obb_thr=None, glow=None):
    p = {k: [dict(o) for o in v if not (k.startswith('test/IR') and o['label'] == 'hotspot')] if k.startswith('test/IR') else [dict(o) for o in v] for k, v in base.items()}
    for k, dets in seg.items():
        out = []
        for i, o in enumerate(dets):
            lab = o['label']
            if lab == 'hotspot': lab = 'hotspot' if o['score'] >= seg_thr else None
            elif o['score'] >= 0.6:
                if obb_thr and any((not c) and b >= obb_thr and kk == k and ii == i for c, b, kk, ii in promo): lab = 'hotspot'
                if glow and k not in col:
                    r = [r for r in Rt[k] if r['pts'] == o['points']]
                    if r and r[0]['area'] > 6000 and r[0]['std'] + 0.5 * r[0]['rel95'] > glow: lab = 'hotspot'
                if lab == 'solar_panel': pass
            else: lab = None
            if lab is None: continue
            if lab == 'solar_panel' and o['label'] == 'hotspot': continue
            out.append({'label': lab, 'points': o['points']})
        p[k] = out
    return p
clf = l1.fit()
for name, args in (('A', (0.1,)), ('B', (0.1, 0.6)), ('C', (0.1, 0.6, 55))):
    p = build(*args); print(name, 'hotspot 群別', l1.apply(p, clf))
    n = sum(o['label'] == 'hotspot' for k, v in p.items() if '/IR/' in k for o in v)
    print(name, 'IR hotspot', n, 'IR 物件', sum(len(v) for k, v in p.items() if '/IR/' in k))
    json.dump(p, open(f'work/chain/sub03_hs_{name}.json', 'w'), ensure_ascii=False)
