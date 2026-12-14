# -*- coding: utf-8 -*-
"""r14 探針：sub18 的選取（集成前 909、每圖≤4）再加一個預先定義的群，只改 IR label/reason，polygon 交給 r12 build.py。
群 A：偽色圖、集成全域排名 ≤2000、圖內排名 ≥5。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, sys, copy, collections
import pandas as pd
from common.reason_l1 import HOTSPOT_L1
REASON = HOTSPOT_L1[1]
d = pd.read_csv('assets/scores/hotspot_ensemble_scores.csv')
d['gr'] = d.score_ens.rank(ascending=False, method='first'); d['ri'] = d.groupby('image_key').score_ens.rank(ascending=False, method='first')
# sub18 的選取（與 relabel.py 909 4 相同）
o = d.sort_values('score_ens', ascending=False, kind='stable'); c = collections.Counter(); base_sel = set()
for k, i in zip(o.image_key, o.obj_idx):
    if c[k] >= 4: continue
    base_sel.add((k, i)); c[k] += 1
    if len(base_sel) == 909: break
grpA = set(zip(*d[(d.is_color) & (d.gr <= 2000) & (d.ri >= 5)][['image_key', 'obj_idx']].T.values))
assert not (grpA & base_sel)
sel = base_sel | grpA
print('base', len(base_sel), 'groupA', len(grpA), 'images', len({k for k, _ in grpA}))
cand = set(zip(d.image_key, d.obj_idx))
new = copy.deepcopy(json.load(open('work/chain/sub15_rankavg_iravg.json', encoding='utf-8')))
for k, v in new.items():
    if '/IR/' not in k: continue
    for i, ob in enumerate(v):
        if (k, i) not in cand: continue
        if (k, i) in sel: v[i] = {'label': 'hotspot', 'points': ob['points'], 'reason': REASON}
        else: v[i] = {'label': 'solar_panel', 'points': ob['points']}
json.dump(new, open('work/intermediate/labels_probe_a.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
json.dump(sorted(map(list, grpA)), open('work/intermediate/color_group_a_keys.json', 'w'))
