# -*- coding: utf-8 -*-
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, copy, collections
from postprocess.lib.chain_lib import *
sub = load(); d = scores(); O = orig108(sub, d)
col = set(d[d.is_color].image_key)
print('orig108', len(O), 'color', sum(k in col for k, _ in O))
# probe19：非 B 句 -> B 句
n = copy.deepcopy(sub); c = 0
for k, v in n.items():
    for o in v:
        if o['label'] == 'hotspot' and o['reason'] != B_SENT: o['reason'] = B_SENT; c += 1
write(n, 'probe19_keep108_allB', dict(changed_reason=c))
# probe20：灰階 hotspot 中，不屬 orig108 且不帶非 B 句者改回 panel
n = copy.deepcopy(sub); c = 0; gray_total = 0
for k, v in n.items():
    if '/IR/' not in k or k in col: continue
    for i, o in enumerate(v):
        if o['label'] != 'hotspot': continue
        gray_total += 1
        if (k, i) in O or o['reason'] != B_SENT: continue
        v[i] = {'label': 'solar_panel', 'points': o['points']}; c += 1
print('gray hotspot', gray_total, 'dropped', c)
write(n, 'probe20_dropGrayNonOrig', dict(dropped=c, gray_total=gray_total))
# probe21：每張已有 hotspot 的 IR 圖，加入 ens 在該圖的下一名
has = collections.defaultdict(int)
for k, v in sub.items():
    if '/IR/' in k: has[k] = sum(o['label'] == 'hotspot' for o in v)
dd = d[d.image_key.map(lambda k: has.get(k, 0) > 0)].sort_values(['score_ens'], ascending=False, kind='stable')
dd = dd[[sub[k][i]['label'] == 'solar_panel' for k, i in zip(dd.image_key, dd.obj_idx)]]
top = dd.groupby('image_key', sort=False).head(1)
print('images with hs', sum(1 for k in has if has[k] > 0), 'additions', len(top), 'color', int(top.is_color.sum()))
n = copy.deepcopy(sub)
for k, i in zip(top.image_key, top.obj_idx):
    n[k][i] = {'label': 'hotspot', 'points': n[k][i]['points'], 'reason': B_SENT}
write(n, 'probe21_rank2', dict(added=len(top), added_color=int(top.is_color.sum())))
