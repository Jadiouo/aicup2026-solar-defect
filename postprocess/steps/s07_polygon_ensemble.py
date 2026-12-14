# -*- coding: utf-8 -*-
"""（r12 複製自 r10 build_test.py）以 argv[1] 為底，只改 points -> sub16_{eo,ir,both}_poly.json。
EO：錨 = base 的 EO obb 框；IR：錨 = 與 base 物件 IoU 最高的 seg960 原框(conf>=0.6)，無配對則用 base points。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, sys, hashlib
import numpy as np
from common import local_eval as L
from postprocess.lib.polygon_ensemble_lib import *
BASE = sys.argv[1]; RAW = 'assets/raw_detections/multiscale/'
base = json.load(open(BASE, encoding='utf-8'))
raw = {t: json.load(open(f'{RAW}test_{t}.json')) for t in ['EO_obb_1280', 'EO_seg_1280', 'EO_seg_1536', 'IR_obb_960', 'IR_seg_960', 'IR_obb_640', 'IR_seg_640', 'IR_obb_1280', 'IR_seg_1280']}
M = lambda t, kind='legacy': member_dets(raw[t], 0.3, kind)
mods = {m: {k: v for k, v in base.items() if L.modality(k) == m} for m in ('EO', 'IR')}
# IR 錨：還原 seg960 原框
seg96 = member_dets(raw['IR_seg_960'], 0.6, 'legacy'); anchor_ir = {}; n_ok = n_all = 0; dev = []
for k, v in mods['IR'].items():
    res = []
    for o in v:
        n_all += 1; P = np.array(o['points'], float); best = None
        for s, q in seg96.get(k, []):
            i = iou(P, q)
            if best is None or i > best[0]: best = (i, q)
        if best and best[0] >= 0.5: n_ok += 1; dev.append(best[0]); res.append(dict(o, points=best[1].tolist()))
        else: res.append(o)
    anchor_ir[k] = res
print('IR anchor restored', n_ok, '/', n_all, 'median IoU(base vs seg960)', float(np.median(dev)))
O = M('EO_obb_1280'); S = M
EO_SPEC = {'solar_panel': ([O, O, S('EO_seg_1536', 'float_approx')], 'mean'), 'crack': ([O, S('EO_seg_1280', 'float_approx'), S('EO_seg_1536', 'float_approx')], 'mean')}
obbs = [S('IR_obb_960'), S('IR_obb_640'), S('IR_obb_1280')]
IR_SPEC = {'solar_panel': ([S('IR_seg_960')] + obbs, 'mean'), 'hotspot': ([S('IR_seg_960'), S('IR_seg_640'), S('IR_seg_1280')] + obbs, 'median')}
ge, nme = fuse_by_class(mods['EO'], EO_SPEC); gi, nmi = fuse_by_class(anchor_ir, IR_SPEC)
print('EO matched', nme, 'IR matched', nmi)
def write(name, eo, ir, note):
    out = f'work/chain/{name}.json'; new = {}
    for k in base: new[k] = (eo if L.modality(k) == 'EO' else ir)[k] if True else None
    new = {k: (eo[k] if L.modality(k) == 'EO' else ir[k]) for k in base}
    # points 四捨五入 2 位；若該物件 points 無變動保持原值
    for k in new:
        for a, b in zip(base[k], new[k]):
            if a['points'] != b['points']: b['points'] = np.round(np.array(b['points'], float), 2).tolist()
    assert new.keys() == base.keys(); chg = 0
    for k in base:
        assert len(new[k]) == len(base[k])
        for a, b in zip(base[k], new[k]):
            assert list(a.keys()) == list(b.keys()) and all(a[f] == b[f] for f in a if f != 'points'), 'non-points field changed'
            assert len(b['points']) == len(a['points']) and np.isfinite(np.array(b['points'])).all()
            chg += a['points'] != b['points']
    json.dump(new, open(out, 'w'), ensure_ascii=False, separators=(',', ':'))
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
    man = dict(status='local_candidate_not_uploaded', base=BASE, base_sha256=hashlib.sha256(open(BASE, 'rb').read()).hexdigest(), variant=note,
               points_changed=chg, objects=sum(len(v) for v in new.values()), verified_only_points_changed=True, output=out, output_sha256=sha, output_bytes=len(open(out, 'rb').read()),
               raw_dir='assets/raw_detections/multiscale (test_*.json, conf0.1)')
    json.dump(man, open(out + '.manifest.json', 'w'), indent=1, ensure_ascii=False); print(name, chg, sha)
write(sys.argv[2], ge, gi, 'EO + IR polygon ensemble (r10 spec) on r12 relabel base')
