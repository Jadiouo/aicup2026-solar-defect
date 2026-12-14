"""M9: sub44_crack_top5. 底 probe20；sub33 比 probe20 多的 12 個 crack，依 best.pt crack 分數(同 make_sub33 的 pcrack)取前 5。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, os, collections, hashlib, sys
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from common import submission_format as make_submission
W, H = 1920, 1080
base = json.load(open('work/chain/probe20_dropGrayNonOrig.json', encoding='utf-8'))
s33 = json.load(open('work/chain/sub33_crack_base.json', encoding='utf-8'))
d = 'assets/raw_detections/crack_detector_labels'; R = collections.defaultdict(list)
for f in sorted(os.listdir(d)):
    for ln in open(os.path.join(d, f)):
        c, cx, cy, w, h, cf = ln.split(); cx, cy, w, h = float(cx)*W, float(cy)*H, float(w)*W, float(h)*H
        if int(c) == 0: R[f'test/EO/image/{f[:-4]}.jpg'].append((float(cf), box(cx-w/2, cy-h/2, cx+w/2, cy+h/2)))
P = {}
for k, v in base.items():
    if '/EO/' not in k: continue
    ps = [Polygon(o['points']).buffer(0) for o in v]
    if not ps: continue
    tree = STRtree(ps)
    for cf, b in R.get(k, []):
        for j in tree.query(b):
            u = b.union(ps[j]).area
            if u > 0 and b.intersection(ps[j]).area/u >= 0.5: P[(k, j)] = max(P.get((k, j), 0), cf)
assert list(base) == list(s33)
new = [(k, i) for k, v in base.items() for i, (a, b) in enumerate(zip(v, s33[k])) if a != b]
assert len(new) == 12 and all(base[k][i]['label'] == 'solar_panel' and s33[k][i]['label'] == 'crack' for k, i in new)
order = {q: n for n, q in enumerate(new)}
ranked = sorted(new, key=lambda q: (-P.get(q, 0), order[q]))
top = ranked[:5]
out = {k: list(v) for k, v in base.items()}
for k, i in top: out[k][i] = s33[k][i]
name = 'sub44_crack_top5'; p = f'work/chain/{name}.json'
open(p, 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))
errs = make_submission.check(p, make_submission.load_test_list('assets/reference/test_images.csv'))
# 核對
diff = [(k, i) for k, v in base.items() for i, (a, b) in enumerate(zip(v, out[k])) if a != b]
assert sorted(diff) == sorted(top) and all(len(base[k]) == len(out[k]) for k in base)
cnt = lambda s, l: sum(o['label'] == l for v in s.values() for o in v)
assert cnt(out, 'crack') == 49 and cnt(out, 'hotspot') == cnt(base, 'hotspot') == 1497
B = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
nonB = lambda s: sorted(o['reason'] for v in s.values() for o in v if o['label'] == 'hotspot' and o['reason'] != B)
assert len(nonB(out)) == 43 and nonB(out) == nonB(base)
hs = lambda s: [(k, o['points'], o['reason']) for k, v in s.items() for o in v if o['label'] == 'hotspot']
assert hs(out) == hs(base)
sc = [dict(key=k, idx=i, score=P.get((k, i), 0), rank=n+1, selected=n < 5) for n, (k, i) in enumerate(ranked)]
man = dict(status='local_candidate_not_uploaded', base='work/chain/probe20_dropGrayNonOrig.json', name=name, top5=sc[:5], ranking12=sc,
           n_crack=49, n_hotspot=1497, nonB=43, check_errors=[str(e) for e in errs], output_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
json.dump(man, open(f'work/chain/manifests/{name}.json.manifest.json', 'w'), ensure_ascii=False, indent=2)
print(json.dumps(man, ensure_ascii=False, indent=1))
