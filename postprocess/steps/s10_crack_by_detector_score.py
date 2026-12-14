"""r46 A: sub33_crack_base. Rule (fixed): EO objects in probe20 that are not crack and have best.pt p_crack>=0.5 (max crack conf, IoU>=0.5 with polygon) -> crack. points/IR untouched."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, os, copy, hashlib, collections, sys
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from common import submission_format as make_submission
W, H = 1920, 1080
base = json.load(open('work/chain/probe20_dropGrayNonOrig.json', encoding='utf-8'))
def load(n):
    d = 'assets/raw_detections/crack_detector_labels'; R = collections.defaultdict(list)
    for f in sorted(os.listdir(d)):
        for ln in open(os.path.join(d, f)):
            c, cx, cy, w, h, cf = ln.split(); cx, cy, w, h = float(cx)*W, float(cy)*H, float(w)*W, float(h)*H
            if int(c) == 0: R[f'test/EO/image/{f[:-4]}.jpg'].append((float(cf), box(cx-w/2, cy-h/2, cx+w/2, cy+h/2)))
    return R
def pcrack(R):
    P = {}
    for k, v in base.items():
        if '/EO/' not in k: continue
        ps = [Polygon(o['points']).buffer(0) for o in v]
        if not ps: continue
        tree = STRtree(ps)
        for cf, b in R.get(k, []):
            for j in tree.query(b):
                p = ps[j]; u = b.union(p).area
                if u > 0 and b.intersection(p).area/u >= 0.5: P[(k, j)] = max(P.get((k, j), 0), cf)
    return P
res = {}; Ps = {}
cur = {(k, i) for k, v in base.items() for i, o in enumerate(v) if o['label'] == 'crack' and '/EO/' in k}
assert len(cur) == 44
for n in ['best']:
    P = pcrack(load(n)); Ps[n] = P
    res[n] = {f'p>={t}': dict(total=sum(v >= t for v in P.values()), overlap_probe20_crack=sum(1 for q, v in P.items() if v >= t and q in cur),
                              new=sum(1 for q, v in P.items() if v >= t and q not in cur)) for t in (0.25, 0.5)}
    res[n]['probe20_crack_with_any_match'] = sum(q in P for q in cur)
sel = {q for q, v in Ps['best'].items() if v >= 0.5 and q not in cur}
SENT = '模組面板破裂，導電結構受損。'
out = copy.deepcopy(base)
for k, i in sel: out[k][i] = {'label': 'crack', 'points': base[k][i]['points'], 'reason': SENT}
name = 'sub33_crack_base'; p = f'work/chain/{name}.json'
open(p, 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))
errs = make_submission.check(p, make_submission.load_test_list('assets/reference/test_images.csv'))
man = dict(status='local_candidate_not_uploaded', base='work/chain/probe20_dropGrayNonOrig.json', name=name, rule='EO non-crack & best.pt p_crack>=0.5 -> crack',
           n_new_crack=len(sel), stats=res, check_errors=[str(e) for e in errs], output_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
json.dump(man, open(f'work/chain/manifests/{name}.json.manifest.json', 'w'), ensure_ascii=False, indent=2)
print(json.dumps(man, ensure_ascii=False, indent=1))
