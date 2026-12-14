"""sub48_best (預先登記): sub23 - PC 540 - probe20 的 223 + sub44 的 5 個 crack。
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, sys, hashlib, copy
import pandas as pd
from common import submission_format as make_submission
from postprocess.lib import chain_lib as lib
L = lambda n: json.load(open(f'work/chain/{n}.json', encoding='utf-8'))
base, p20, s44 = L('sub23_probe01_clip'), L('probe20_dropGrayNonOrig'), L('sub44_crack_top5')
B = lib.B_SENT
o108 = lib.orig108(base, pd.read_csv('assets/scores/hotspot_ensemble_scores.csv'))
nonB = {(k, i) for k in base for i, o in enumerate(base[k]) if o['label'] == 'hotspot' and o['reason'] != B}
assert len(nonB) == 43
PC = pd.read_csv('assets/public_dependent/color_drop_list.csv'); PC = {(k, int(i)) for k, i in zip(PC.key, PC.obj_idx)}
D223 = {(k, i) for k in base for i, (a, b) in enumerate(zip(base[k], p20[k])) if a != b}
C5 = {(k, i) for k in base for i, (a, b) in enumerate(zip(p20[k], s44[k])) if a != b}
assert len(PC) == 540 and len(D223) == 223 and len(C5) == 5 and not (PC & D223) and not (PC & C5) and not (D223 & C5)
out = copy.deepcopy(base)
for k, i in PC | D223: out[k][i] = {'label': 'solar_panel', 'points': base[k][i]['points']}
for k, i in C5: out[k][i] = copy.deepcopy(s44[k][i])
cnt = lambda d, l: sum(o['label'] == l for v in d.values() for o in v)
nh, nc = cnt(out, 'hotspot'), cnt(out, 'crack')
n_pts = sum(json.dumps(b['points']) != json.dumps(o['points']) for k in base for b, o in zip(base[k], out[k]))
nempty = sum(o['label'] in ('hotspot', 'crack') and o.get('reason', '').strip() == '' for k in out for o in out[k])
kept = sum(out[k][i] == base[k][i] and out[k][i]['label'] == 'hotspot' for k, i in nonB)
assert nh == 1720 - 540 - 223 and nc == 49 and n_pts == 0 and nempty == 0 and kept == 43
p = 'work/chain/sub48_best.json'; open(p, 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))
errs = make_submission.check(p, make_submission.load_test_list('assets/reference/test_images.csv')); assert not errs, errs
man = dict(status='local_candidate_not_uploaded', base='sub23_probe01_clip.json', name='sub48_best', n_hotspot=nh, n_crack=nc, nonB_kept=kept, empty_reason=nempty, points_diff=n_pts, check_errors=0, output_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
json.dump(man, open('work/chain/manifests/sub48_best.json.manifest.json', 'w'), ensure_ascii=False, indent=2); print(man)
