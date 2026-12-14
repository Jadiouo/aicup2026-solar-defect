"""sub84b_{cfg}_grayAdd300（sub48 底；灰階新增 300；每圖 hotspot 上限 4；新增 reason = A 句）。
用法（repo 根）: python postprocess/steps/s13_add_gray_by_context_cnn.py <cfg> [--runs-dir DIR]
cfg = i（只真實）或 ii（真實+sim）；分數 = assets/scores/context_cnn/ctx_<cfg>_s{0,1}/test_scores.parquet 的 local_spot，兩 seed 百分位排名平均。
驗證：只改 IR 的 label／reason、points 與 EO 與 sub48 差 0、sub48 中 43 個非 B 句 hotspot 原樣、make_submission.check 0 錯誤、印 sha256 前 16 碼。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, copy, hashlib, collections, sys, os
import numpy as np, pandas as pd
from common import submission_format as make_submission
cfg = sys.argv[1]; RD = sys.argv[sys.argv.index('--runs-dir') + 1] if '--runs-dir' in sys.argv else 'assets/scores/context_cnn'
NAME = f'sub84b_{cfg}_grayAdd300'; A = '推測模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'
base = json.load(open('work/chain/sub48_best.json', encoding='utf-8'))
m = pd.read_parquet('assets/scores/crop_pack_meta.parquet'); m = m[m.split == 'test'].reset_index(drop=True)
sc = []
for s in (0, 1):
    d = pd.read_parquet(f'{RD}/ctx_{cfg}_s{s}/test_scores.parquet')
    assert (d.image_key.values == m.image_key.values).all() and (d.obj_idx.values == m.obj_idx.values).all(); sc.append(pd.Series(d.local_spot.values).rank(pct=True).values)
m['ens'] = np.mean(sc, 0); m['key'] = list(zip(m.image_key, m.obj_idx.astype(int)))
for k, i, lab in zip(m.image_key, m.obj_idx, m.label): assert base[k][int(i)]['label'] == lab
nonB = {(k, i) for k in base for i, o in enumerate(base[k]) if o['label'] == 'hotspot' and not o['reason'].startswith('研判為模組內部隱裂')}
assert len(nonB) == 43, len(nonB)
hs48 = {(k, i) for k in base for i, o in enumerate(base[k]) if o['label'] == 'hotspot'}
cand = m[(m.is_color == 0) & (m.label == 'solar_panel') & (m.image_key.str.contains('/IR/'))].sort_values('ens', ascending=False, kind='stable')
cnt = collections.Counter(k[0] for k in hs48); add = set()
for k in cand.key:
    if len(add) >= 300: break
    if cnt[k[0]] >= 4: continue
    add.add(k); cnt[k[0]] += 1
assert len(add) == 300
out = copy.deepcopy(base)
for k, i in add: out[k][i] = {'label': 'hotspot', 'points': base[k][i]['points'], 'reason': A}
os.makedirs('work/chain/manifests', exist_ok=True); p = f'work/chain/{NAME}.json'; open(p, 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))
errs = make_submission.check(p, make_submission.load_test_list('assets/reference/test_images.csv'))
changed = sum(b != o for k in base for b, o in zip(base[k], out[k]))
npts = sum(json.dumps(b['points']) != json.dumps(o['points']) for k in base for b, o in zip(base[k], out[k]))
neo = sum(b != o for k in base if '/EO/' in k for b, o in zip(base[k], out[k]))
nonB_ok = all(out[k][i] == base[k][i] for k, i in nonB); sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
man = dict(status='local_candidate_not_uploaded', name=NAME, cfg=cfg, base='sub48_best.json', changed=changed, n_hotspot=sum(o['label'] == 'hotspot' for v in out.values() for o in v),
           points_diff=npts, eo_diff=neo, nonB43_unchanged=nonB_ok, check_errors=len(errs), sha256_16=sha[:16], max_hs_per_img=max(cnt[k[0]] for k in add))
json.dump(man, open(f'work/chain/manifests/{NAME}.json.manifest.json', 'w'), ensure_ascii=False, indent=2); print(man)
assert npts == 0 and neo == 0 and nonB_ok and not errs and changed == 300
