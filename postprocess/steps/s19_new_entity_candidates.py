"""sub91d = sub91c + 新實體：sub90a 中一幀都不是 hotspot（nhsA=0）、實體 >=2 幀、我方 ens 實體平均 pct>=.85 且 分類器 D（v22b） 實體平均 pct>=.85 的全部幀（B 句）。全自動，不看圖。
用途：量「漏抓實體」池的精確率（FN 探索）。對 sub91c 的 hotspot 讀：升 → p>.255。
Run: python postprocess/steps/s19_new_entity_candidates.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import pandas as pd
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
C=L('sub91c_fracAddRmLone');b48=L('sub48_best')
d=pd.read_parquet('assets/derived/entity_consensus.parquet')
sel=d[(d.nhsA==0)&(d.esz>=2)&(d.mpe>=.85)&(d.mpc>=.85)]
add=list(zip(sel.image_key,sel.obj_idx.astype(int)))
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
o=copy.deepcopy(C)
for k,i in add:assert o[k][i]['label']=='solar_panel',(k,i);o[k][i]={'label':'hotspot','points':o[k][i]['points'],'reason':BS}
n='sub91d_fracRmLoneNewEnt';p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
errs=make_submission.check(p,make_submission.load_test_list('assets/reference/test_images.csv'))
nonB=[(k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂')];assert len(nonB)==43
pts=sum(x['points']!=y['points'] for k in o for x,y in zip(C[k],o[k]))
assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nonB)
man=dict(status='local_candidate_not_uploaded',name=n,base='sub91c_fracAddRmLone',n_add=len(add),n_entities=int(sel.entity_new.nunique()),
 n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),max_add_per_img=max(collections.Counter(k for k,_ in add).values()),
 sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16])
json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
