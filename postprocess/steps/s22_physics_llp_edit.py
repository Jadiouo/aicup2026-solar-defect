"""sub94b/c：同 make_sub93bc，但用含物理特徵的 LLP 模型（core+phys、nhs+cnn+phys、cnn；r93）共識：刪＝各自最低 150 交集，加＝非 hs 各自最高 300 交集。
sub93c = sub93b + 四模型各自非 hs 最高 200 的交集（55，B 句）。LLP 用 51 個同 polygon Public 提交擬合（llp_fit.py）。全自動，不看圖。
Run: python postprocess/steps/s22_physics_llp_edit.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
P=pd.read_parquet('assets/public_dependent/llp_p_phys.parquet');d=pd.read_parquet('assets/scores/nodes_cnn.parquet')
key=lambda j:(d.image_key.iat[j],int(d.obj_idx.iat[j]))
M=['core+phys','nhs+cnn+phys','cnn']
hsP=P[P.hs&~P.nonB];nhP=P[~P.hs]
rm={key(j) for j in set.intersection(*[set(hsP[m].nsmallest(150).index) for m in M])}
ad={key(j) for j in set.intersection(*[set(nhP[m].nlargest(300).index) for m in M])}
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
a=L('sub93a_90aRm34Add125');b48=L('sub48_best')
nonB={(k,i) for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot' and not o['reason'].startswith('研判為模組內部隱裂')};assert len(nonB)==43 and not (rm&nonB)
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
tl=make_submission.load_test_list('assets/reference/test_images.csv')
def fin(n,o,ref,refn,meta):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));assert not make_submission.check(p,tl)
    assert all(o[k][i]==b48[k][i] for k,i in nonB) and sum(x['points']!=y['points'] for k in o for x,y in zip(ref[k],o[k]))==0
    man=dict(status='local_candidate_not_uploaded',name=n,base=refn,n_changed=sum(x!=y for k in o for x,y in zip(ref[k],o[k])),n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
ob=copy.deepcopy(a)
for k,i in rm:assert ob[k][i]['label']=='hotspot';ob[k][i]={'label':'solar_panel','points':ob[k][i]['points']}
D=d.set_index([d.image_key,d.obj_idx.astype(int)])
fin('sub94b_physRm',ob,a,'sub93a_90aRm34Add125',dict(n_rm=len(rm),cnn_em_mean=float(D.loc[list(rm)].cnn_em.mean()),nhsB_mean=float(D.loc[list(rm)].nhsB.mean())))
oc=copy.deepcopy(ob)
for k,i in ad:assert oc[k][i]['label']=='solar_panel';oc[k][i]={'label':'hotspot','points':oc[k][i]['points'],'reason':BS}
fin('sub94c_physRmAdd',oc,ob,'sub94b_physRm',dict(n_add=len(ad),max_per_img=max(collections.Counter(k for k,_ in ad).values()),cnn_em_mean=float(D.loc[list(ad)].cnn_em.mean()),nhsB_mean=float(D.loc[list(ad)].nhsB.mean())))
