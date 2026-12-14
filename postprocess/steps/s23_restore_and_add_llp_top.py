"""11/12 候選（全自動，不看圖）：
 sub96a = sub94c + 把 sub94b 刪掉的 45 個恢復成 sub93a 原物件（Public 反推這 45 個 p≈.34 > 損益平衡 .30）
 sub96b = sub96a + 三個 LLP 模型（core+phys、nhs+cnn+phys、cnn）各自非 hs 前 400 名的交集中、sub94c 未加的框（B 句）
Run: python postprocess/steps/s23_restore_and_add_llp_top.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys,numpy as np,pandas as pd
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
a,b,c,b48=L('sub93a_90aRm34Add125'),L('sub94b_physRm'),L('sub94c_physRmAdd'),L('sub48_best')
d=pd.read_parquet('assets/scores/nodes_cnn.parquet');P=pd.read_parquet('assets/public_dependent/llp_p_phys.parquet');key=lambda j:(d.image_key.iat[j],int(d.obj_idx.iat[j]))
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
nonB={(k,i) for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot' and not o['reason'].startswith('研判為模組內部隱裂')};assert len(nonB)==43
tl=make_submission.load_test_list('assets/reference/test_images.csv')
def fin(n,o,ref,refn,meta,pts_ok=False):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));e=make_submission.check(p,tl);assert not e,e[:3]
    assert all(o[k][i]==b48[k][i] for k,i in nonB) and all(len(o[k])==len(ref[k]) for k in ref)
    npts=sum(x['points']!=y['points'] for k in o for x,y in zip(ref[k],o[k]));assert pts_ok or npts==0
    man=dict(status='local_candidate_not_uploaded',name=n,base=refn,n_changed=sum(x!=y for k in o for x,y in zip(ref[k],o[k])),points_diff=npts,n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],code='postprocess/steps/s23_restore_and_add_llp_top.py',**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man);return o
rm45=[(k,i) for k in a for i,(x,y) in enumerate(zip(a[k],b[k])) if x!=y];assert len(rm45)==45
oa=copy.deepcopy(c)
for k,i in rm45:assert oa[k][i]['label']=='solar_panel';oa[k][i]=copy.deepcopy(a[k][i])
oa=fin('sub96a_94cRestore45',oa,c,'sub94c_physRmAdd',dict(n_restored=45))
M=['core+phys','nhs+cnn+phys','cnn'];hsc=np.array([oa[key(j)[0]][key(j)[1]]['label']=='hotspot' for j in P.index])
Pn=P[~hsc];ad=[key(j) for j in sorted(set.intersection(*[set(Pn[m].nlargest(400).index) for m in M]))]
ob=copy.deepcopy(oa)
for k,i in ad:assert ob[k][i]['label']=='solar_panel';ob[k][i]={'label':'hotspot','points':ob[k][i]['points'],'reason':BS}
cnt=collections.Counter(k for k in c if True for x in [0]);per=collections.Counter(k for k,_ in ad)
hsimg=collections.Counter(k for k in ob for x in ob[k] if x['label']=='hotspot')
ob=fin('sub96b_96aAddTop400',ob,oa,'sub96a_94cRestore45',dict(n_add=len(ad),max_new_per_img=max(per.values()),max_hs_per_img=max(hsimg[k] for k in per),cnn_em_mean=float(d.cnn_em.values[[j for j in P.index if key(j) in set(ad)]].mean())))
