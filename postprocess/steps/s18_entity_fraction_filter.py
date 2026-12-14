"""sub91：傳播目標改用「實體內 hotspot 比例」(frac = 實體中 sub86a 已是 hotspot 的幀數 / 實體幀數) 篩選。全自動，不看圖。
依據 11/09 Public：t1(271, 來源名次<=300) p≈.4、t2(+279, 301–600) p≈.2、t3(+369, 其餘) p<0；三層平均 frac .391/.268/.177。
a = sub90a + t2∪t3 中 frac>=.30（只加，B 句）
b = a − t1 中 frac<.20（只刪 a 的傳播新增，回 panel）
c = b − 孤立 hotspot（sub90a 中實體 >=4 幀且只有自己是 hotspot；43 個非 B 句不動）
Run: python postprocess/steps/s18_entity_fraction_filter.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
B=L('sub86a_ctxEnt300');A=L('sub90a_prop300_crackS');Bb=L('sub90b_prop600_crackS');Cc=L('sub90c_propAll_crackS');b48=L('sub48_best')
m=pd.read_parquet('assets/scores/test_crop_meta.parquet');m=m[m.is_color==1]
ent=pd.read_parquet('assets/derived/entities_test.parquet')
d=m.merge(ent,on=['image_key','obj_idx']);d['key']=list(zip(d.image_key,d.obj_idx.astype(int)))
d['hsB']=[B[k][i]['label']=='hotspot' for k,i in d.key];d['hsA']=[A[k][i]['label']=='hotspot' for k,i in d.key]
g=d.groupby('entity_new');d['esz']=d.entity_new.map(g.size());d['frac']=d.entity_new.map(g.hsB.sum())/d.esz;d['ehA']=d.entity_new.map(g.hsA.sum())
D=d.set_index('key')
diff=lambda X,Y:{(k,i) for k in X if '/IR/' in k for i,(x,y) in enumerate(zip(X[k],Y[k])) if x['label']!=y['label']}
t1=diff(B,A);t2=diff(A,Bb);t3=diff(Bb,Cc);assert (len(t1),len(t2),len(t3))==(271,279,369)
addA={k for k in t2|t3 if D.frac[k]>=.30};rmB={k for k in t1 if D.frac[k]<.20}
nonB={(k,i) for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot' and not o['reason'].startswith('研判為模組內部隱裂')};assert len(nonB)==43
lone={k for k in D.index if D.hsA[k] and D.esz[k]>=4 and D.ehA[k]==1 and k not in nonB}
assert not (lone&t1)
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
tl=make_submission.load_test_list('assets/reference/test_images.csv')
def fin(n,o,ref,meta):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
    pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(A[k],o[k]))
    assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nonB)
    assert all(x['reason']==y['reason'] for k in o for x,y in zip(A[k],o[k]) if x['label']=='crack')
    man=dict(status='local_candidate_not_uploaded',name=n,base=ref,n_changed_vs_base=sum(x!=y for k in o for x,y in zip(L(ref)[k] if False else REF[ref][k],o[k])),
             n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
REF={'sub90a_prop300_crackS':A}
oa=copy.deepcopy(A)
for k,i in addA:assert oa[k][i]['label']=='solar_panel';oa[k][i]={'label':'hotspot','points':oa[k][i]['points'],'reason':BS}
fin('sub91a_fracAdd',oa,'sub90a_prop300_crackS',dict(n_add=len(addA),from_t2=len(addA&t2),from_t3=len(addA&t3),mean_frac=float(np.mean([D.frac[k] for k in addA]))))
REF['sub91a_fracAdd']=oa;ob=copy.deepcopy(oa)
for k,i in rmB:ob[k][i]=copy.deepcopy(B[k][i]);assert ob[k][i]['label']=='solar_panel'
fin('sub91b_fracAddRm',ob,'sub91a_fracAdd',dict(n_remove=len(rmB),mean_frac=float(np.mean([D.frac[k] for k in rmB]))))
REF['sub91b_fracAddRm']=ob;oc=copy.deepcopy(ob)
for k,i in lone:assert oc[k][i]['label']=='hotspot';oc[k][i]={'label':'solar_panel','points':oc[k][i]['points']}
fin('sub91c_fracAddRmLone',oc,'sub91b_fracAddRm',dict(n_remove_lone=len(lone),lone_in_sub48=sum(b48[k][i]['label']=='hotspot' for k,i in lone)))
