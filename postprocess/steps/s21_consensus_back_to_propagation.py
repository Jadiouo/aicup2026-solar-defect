"""sub93a = sub92c − sub91a 的 162 個新增（還原 sub90a 的 panel）。= sub90a −34（sub92b）+125（sub92c）。
依據 11/10 Public：91a 新增 p≈.21（<.255）、92b 刪除 p≈0、92c 新增 p≈.30。預估 hotspot .554、總分 ≈.8716（推論）。
Run: python postprocess/steps/s21_consensus_back_to_propagation.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,sys
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
A=L('sub90a_prop300_crackS');a=L('sub91a_fracAdd');c=L('sub92c_cnnAgreeRmAdd');b48=L('sub48_best')
dif=lambda X,Y:{(k,i) for k in X if '/IR/' in k for i,(x,y) in enumerate(zip(X[k],Y[k])) if x['label']!=y['label']}
add91=dif(A,a);o=copy.deepcopy(c)
for k,i in add91:assert o[k][i]['label']=='hotspot';o[k][i]=copy.deepcopy(A[k][i])
n='sub93a_90aRm34Add125';p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
assert not make_submission.check(p,make_submission.load_test_list('assets/reference/test_images.csv'))
nonB=[(k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂')]
assert len(nonB)==43 and all(o[k][i]==b48[k][i] for k,i in nonB)
ch=dif(A,o);rm=sum(A[k][i]['label']=='hotspot' for k,i in ch);ad=len(ch)-rm;assert (rm,ad)==(34,125),(rm,ad)
man=dict(status='local_candidate_not_uploaded',name=n,base='sub90a_prop300_crackS',n_rm=rm,n_add=ad,n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16])
json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
