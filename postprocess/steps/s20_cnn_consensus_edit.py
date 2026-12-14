"""sub92：結構訊號（實體票數/孤立/共識）與自訓 CNN 實體平均（cnn_em，cross-fit）同意才改。全自動，不看圖。
a = sub91a（frac 新增 162，CNN 同意：cnn_em 中位 .96），沿用不重建。
b = a − [孤立 hotspot（sub91c 定義）且 cnn_em<.3] − [sub90a 偽色 hotspot 中 cnn_em<.2 且實體 hs 比例<.5]（43 非 B 句不動）
c = b + [sub91d 新實體候選中 cnn_em>=.7] + [偽色非 hs、實體 nhsA>=1、cnn_em>=.9、單幀 score>=.9]
sub91b 不傳：其 55 個刪除 CNN 強烈反對（cnn_em 中位 .84、無一 <.3）。
Run: python postprocess/steps/s20_cnn_consensus_edit.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import pandas as pd
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
A=L('sub90a_prop300_crackS');a=L('sub91a_fracAdd');b91=L('sub91b_fracAddRm');c91=L('sub91c_fracAddRmLone');d91=L('sub91d_fracRmLoneNewEnt');b48=L('sub48_best')
d=pd.read_parquet('assets/scores/nodes_cnn.parquet');D=d.set_index([d.image_key,d.obj_idx.astype(int)])
dif=lambda X,Y:{(k,i) for k in X if '/IR/' in k for i,(x,y) in enumerate(zip(X[k],Y[k])) if x['label']!=y['label']}
nonB={(k,i) for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot' and not o['reason'].startswith('研判為模組內部隱裂')};assert len(nonB)==43
lone=dif(b91,c91);new91d=dif(c91,d91)
rm1={x for x in lone if D.cnn_em[x]<.3}
col=d[(d.is_color==1)&(d.hs==1)&(d.cnn_em<.2)&(d.efr<.5)];rm2={(k,int(i)) for k,i in zip(col.image_key,col.obj_idx)}-nonB
rm=(rm1|rm2)-nonB
add1={x for x in new91d if D.cnn_em[x]>=.7}
q=d[(d.is_color==1)&(d.hs==0)&(d.nhsA>=1)&(d.cnn_em>=.9)&(d.score>=.9)];add2={(k,int(i)) for k,i in zip(q.image_key,q.obj_idx)}
add=(add1|add2)-{x for x in dif(A,a)}
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
tl=make_submission.load_test_list('assets/reference/test_images.csv')
def fin(n,o,ref,refn,meta):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
    pts=sum(x['points']!=y['points'] for k in o for x,y in zip(ref[k],o[k]))
    assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nonB)
    assert all(x['reason']==y['reason'] for k in o for x,y in zip(A[k],o[k]) if x['label']=='crack')
    man=dict(status='local_candidate_not_uploaded',name=n,base=refn,n_changed=sum(x!=y for k in o for x,y in zip(ref[k],o[k])),n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
ob=copy.deepcopy(a)
for k,i in rm:assert ob[k][i]['label']=='hotspot';ob[k][i]={'label':'solar_panel','points':ob[k][i]['points']}
fin('sub92b_cnnAgreeRm',ob,a,'sub91a_fracAdd',dict(n_rm=len(rm),from_lone=len(rm1),from_lowcnn=len(rm2-rm1),rm_mean_cnn_em=float(D.loc[list(rm)].cnn_em.mean())))
oc=copy.deepcopy(ob)
for k,i in add:assert oc[k][i]['label']=='solar_panel',(k,i);oc[k][i]={'label':'hotspot','points':oc[k][i]['points'],'reason':BS}
fin('sub92c_cnnAgreeRmAdd',oc,ob,'sub92b_cnnAgreeRm',dict(n_add=len(add),from_91d=len(add1),from_highcnn=len(add-add1),max_add_per_img=max(collections.Counter(k for k,_ in add).values()),add_mean_cnn_em=float(D.loc[list(add)].cnn_em.mean())))
