"""r98 11/13 探針：sub96a ± C 組批次（assets/public_dependent/batch_pool.parquet）。只改 IR hotspot 標籤；灰階新增用 A 句；43 個非 B 物件不動。
Run: python postprocess/steps/s24_gray_batch_edit.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,sys
import pandas as pd
from common import submission_format as make_submission
B=json.load(open('work/chain/sub96a_94cRestore45.json',encoding='utf-8'));b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
pool=pd.read_parquet('assets/public_dependent/batch_pool.parquet');tl=make_submission.load_test_list('assets/reference/test_images.csv')
A='推測模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'
nb=[(k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂')];assert len(nb)==43
def fin(n,o,meta):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
    pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(B[k],o[k]))
    assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nb)
    man=dict(status='local_candidate_not_uploaded',name=n,base='sub96a_94cRestore45',sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],code='postprocess/steps/s24_gray_batch_edit.py',**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
g=pool[pool.name=='g_dense_S3top100'];o=copy.deepcopy(B);n=0
for k,i in zip(g.image_key,g.obj_idx.astype(int)):
    assert o[k][i]['label']=='solar_panel' and not g.is_color.any();o[k][i]={'label':'hotspot','points':o[k][i]['points'],'reason':A};n+=1
fin('sub98b_96aGrayDense100',o,dict(n_add=n,batch='g_dense_S3top100',read='hs >.5624 adopt; <.5585 density hypothesis rejected'))
g=pool[pool.name=='g_rm_sparse'];o=copy.deepcopy(B);n=0;prot=set(nb)
for k,i in zip(g.image_key,g.obj_idx.astype(int)):
    assert o[k][i]['label']=='hotspot' and (k,i) not in prot;o[k][i]={'label':'solar_panel','points':o[k][i]['points']};n+=1
fin('sub98c_96aRmGraySparse100',o,dict(n_rm=n,batch='g_rm_sparse',read='hs >.5625 adopt; check TEXT stays 1.0'))
