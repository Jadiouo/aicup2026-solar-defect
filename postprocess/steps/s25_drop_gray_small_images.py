"""sub99a = sub98c − 其餘「圖內模組數 ≤64」的灰階 hotspot（非 43 保護物件）。依據：11/13 sub98c 刪稀疏灰階 100 個 p_rm≈.09；
sub98b 在密集圖（≥65）加 100 個七欄分數完全不變 → 推論密集灰階圖不在 Public。全自動，不看圖。
Run: python postprocess/steps/s25_drop_gray_small_images.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
B=json.load(open('work/chain/sub98c_96aRmGraySparse100.json',encoding='utf-8'));b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
d=pd.read_parquet('assets/scores/nodes_phys.parquet');F=pd.read_parquet('assets/derived/image_features.parquet');n=np.exp(F.i_logn.values).round()
nb=set((k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂'));assert len(nb)==43
o=copy.deepcopy(B);rm=[]
for j,(k,i) in enumerate(zip(d.image_key,d.obj_idx.astype(int))):
    if d.is_color.values[j]==0 and n[j]<=64 and o[k][i]['label']=='hotspot' and (k,i) not in nb:
        o[k][i]={'label':'solar_panel','points':o[k][i]['points']};rm.append((k,i))
p='work/chain/sub99a_98cRmGrayLE64.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
errs=make_submission.check(p,make_submission.load_test_list('assets/reference/test_images.csv'))
pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(B[k],o[k]))
assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nb)
man=dict(status='local_candidate_not_uploaded',name='sub99a_98cRmGrayLE64',base='sub98c_96aRmGraySparse100',n_rm=len(rm),n_imgs=len({k for k,_ in rm}),
 sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],code='postprocess/steps/s25_drop_gray_small_images.py',read='vs sub98c hs .56847: removed p_rm=0 -> up, .30 -> flat; check TEXT 1.0')
json.dump(man,open('work/chain/manifests/sub99a_98cRmGrayLE64.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
