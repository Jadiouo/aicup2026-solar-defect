"""sub99b = sub99a − c_rm100_lowr3（偽色 hotspot、nhsB≤1、S3/softclean/cnn_em 三者 rank 平均最低 100 個，非 43 保護物件；r98 C m10_pool）。
讀法：vs sub99a 的 hs；被刪框 p_rm < F/2≈.28 則 hs 上升。全自動，不看圖。
Run: python postprocess/steps/s26_drop_low_color_batch.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,sys
import pandas as pd
from common import submission_format as make_submission
B=json.load(open('work/chain/sub99a_98cRmGrayLE64.json',encoding='utf-8'));b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
nb=set((k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂'));assert len(nb)==43
g=pd.read_parquet('assets/public_dependent/batch_pool.parquet');g=g[g.name=='c_rm100_lowr3'];o=copy.deepcopy(B)
for k,i in zip(g.image_key,g.obj_idx.astype(int)):
    assert o[k][i]['label']=='hotspot' and (k,i) not in nb;o[k][i]={'label':'solar_panel','points':o[k][i]['points']}
p='work/chain/sub99b_99aRmColorLow100.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
assert not make_submission.check(p,make_submission.load_test_list('assets/reference/test_images.csv'))
assert all(o[k][i]==b48[k][i] for k,i in nb)
man=dict(status='local_candidate_not_uploaded',name='sub99b_99aRmColorLow100',base='sub99a_98cRmGrayLE64',n_rm=len(g),sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],code='postprocess/steps/s26_drop_low_color_batch.py',read='hs up if removed p<~.28')
json.dump(man,open('work/chain/manifests/sub99b_99aRmColorLow100.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
