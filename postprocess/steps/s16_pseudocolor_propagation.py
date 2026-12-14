"""sub88：偽色跨幀傳播探針 + TEXT crack 句探針。全自動，不看圖。
a = sub86a + 把「高信心偽色 hotspot（ens 全域名次 ≤300）」所屬實體的其他成員改 hotspot（B 句），只加不刪。
b = sub86a 只把 54 個 crack 句換成 r81 T1 的候選句（框完全不動）。
實體表 assets/derived/entities_test.parquet（r69 用的多幀表）。
Run: python postprocess/steps/s16_pseudocolor_propagation.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
B=json.load(open('work/chain/sub86a_ctxEnt300.json',encoding='utf-8'));b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
m=pd.read_parquet('assets/scores/test_crop_meta.parquet');m=m[m.is_color==1]
ent=pd.read_parquet('assets/derived/entities_test.parquet');e=pd.read_csv('assets/scores/hotspot_ensemble_scores.csv')
d=m.merge(ent,on=['image_key','obj_idx']).merge(e[['image_key','obj_idx','score_ens']],on=['image_key','obj_idx'],how='left')
d['hs']=[B[k][i]['label']=='hotspot' for k,i in zip(d.image_key,d.obj_idx)]
d['rk']=d.score_ens.rank(ascending=False)
print('color modules',len(d),'hs',d.hs.sum(),'score nan',d.score_ens.isna().sum(),'hs median rank',d[d.hs].rk.median(),'nonhs',d[~d.hs].rk.median())
sz=d.groupby('entity_new').size();d['esz']=d.entity_new.map(sz)
print('hs in multi-frame',(d.hs&(d.esz>1)).sum(),'multi entities',(sz>1).sum(),'mean size',sz[sz>1].mean())
for tier,src in (('rk<=300',d.hs&(d.rk<=300)),('rk<=600',d.hs&(d.rk<=600)),('all',d.hs)):
    es=set(d[src].entity_new);tg=d[d.entity_new.isin(es)&~d.hs]
    frac=d[d.entity_new.isin(es)&(d.esz>1)].groupby('entity_new').hs.mean()
    print(tier,'src',src.sum(),'src in multi',(src&(d.esz>1)).sum(),'targets',len(tg),'target median rank',tg.rk.median(),'entity hs frac median',frac.median())
# 重複率基準：src 的實體內其他成員 vs 隨機
print('frames per image with cap>=4 share among targets',(tg.groupby('image_key').size()>=4).mean())
src=d.hs&(d.rk<=300);es=set(d[src].entity_new);tg=d[d.entity_new.isin(es)&~d.hs]
add=list(zip(tg.image_key,tg.obj_idx.astype(int)))
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
assert collections.Counter(o['reason'] for k in b48 for o in b48[k] if o['label']=='hotspot').most_common(1)[0][0]==BS
tl=make_submission.load_test_list('assets/reference/test_images.csv')
def fin(n,o,meta):
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
    pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(B[k],o[k]))
    nb=[(k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂')];assert len(nb)==43
    ok=all(o[k][i]==b48[k][i] for k,i in nb);assert not errs and ok and pts==0
    man=dict(status='local_candidate_not_uploaded',name=n,base='sub86a_ctxEnt300',points_diff=pts,sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],**meta)
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
o=copy.deepcopy(B)
for k,i in add:
    assert o[k][i]['label']=='solar_panel';o[k][i]={'label':'hotspot','points':o[k][i]['points'],'reason':BS}
print('targets per image max',max(collections.Counter(k for k,_ in add).values()),'n img',len(set(k for k,_ in add)))
fin('sub88a_colorProp',o,dict(n_add=len(add),n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v)))
CR='模組面板局部破裂，損傷位於表面。';o=copy.deepcopy(B);n=0
for k in o:
    for x in o[k]:
        if x['label']=='crack':x['reason']=CR;n+=1
assert n==54;fin('sub88b_crackSentence',o,dict(n_crack_changed=n,sentence=CR))
