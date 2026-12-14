"""sub90：合併 sub88a（偽色跨幀傳播 +271）與 sub88b（crack 句），再加傳播來源分層量邊際。全自動，不看圖。
a = sub88a + crack 句（54 個 crack 只換 reason）
b = a + 來源擴到 ens 偽色名次 301–600 的 hotspot 所屬實體成員（B 句，只加不刪）
c = a + 來源擴到全部 sub48 偽色 hotspot 的實體成員
Run: python postprocess/steps/s17_merge_propagation_and_crack_text.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
L=lambda n:json.load(open(f'work/chain/{n}.json',encoding='utf-8'))
B=L('sub86a_ctxEnt300');b48=L('sub48_best');A88=L('sub88a_colorProp');B88=L('sub88b_crackSentence')
m=pd.read_parquet('assets/scores/test_crop_meta.parquet');m=m[m.is_color==1]
ent=pd.read_parquet('assets/derived/entities_test.parquet');e=pd.read_csv('assets/scores/hotspot_ensemble_scores.csv')
d=m.merge(ent,on=['image_key','obj_idx']).merge(e[['image_key','obj_idx','score_ens']],on=['image_key','obj_idx'],how='left')
d['hs']=[B[k][i]['label']=='hotspot' for k,i in zip(d.image_key,d.obj_idx)];d['rk']=d.score_ens.rank(ascending=False)
BS='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。';CR='模組面板局部破裂，損傷位於表面。'
def targets(src):
    es=set(d[src].entity_new);tg=d[d.entity_new.isin(es)&~d.hs];return set(zip(tg.image_key,tg.obj_idx.astype(int)))
t300=targets(d.hs&(d.rk<=300));t600=targets(d.hs&(d.rk<=600));tall=targets(d.hs)
a88={(k,i) for k in A88 for i,(x,y) in enumerate(zip(B[k],A88[k])) if x!=y};assert a88==t300,(len(a88),len(t300))
print('targets: <=300',len(t300),'<=600',len(t600),'all',len(tall),'; 新增 b',len(t600-t300),'c',len(tall-t300))
tl=make_submission.load_test_list('assets/reference/test_images.csv')
nb=[(k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂')];assert len(nb)==43
def build(n,add,note):
    o=copy.deepcopy(B)
    for k in o:
        for x in o[k]:
            if x['label']=='crack':x['reason']=CR
    for k,i in add:
        assert o[k][i]['label']=='solar_panel';o[k][i]={'label':'hotspot','points':o[k][i]['points'],'reason':BS}
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
    pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(B[k],o[k]))
    assert not errs and pts==0 and all(o[k][i]==b48[k][i] for k,i in nb)
    assert all(o[k][j]['reason']==B88[k][j]['reason'] for k in o for j,x in enumerate(o[k]) if x['label']=='crack')
    cnt=collections.Counter(k for k,v in o.items() if '/IR/' in k for x in v if x['label']=='hotspot')
    man=dict(status='local_candidate_not_uploaded',name=n,base='sub86a_ctxEnt300 + crack 句(sub88b)',note=note,n_prop_add=len(add),
             n_hs=sum(x['label']=='hotspot' for v in o.values() for x in v),max_hs_per_img=max(cnt.values()),points_diff=pts,
             sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16])
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man);return o
oa=build('sub90a_prop300_crackS',t300,'= sub88a 的 IR + sub88b 的 crack 句')
# a 與 sub88a 只差 crack reason
assert all((x==y) or (x['label']=='crack' and y['label']=='crack' and x['points']==y['points']) for k in oa for x,y in zip(oa[k],A88[k]))
build('sub90b_prop600_crackS',t300|t600,'來源 ens 偽色名次 <=600')
build('sub90c_propAll_crackS',t300|tall,'來源 = 全部 sub86a 偽色 hotspot')
