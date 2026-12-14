"""sub86 系列：底檔 sub85_i_hakCrack，只換灰階（d 為偽色）新增的挑法；新增一律 A 句，IR 外不動，43 個非 B 句不動。
a 上下文分數實體平均、整實體加入至 >=300（單變因：把跨幀平均疊到 ctx_i）
b 上下文 × F2A5 rank 平均，逐框 top300，每圖上限 4（單變因：融合）
c 上下文逐框 top600，每圖上限 4（第 301–600 名的邊際精確率）
d 偽色每圖數量不變、依上下文分數重排（換入用 B 句；量測偽色上是否有訊號。偽色已達每圖上限 4，無法新增）
Run from repo root: python postprocess/steps/s15_gray_selection_by_entity.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,collections,sys
import numpy as np,pandas as pd
from common import submission_format as make_submission
A='推測模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'
b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
s84=json.load(open('work/chain/sub84b_i_grayAdd300.json',encoding='utf-8'))
base=json.load(open('work/chain/sub85_i_hakCrack.json',encoding='utf-8'))
# 底檔：sub85 去掉 sub84b_i 的 300 個新增 = sub48 的 hotspot + 對方 crack
add84={(k,i) for k in s84 if '/IR/' in k for i,(x,y) in enumerate(zip(b48[k],s84[k])) if x['label']!=y['label']}
assert len(add84)==300
for k,i in add84: assert base[k][i]==s84[k][i]; base[k][i]=b48[k][i]
assert all(base[k]==b48[k] for k in base if '/IR/' in k)
m=pd.read_parquet('assets/scores/crop_pack_meta.parquet');m=m[m.split=='test'].reset_index(drop=True)
def rk(path):
    d=pd.read_parquet(path);assert (d.image_key.values==m.image_key.values).all() and (d.obj_idx.values==m.obj_idx.values).all()
    return pd.Series(d.local_spot.values).rank(pct=True).values
ctx=np.mean([rk(f'assets/scores/context_cnn/ctx_i_s{s}/test_scores.parquet') for s in (0,1)],0)
f2=np.mean([rk(f'assets/scores/f2a_cnn/F2A_full_s{s}/test_scores.parquet') for s in range(5)],0)
keys=list(zip(m.image_key,m.obj_idx.astype(int)))
C=dict(zip(keys,ctx));F=dict(zip(keys,f2));col=dict(zip(keys,m.is_color.astype(int)))
hs={(k,i) for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot'}
nonB={(k,i) for k,i in hs if not b48[k][i]['reason'].startswith('研判為模組內部隱裂')};assert len(nonB)==43
cand=lambda c:[k for k in keys if col[k]==c and '/IR/' in k[0] and b48[k[0]][k[1]]['label']=='solar_panel']
def capped(ks,sc,n,cap=4):
    cnt=collections.Counter(k[0] for k in hs);add=set()
    for k in sorted(ks,key=lambda k:-sc[k]):
        if len(add)>=n:break
        if cnt[k[0]]>=cap:continue
        add.add(k);cnt[k[0]]+=1
    assert len(add)==n;return add
ent=pd.read_csv('assets/derived/test_entity_v2.csv')
E={(k,int(i)):int(e) for k,i,e in zip(ent.image_key,ent.obj_idx,ent.entity_new)}
g=cand(0);mem=collections.defaultdict(list);nx=10**7
for k in g:
    e=E.get(k)
    if e is None:e=nx;nx+=1
    mem[e].append(k)
es={e:np.mean([C[k] for k in v]) for e,v in mem.items()}
addA=set();ne=0
for e in sorted(es,key=lambda e:(-es[e],e)):
    if len(addA)>=300:break
    addA|=set(mem[e]);ne+=1
H={k:(C[k]+F[k])/2 for k in g}
sets={'sub86a_ctxEnt300':addA,'sub86b_ctxF2fuse300':capped(g,H,300),'sub86c_ctxTop600':capped(g,C,600)}
BS=collections.Counter(b48[k][i]['reason'] for k,i in hs).most_common(1)[0][0];assert BS.startswith('研判為模組內部隱裂')
colimg=collections.defaultdict(list)
for k in keys:
    if col[k]==1 and '/IR/' in k[0]:colimg[k[0]].append(k)
swapIn=set();swapOut=set()
for im,ks in colimg.items():
    cur=[k for k in ks if k in hs]
    if not cur:continue
    keep=[k for k in cur if k in nonB];n=len(cur)-len(keep)
    top=sorted([k for k in ks if k not in nonB],key=lambda k:-C[k])[:n]
    swapIn|=set(top)-set(cur);swapOut|=set(cur)-set(top)-set(keep)
assert len(swapIn)==len(swapOut)
tl=make_submission.load_test_list('assets/reference/test_images.csv')
for n,add in sets.items():
    o=copy.deepcopy(base)
    for k,i in add:o[k][i]={'label':'hotspot','points':base[k][i]['points'],'reason':A}
    p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
    errs=make_submission.check(p,tl)
    ok=all(o[k][i]==b48[k][i] for k,i in nonB) and all(o[k]==base[k] for k in o if '/EO/' in k)
    pts=sum(json.dumps(x['points'])!=json.dumps(y['points']) for k in o for x,y in zip(base[k],o[k]))
    sha=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16]
    man=dict(status='local_candidate_not_uploaded',name=n,base='sub85_i_hakCrack minus sub84b_i adds',n_add=len(add),overlap_sub84b_i=len(add&add84),errors=len(errs),nonB_EO_ok=ok,points_diff=pts,sha256_16=sha,max_new_per_img=max(collections.Counter(k[0] for k in add).values()))
    json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man)
    assert not errs and ok and pts==0
o=copy.deepcopy(base)
for k,i in swapIn:o[k][i]={'label':'hotspot','points':base[k][i]['points'],'reason':BS}
for k,i in swapOut:o[k][i]={'label':'solar_panel','points':base[k][i]['points']}
n='sub86d_ctxColorSwap';p=f'work/chain/{n}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False));errs=make_submission.check(p,tl)
ok=all(o[k][i]==b48[k][i] for k,i in nonB) and all(o[k]==base[k] for k in o if '/EO/' in k)
sha=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16]
man=dict(status='local_candidate_not_uploaded_measurement',name=n,n_swapped=len(swapIn),n_color_hs=sum(1 for k in hs if col.get(k)==1),errors=len(errs),nonB_EO_ok=ok,sha256_16=sha)
json.dump(man,open(f'work/chain/manifests/{n}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(man);assert not errs and ok
print('entities added a',ne)
