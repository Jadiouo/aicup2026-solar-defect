"""測試 IR 模組節點表：節點＝每一幀的每一片模組，附集成分數、實體分群、偽標籤與交叉擬合分折。

用途
  把後面所有「逐框排序訊號」（自訓 CNN、物理特徵、LLP）共用的節點表建好。每個節點一列，欄位含：
  is_color、entity_new（跨幀實體）、score_ens／clf_D／fused_D／ctx（四個既有逐框分數及其分模態百分位 p_*）、
  hs（底檔 hotspot 標籤）、中心座標與邊長、esz／nhsA／efr（實體大小、實體內 hotspot 數與比例）、
  pl（偽標籤：1 正、0 負、-1 不訓練）、scene（影像經實體連通的場景）、fold（依實體隨機 5 折，seed 0）。
  偽標籤只對偽色：正例＝底檔 hotspot 且實體大小 >= 4、實體 hotspot 比例 > .8；
  負例＝實體內無 hotspot、實體大小 >= 2、實體平均 ens 百分位 < .5；其餘 -1。
  另產生空間邊（同圖中心最近 8 片）與時間邊（同實體）供圖傳播／GNN 實驗使用（最終排序鏈不用）。
輸入
  --base-labels  底檔提交 JSON（比賽期間 sub90a_prop300_crackS；提供 hotspot 標籤與多邊形）
  --meta         crop 包 test_meta.parquet（列序必須與 crop 包 test 列序相同）
  --entities     entities_test_color.parquet（偽色實體；灰階模組無實體，各自獨立成一實體）
  --scores-ens   scores_ens.csv；--clf-d clf_d_scores.parquet（欄 clf_D, fused_D）；--ctx ctx_clf_scores.parquet（欄 "ctx clf"）
                 後兩者是另一條獨立開發的 hotspot 分類器的逐框輸出（本包不含其訓練程式；以保存的分數檔為準）
輸出（--out）
  nodes.parquet、edges_sp.npy、edges_tm.npy
指令範例
  python ranking/nodes/build_nodes.py --base-labels work/chain/sub90a_prop300_crackS.json
已知不確定性
  - 偽標籤的正例來自底檔（含跨幀傳播的結果），本身不是真值；負例定義含實體平均 ens，兩者有循環性。
  - 場景連通分量太不平均（一折含 526/640 正例），所以分折改依實體隨機分，scene 欄只保留供參考。
"""
import json,numpy as np,pandas as pd
import argparse,os
ap=argparse.ArgumentParser()
ap.add_argument('--base-labels',default='work/chain/sub90a_prop300_crackS.json')
ap.add_argument('--meta',default='work/ranking/crop_pack/test_meta.parquet')
ap.add_argument('--entities',default='work/ranking/entities/entities_test_color.parquet')
ap.add_argument('--scores-ens',default='assets/scores/hotspot_ensemble_scores.csv')
ap.add_argument('--clf-d',default='assets/scores/clf_d_scores.parquet')
ap.add_argument('--ctx',default='assets/scores/ctx_clf_scores.parquet')
ap.add_argument('--out',default='work/ranking/nodes')
AR=ap.parse_args();os.makedirs(AR.out,exist_ok=True)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
A=json.load(open(AR.base_labels,encoding='utf-8'))
m=pd.read_parquet(AR.meta)[['image_key','obj_idx','is_color']]
m=m[m.image_key.str.contains('/IR/')].reset_index(drop=True)
ent=pd.read_parquet(AR.entities)
e=pd.read_csv(AR.scores_ens)[['image_key','obj_idx','score_ens']]
v=pd.read_parquet(AR.clf_d)[['image_key','obj_idx','clf_D','fused_D']]
c=pd.read_parquet(AR.ctx)[['image_key','obj_idx','ctx clf']].rename(columns={'ctx clf':'ctx'})
d=m.merge(ent,on=['image_key','obj_idx'],how='left').merge(e,on=['image_key','obj_idx'],how='left').merge(v,on=['image_key','obj_idx'],how='left').merge(c,on=['image_key','obj_idx'],how='left')
assert len(d)==len(m)
nxt=d.entity_new.max()+1 if d.entity_new.notna().any() else 0
na=d.entity_new.isna();d.loc[na,'entity_new']=np.arange(nxt,nxt+na.sum());d['entity_new']=d.entity_new.astype(int)
d['hs']=[int(A[k][int(i)]['label']=='hotspot') for k,i in zip(d.image_key,d.obj_idx)]
for col in ('score_ens','clf_D','fused_D','ctx'):
    d['p_'+col]=d.groupby('is_color')[col].rank(pct=True).fillna(.5)
cen=[];side=[]
for k,i in zip(d.image_key,d.obj_idx):
    p=np.array(A[k][int(i)]['points'],float);cen.append(p.mean(0));side.append(np.sqrt(max(abs((p[:,0].max()-p[:,0].min())*(p[:,1].max()-p[:,1].min())),1)))
d[['cx','cy']]=np.array(cen);d['side']=side
g=d.groupby('entity_new');d['esz']=g.hs.transform('size');d['nhsA']=g.hs.transform('sum');d['efr']=d.nhsA/d.esz
d['emean_ens']=g.p_score_ens.transform('mean')
col=d.is_color==1
pos=col&(d.hs==1)&(d.esz>=4)&(d.efr>.8);neg=col&(d.nhsA==0)&(d.esz>=2)&(d.emean_ens<.5)
d['pl']=-1;d.loc[neg,'pl']=0;d.loc[pos,'pl']=1
# 空間邊
sp=[]
for k,ix in d.groupby('image_key').indices.items():
    P=d.loc[ix,['cx','cy']].values;s=np.median(d.loc[ix,'side'])
    D=np.linalg.norm(P[:,None]-P[None],axis=2);np.fill_diagonal(D,np.inf)
    for a in range(len(ix)):
        for b in np.argsort(D[a])[:min(8,len(ix)-1)]:sp.append((ix[a],ix[b],D[a,b]/s))
sp=np.array(sp)
# 時間邊
tm=[]
for _,ix in g.indices.items():
    if len(ix)>1:
        for a in ix:
            for b in ix:
                if a!=b:tm.append((a,b))
tm=np.array(tm)
# 場景分組：圖片經實體連通
imgs=d.image_key.astype('category');ii=imgs.cat.codes.values;n=len(imgs.cat.categories)
r=ii[tm[:,0]];s_=ii[tm[:,1]]
nc,lab=connected_components(coo_matrix((np.ones(len(r)),(r,s_)),shape=(n,n)),directed=False)
d['scene']=lab[ii]
rng=np.random.RandomState(0);ue=d.entity_new.unique();fe=dict(zip(ue,rng.randint(0,5,len(ue))))
d['fold']=d.entity_new.map(fe)  # 依實體分折（大場景會讓場景分折失衡）
d.to_parquet(f'{AR.out}/nodes.parquet');np.save(f'{AR.out}/edges_sp.npy',sp);np.save(f'{AR.out}/edges_tm.npy',tm)
print('nodes',len(d),'color',int(col.sum()),'pos',int(pos.sum()),'neg',int(neg.sum()),'sp edges',len(sp),'tm edges',len(tm),'scenes',nc)
print(d.groupby('fold').agg(n=('hs','size'),pos=('pl',lambda x:(x==1).sum()),neg=('pl',lambda x:(x==0).sum()),color=('is_color','sum')))
