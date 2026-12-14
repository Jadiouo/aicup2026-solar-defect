"""R-ext2 切折 + HF 訓練資料。
切法：53 個 Day_Plot 群（每個 Plot 只出現在一天，所以 Day_Plot = Plot）。依正例數由大到小，貪婪分到正例較少的半邊（同數時用固定亂數序）；seed 固定。
S0/S1 = 兩半。折 1：用 S0 訓練、S1 評估；折 2：S1 訓練、S0 評估。
訓練資料 hfS{k}：該半所有正例模組（權重 1）+ 隨機 NEG 個負例（權重 NEGW，因為同幀其他模組可能是未標熱點的假負例）。4 變體同 v10。"""
import sys, os
sys.path.insert(0,'.'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, cv2
from prep10 import roundtrip, stretch
from common import *
V=R+'work/hotspot/v11/'; O=V+'data11/'; NEG=8000; NEGW=0.3
t=pd.read_pickle(V+'hf_table.pkl'); P=np.load(V+'hf_patch.npy'); F=np.load(V+'hf_fmed.npy')
g=t.groupby('group').agg(pos=('y','sum')).reset_index(); rng=np.random.default_rng(11)
g=g.iloc[rng.permutation(len(g))].sort_values('pos',ascending=False,kind='stable'); tot=[0,0]; fold={}
for _,r in g.iterrows():
    k=int(np.argmin(tot)); fold[r.group]=k; tot[k]+=r.pos
t['fold']=t.group.map(fold); pd.Series(fold,name='fold').rename_axis('group').to_csv(V+'rext2_folds.csv')
print('positives per half',tot,'groups per half',[sum(v==k for v in fold.values()) for k in (0,1)])
print(t.groupby('fold').agg(mod=('y','size'),pos=('y','sum'),fr=('frame','nunique')))
t.drop(columns=['poly']).to_csv(V+'hf_table_meta.csv',index=False)
np.save(O+'hf_patch.npy',P); np.save(O+'hf_fmed.npy',F)   # 全部 HF 模組，供預測
def one(a):
    g0,seed=a; r=np.random.default_rng(seed); vs=[g0]+[roundtrip(stretch(g0,r),p) for p in ('fit','inferno','iron')]
    return np.stack(vs),[float(np.median(v[v>0])) if (v>0).any() else 1. for v in vs]
from multiprocessing import Pool
for k in (0,1):
    d=t[t.fold==k]; pos=d.index[d.y==1].values; neg=d.index[d.y==0].values; neg=np.random.default_rng(100+k).choice(neg,min(NEG,len(neg)),replace=False)
    idx=np.concatenate([pos,neg]); y=np.concatenate([np.ones(len(pos)),np.zeros(len(neg))]).astype(int); w=np.concatenate([np.ones(len(pos)),np.full(len(neg),NEGW)])
    with Pool(4) as p: res=p.map(one,[(P[i],int(1000*k+j)) for j,i in enumerate(idx)],chunksize=64)
    np.save(O+f'hfS{k}_patch.npy',np.stack([a for a,_ in res])); np.save(O+f'hfS{k}_fmed.npy',np.array([b for _,b in res],np.float32)); np.save(O+f'hfS{k}_y.npy',y); np.save(O+f'hfS{k}_w.npy',w)
    print('hfS%d'%k,len(pos),'pos',len(neg),'neg')
