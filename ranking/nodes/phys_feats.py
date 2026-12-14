"""每片模組的物理形狀特徵（單格過熱、旁路二極體長條、整片偏熱、熱點位置）。

用途
  對每個 crop 的模組窗（112x112 crop 的 [14:98, 14:98]）算與熱斑物理成因對應的特徵，供 LLP 與實體層級特徵使用：
  R＝W－median(W)，mad＝1.4826·median|R|+1；
  z99＝p99(R)/mad；hot_frac＝mean(R>3mad 且 R>8)；
  cell_z＝(最大 8x14 方塊均值 − median)/mad（單片電池過熱模板）；
  strip_z＝(最熱 1/3 長條均值 − 其他兩條中位)/mad；strip_uni＝最熱長條內 std/mad（旁路二極體：沿長邊、均勻）；
  pu、pv＝top 2% 像素重心的對稱摺疊座標；rel_whole＝模組中位亮度 − 同圖模組中位亮度（整片偏熱）。
  不使用任何標籤與 Public 分數，全自動。
輸入
  --pack  crop 包資料夾（ranking/cnn/build_crop_pack.py 的輸出，需有 {split}_img.npy 與 {split}_meta.parquet）
  split   test | ext | train
輸出
  --out/phys_{split}.parquet
指令範例
  python ranking/nodes/phys_feats.py test --pack work/ranking/crop_pack --out work/ranking/nodes
已知不確定性
  - 偽色調色盤未知、無輻射校正，不能反推絕對溫度，所以只用形狀與相對量。
  - 外部資料健全性檢查（比賽期間的實驗紀錄（不隨包））：cell vs normal 的 cell_z AUC .831；diode vs cell 的 strip_z .691。
"""
import argparse,os,sys,numpy as np,pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('split',choices=['test','ext','train']);ap.add_argument('--pack',default='work/ranking/crop_pack');ap.add_argument('--out',default='work/ranking/nodes');AR=ap.parse_args();os.makedirs(AR.out,exist_ok=True)
from scipy.ndimage import uniform_filter
sp=AR.split;a=np.load(f'{AR.pack}/{sp}_img.npy',mmap_mode='r');m=pd.read_parquet(f'{AR.pack}/{sp}_meta.parquet')
yy,xx=np.mgrid[0:84,0:84];yy=(yy-41.5)/42;xx=(xx-41.5)/42
out=[]
for s in range(0,len(a),2000):
    X=np.asarray(a[s:s+2000,14:98,14:98]).astype(np.float32)
    med=np.median(X.reshape(len(X),-1),1)[:,None,None];R=X-med;mad=1.4826*np.median(np.abs(R).reshape(len(X),-1),1)+1
    z99=np.percentile(R.reshape(len(X),-1),99,axis=1)/mad
    hot=((R>3*mad[:,None,None])&(R>8)).mean((1,2))
    bx=uniform_filter(R,size=(1,8,14));cell=bx.reshape(len(X),-1).max(1)/mad
    st=np.stack([R[:,:,0:28].mean((1,2)),R[:,:,28:56].mean((1,2)),R[:,:,56:84].mean((1,2))],1)
    j=st.argmax(1);oth=np.array([np.median(np.delete(r,k)) for r,k in zip(st,j)])
    strip=(st.max(1)-oth)/mad
    uni=np.array([R[i,:,28*k:28*k+28].std() for i,k in enumerate(j)])/mad
    t=np.percentile(R.reshape(len(X),-1),98,axis=1)[:,None,None];w=(R>=t).astype(np.float32);ws=w.sum((1,2))+1e-6
    u=np.abs((w*xx).sum((1,2))/ws);v=np.abs((w*yy).sum((1,2))/ws)
    out.append(pd.DataFrame(dict(z99=z99,hot_frac=hot,cell_z=cell,strip_z=strip,strip_uni=uni,pu=u,pv=v)))
f=pd.concat(out,ignore_index=True);f['rel_whole']=(m.g_median-m.img_mod_median).values
f=pd.concat([m[['image_key','obj_idx']+[c for c in ('label','def_group','is_color') if c in m]].reset_index(drop=True),f],axis=1)
f.to_parquet(f'{AR.out}/phys_{sp}.parquet');print(sp,len(f));print(f.describe().round(2).T[['mean','50%','std']])
