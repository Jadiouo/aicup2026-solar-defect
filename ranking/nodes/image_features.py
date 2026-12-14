"""圖層級特徵：每張影像的 top1／top2 間距／高分模組數、場景層平均，用於判斷「稀疏圖」與「密集圖」。

用途
  只用 test 模組的 cnn_em 分數（無標籤）算每張影像的圖層特徵：i_top1（影像內最高 logit）、i_gap、i_top3、
  i_logn（log 模組數）、i_nhi／i_fhi（cnn_em>.5 的數量／比例）、i_nmid；場景層 s_top1、s_nimg；
  節點相對量 n_rel、n_lrk。最終提交鏈用其中的 i_logn（圖內模組數）區分稀疏灰階圖（模組數 <= 64）。
輸入
  --nodes-phys  nodes_phys.parquet（含 cnn_em、is_color、scene）
輸出
  --out/imgfeat.parquet（每節點一列）
指令範例
  python ranking/nodes/image_features.py --nodes-phys work/ranking/nodes/nodes_phys.parquet
已知不確定性
  - 以「圖內模組數 <= 64」刪灰階 hotspot 的決定，是依 Public 判讀（密集灰階圖推論不在 Public）；本腳本只提供特徵。
"""
import argparse,os,numpy as np,pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('--nodes-phys',default='work/ranking/nodes/nodes_phys.parquet');ap.add_argument('--out',default='work/ranking/nodes');AR=ap.parse_args();os.makedirs(AR.out,exist_ok=True)
d=pd.read_parquet(AR.nodes_phys)
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
d['L']=lg(d.cnn_em.values)
g=d.groupby('image_key')
d['rk']=g.L.rank(ascending=False,method='first')
srt=g.L.apply(lambda s:np.sort(s.values)[::-1])
top1=srt.apply(lambda a:a[0]);top2=srt.apply(lambda a:a[1] if len(a)>1 else a[0]-4);top3m=srt.apply(lambda a:a[:3].mean())
n=g.size();nhi=g.cnn_em.apply(lambda s:(s>.5).sum());nmid=g.cnn_em.apply(lambda s:(s>.1).sum())
im=pd.DataFrame(dict(i_top1=top1,i_gap=top1-top2,i_top3=top3m,i_logn=np.log(n),i_nhi=np.log1p(nhi),i_fhi=nhi/n,i_nmid=np.log1p(nmid)))
im.index.name=None;im['image_key']=im.index;im['is_color']=g.is_color.first();im['scene']=g.scene.first()
sc=im.groupby('scene').agg(s_top1=('i_top1','mean'),s_nimg=('i_top1','size'))
im=im.join(sc,on='scene');im['s_nimg']=np.log(im.s_nimg)
out=d[['image_key','obj_idx','L','rk']].rename(columns={'L':'n_L','rk':'n_rk'}).merge(im,on='image_key')
out['n_rel']=out.n_L-out.i_top1;out['n_lrk']=np.log(out.n_rk)
out.to_parquet(f'{AR.out}/imgfeat.parquet');print(out.describe().T.to_string())
print(out.groupby('is_color')[['i_top1','i_gap','i_nhi','i_fhi']].mean())
