"""跨幀物理特徵：實體內熱點位置穩定度、熱點持續率，並與 nodes_cnn 合併成 nodes_phys。

用途
  把 phys_feats.py 的逐框特徵併進節點表（make_nodes_cnn.py 的輸出 nodes_cnn.parquet），再算實體層級特徵：
  e_*_med（實體內中位）、e_loc_std（熱點摺疊位置 pu,pv 的標準差）、dloc（本幀偏離實體中位）、
  e_persist（實體內 z99>3 的幀比例）、e_cell_persist。物理依據（推論）：真熱斑固定在模組上，每幀同位置；
  反光隨視角移動。輸出 nodes_phys.parquet 是 LLP 與後續批次排序共同吃的節點表。
輸入
  --nodes-cnn  nodes_cnn.parquet；--phys  phys_test.parquet（phys_feats.py test 的輸出）
  診斷（選用）：--subs-dir 指到歷史提交 JSON 資料夾，且需有 sub86a/sub90a/sub90b/sub90c/sub91a/sub92b/sub92c；
  有給才會印「Public 三層尺」AUC（用 Public 判定過的批次評估特徵），不影響輸出檔。
輸出
  --out/nodes_phys.parquet
指令範例
  python ranking/nodes/phys_entity.py --nodes-cnn work/ranking/nodes/nodes_cnn.parquet --phys work/ranking/nodes/phys_test.parquet
已知不確定性
  - 實體層級特徵依賴實體表正確率；e_loc_std 的方向與「反光會移動」相反（可能混到實體大小），權重解讀要小心（比賽期間的實驗紀錄（不隨包））。
  - 診斷段使用 Public 排行榜判定過的提交批次，屬於使用 Public 成績的部分（見 ranking/README.md）。
"""
import argparse,json,os,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser();ap.add_argument('--nodes-cnn',default='work/ranking/nodes/nodes_cnn.parquet');ap.add_argument('--phys',default='work/ranking/nodes/phys_test.parquet');ap.add_argument('--subs-dir',default=None);ap.add_argument('--out',default='work/ranking/nodes');AR=ap.parse_args();os.makedirs(AR.out,exist_ok=True)
d=pd.read_parquet(AR.nodes_cnn);f=pd.read_parquet(AR.phys).drop(columns=[c for c in ('label','def_group','is_color') if c in ('label','def_group','is_color')],errors='ignore')
d=d.merge(f,on=['image_key','obj_idx'],how='left');assert d.z99.notna().all()
g=d.groupby('entity_new')
for c in ('pu','pv','z99','cell_z','strip_z'):d['e_'+c+'_med']=g[c].transform('median')
d['e_loc_std']=np.sqrt(g.pu.transform('std')**2+g.pv.transform('std')**2).fillna(.5)
d['dloc']=np.sqrt((d.pu-d.e_pu_med)**2+(d.pv-d.e_pv_med)**2)
d['e_persist']=g.z99.transform(lambda x:(x>3).mean())
d['e_cell_persist']=g.cell_z.transform(lambda x:(x>3).mean())
d.loc[d.esz<2,['e_loc_std','e_persist','e_cell_persist']]=np.nan
if AR.subs_dir:
    L=lambda n:json.load(open(f'{AR.subs_dir}/{n}.json',encoding='utf-8'))
    B=L('sub86a_ctxEnt300');A=L('sub90a_prop300_crackS');Bb=L('sub90b_prop600_crackS');Cc=L('sub90c_propAll_crackS')
    idx={k:j for j,k in enumerate(zip(d.image_key,d.obj_idx.astype(int)))}
    diff=lambda X,Y:[idx[(k,i)] for k in X if '/IR/' in k for i,(x,y) in enumerate(zip(X[k],Y[k])) if x['label']!=y['label']]
    t={'t1':diff(B,A),'t2':diff(A,Bb),'t3':diff(Bb,Cc),'a91':diff(A,L('sub91a_fracAdd')),'rm92b':diff(L('sub91a_fracAdd'),L('sub92b_cnnAgreeRm')),'add92c':diff(L('sub92b_cnnAgreeRm'),L('sub92c_cnnAgreeRmAdd'))}
    cols=['z99','cell_z','strip_z','strip_uni','hot_frac','rel_whole','e_z99_med','e_cell_z_med','e_strip_z_med','e_loc_std','dloc','e_persist','e_cell_persist','cnn_em','nhsB']
    def au(a,b,c):
        x=np.r_[d[c].values[t[a]],d[c].values[t[b]]];y=np.r_[np.ones(len(t[a])),np.zeros(len(t[b]))];x=np.where(np.isnan(x),np.nanmedian(x),x);return round(roc_auc_score(y,x),3)
    print(pd.DataFrame({c:[au('t1','t3',c),au('t1','t2',c),au('t2','t3',c),au('add92c','a91',c)] for c in cols},index=['t1vt3','t1vt2','t2vt3','92c(p.30)v91a(p.21)']).T.to_string())
    print('rm92b (p~0) vs other sub90a color hs: means');h=d[(d.is_color==1)&(d.hs==1)]
    print(pd.DataFrame({'rm92b':d.iloc[t['rm92b']][cols].mean(),'other_hs':h[~h.index.isin(t['rm92b'])][cols].mean()}).round(3).T.to_string())

d.to_parquet(f'{AR.out}/nodes_phys.parquet')
