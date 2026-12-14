"""把 cnn_scores 併進節點表，算實體平均 cnn_em 與各種組合排名（nodes_cnn.parquet）。

用途
  score（單幀交叉擬合 CNN 分數）→ cnn_em＝同實體（entity_new）內 score 平均；
  nhsB＝同實體內「sub86a（灰階+300 前的偽色前底檔）標為 hotspot 的幀數」，r_nhs／r_em／r_fr 為對應百分位排名，cmb* 為組合排名。
  nodes_cnn.parquet 是 LLP 與批次排序共用的節點表（欄位 score、cnn_em、hsB、nhsB、r_nhs、r_em、r_fr 等）。
  程式後半的「Public 三層尺」AUC 與批次池統計是診斷，需要歷史提交檔 --subs-dir（sub90a／sub90b／sub90c），不給就略過，不影響輸出。
輸入
  --cnn-scores aggregate_selftrain.py 的輸出；--nodes nodes.parquet；
  --sub86a 底檔提交 JSON（比賽期間 sub86a_ctxEnt300，預設 work/chain/sub86a_ctxEnt300.json）
輸出  --out nodes_cnn.parquet
指令範例
  python ranking/cnn/make_nodes_cnn.py --cnn-scores work/ranking/nodes/cnn_scores.parquet --nodes work/ranking/nodes/nodes.parquet --out work/ranking/nodes/nodes_cnn.parquet
已知不確定性
  - 診斷用的三層（t1 p≈.4、t2≈.2、t3<0）是 Public 判讀過的傳播批次；對任何由 ens 衍生的特徵有洩漏，只能評非 ens 特徵（比賽期間的實驗紀錄（不隨包））。
  - 「0.75·rank(nhs)+0.25·rank(cnn_em)」的增益部分可能來自打破 nhs 同分。
"""
import argparse,json,os,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser()
ap.add_argument('--cnn-scores',default='work/ranking/nodes/cnn_scores.parquet');ap.add_argument('--nodes',default='work/ranking/nodes/nodes.parquet')
ap.add_argument('--sub86a',default='work/chain/sub86a_ctxEnt300.json');ap.add_argument('--subs-dir',default=None,help='診斷用：含 sub90a/b/c 提交 JSON 的資料夾（選用）')
ap.add_argument('--out',default='work/ranking/nodes/nodes_cnn.parquet');AR=ap.parse_args()
c=pd.read_parquet(AR.cnn_scores)
d=pd.read_parquet(AR.nodes).merge(c,on=['image_key','obj_idx'])
B=json.load(open(AR.sub86a,encoding='utf-8'))
d['hsB']=[int(B[k][int(i)]['label']=='hotspot') for k,i in zip(d.image_key,d.obj_idx)]
g=d.groupby('entity_new');d['nhsB']=g.hsB.transform('sum');d['cnn_em']=g.score.transform('mean')
col=d.is_color==1
d['r_nhs']=d.nhsB.rank(pct=True);d['r_em']=d[col].cnn_em.rank(pct=True);d['r_fr']=d.score.rank(pct=True)
for w in (0,.25,.5,.75,1):d[f'cmb{w}']=w*d.r_nhs+(1-w)*d.r_em
d['cmb3']=(d.r_nhs+d.r_em+d.r_fr)/3
if AR.subs_dir:
    L=lambda n:json.load(open(f'{AR.subs_dir}/{n}.json',encoding='utf-8'))
    A=L('sub90a_prop300_crackS');Bb=L('sub90b_prop600_crackS');Cc=L('sub90c_propAll_crackS')
    idx={k:j for j,k in enumerate(zip(d.image_key,d.obj_idx.astype(int)))}
    diff=lambda X,Y:[idx[(k,i)] for k in X if '/IR/' in k for i,(x,y) in enumerate(zip(X[k],Y[k])) if x['label']!=y['label']]
    t={'t1':diff(B,A),'t2':diff(A,Bb),'t3':diff(Bb,Cc)}
    def A3(k):return [round(roc_auc_score(np.r_[np.ones(len(t[a])),np.zeros(len(t[b]))],np.r_[d[k].values[t[a]],d[k].values[t[b]]]),3) for a,b in (('t1','t3'),('t1','t2'),('t2','t3'))]
    for k in ['nhsB','cnn_em','score']+[f'cmb{w}' for w in (0,.25,.5,.75,1)]+['cmb3']:r=A3(k);print(k,r,round(sum(r),3))
    # 池：sub90a 偽色 hs（可刪）與非 hs（可加）依 cnn_em
    h=d[col&(d.hs==1)];n=d[col&(d.hs==0)]
    print('sub90a color hs',len(h),'cnn_em quantiles',h.cnn_em.quantile([.05,.1,.25,.5]).round(3).to_dict())
    print('t1 cnn_em median',round(d.cnn_em.values[t['t1']].mean(),3),'t2',round(d.cnn_em.values[t['t2']].mean(),3),'t3',round(d.cnn_em.values[t['t3']].mean(),3))
    for th in (.3,.4,.5):print('nonhs cnn_em>=',th,(n.cnn_em>=th).sum(),'ents',n[n.cnn_em>=th].entity_new.nunique(),'| hs cnn_em<',th/3,(h.cnn_em<th/3).sum())

os.makedirs(os.path.dirname(AR.out) or '.',exist_ok=True)
d.to_parquet(AR.out)
