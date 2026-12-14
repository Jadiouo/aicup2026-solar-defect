"""簡版 LLP（r92／r93 階段）：核心特徵與物理特徵的每框機率，輸出 llp_P_phys.parquet（批次挑選的「共識」用）。

用途
  只用 hotspot 方程式（沒有 panel 方程式）：TP_s＝F_s·(N_s+G)/2，N_s＝n_color+ρ·n_gray（ρ=.388、G=1075），
  模型 TP_s ≈ Σ_color σ(b+w·x)+ρ Σ_gray σ(bg+wg·xg)。對 3 組特徵各擬合一次（這三組的機率欄名就是 parquet 的欄）：
    core+phys     r_nhs, cnn_em, score, p_score_ens, p_clf_D ＋ z99, e_z99_med, e_persist, e_loc_std, strip_z, rel_whole
    nhs+cnn+phys  r_nhs, cnn_em, score ＋ 同上物理 6 項
    cnn           cnn_em, score
  輸出每個偽色節點的三欄 p，另附 hs（參考提交 sub93a 是否標 hotspot）與 nonB（sub48_best 中非「模組內部隱裂」B 句的 hotspot）。
  最終鏈裡由 postprocess/ 的批次挑選取三欄 p 的 top／bottom 交集當「共識」。
輸入
  --nodes-phys nodes_phys.parquet（預設 assets/scores/nodes_phys.parquet）
  --reference 比賽期間 sub90a_prop300_crackS：只納入「IR polygon 與它相同」的歷史提交（預設 work/chain/…）
  --sub93a 與 --sub48 兩個提交 JSON（hs 與 nonB 欄）；--subs-dir 歷史提交資料夾；--scores 排行榜成績 CSV
輸出  --out/llp_P_phys.parquet（index 為節點序號；欄 core+phys, nhs+cnn+phys, cnn, hs, nonB）
指令範例  python ranking/llp/llp_pick_phys.py
已知不確定性
  - 讀 Public 排行榜成績（見 ranking/README.md「使用 Public 排行榜成績的部分」）。
  - 擬合列數取決於 --subs-dir 內有哪些歷史提交檔；比賽期間是 51 列（參考提交之前的版本）。若檔案不齊，p 會不同。
  - 比賽期間另有 LOSO 特徵組比較（r92 llp_fit.py、r93 llp_phys.py）與挑框診斷（與 sub93b／c 的重疊），本檔略去，只留產生 parquet 的部分。
"""

import argparse,json,os,numpy as np,pandas as pd
from scipy.optimize import minimize
ap=argparse.ArgumentParser()
ap.add_argument('--nodes-phys',default='assets/scores/nodes_phys.parquet');ap.add_argument('--reference',default='work/chain/sub90a_prop300_crackS.json')
ap.add_argument('--sub93a',default='work/chain/sub93a_90aRm34Add125.json');ap.add_argument('--sub48',default='work/chain/sub48_best.json')
ap.add_argument('--subs-dir',default='work/chain');ap.add_argument('--scores',default='assets/ranking/public_scores_for_llp.csv');ap.add_argument('--out',default='work/ranking/llp')
AR=ap.parse_args();os.makedirs(AR.out,exist_ok=True)
RHO,G=.388,1075
d=pd.read_parquet(AR.nodes_phys)
idx={k:j for j,k in enumerate(zip(d.image_key,d.obj_idx.astype(int)))}
A=json.load(open(AR.reference,encoding='utf-8'))
r=pd.read_csv(AR.scores).drop_duplicates('submission')
H=[];names=[]
for f,h in zip(r.submission,r.TIoU_hotspot):
    p=os.path.join(AR.subs_dir,f)
    if not os.path.exists(p):continue
    S=json.load(open(p,encoding='utf-8'))
    if not all(len(S.get(k,[]))==len(A[k]) and all(x['points']==y['points'] for x,y in zip(S[k],A[k])) for k in A if '/IR/' in k):continue
    v=np.zeros(len(d),bool)
    for k in A:
        if '/IR/' in k:
            for i,o in enumerate(S[k]):
                if o['label']=='hotspot':v[idx[(k,i)]]=True
    H.append(v);names.append((f,h))
H=np.array(H);hs=np.array([h for _,h in names]);col=d.is_color.values==1
N=H[:,col].sum(1)+RHO*H[:,~col].sum(1);TP=hs*(N+G)/2
print(len(names),'subs')
z=lambda x:(x-np.nanmean(x))/np.nanstd(x)
d['r_nhs']=d.nhsB.rank(pct=True)
GX=np.c_[z(d.p_score_ens.values),z(d.p_ctx.values)][~col]
def build(fs):return np.nan_to_num(np.c_[[z(d[c].values) for c in fs]].T)[col]
def pred(th,X,Hs):
    k=X.shape[1];pc=1/(1+np.exp(-(th[0]+X@th[1:1+k])));pg=1/(1+np.exp(-(th[1+k]+GX@th[2+k:4+k])))
    return Hs[:,col]@pc+RHO*Hs[:,~col]@pg,pc,pg
def fit(X,Hs,T,lam=.3):
    k=X.shape[1];th0=np.r_[-3,np.zeros(k),-3,0,0]
    f=lambda th:np.sum((pred(th,X,Hs)[0]-T)**2/(T+50))+lam*np.sum(th[1:1+k]**2)+lam*np.sum(th[2+k:]**2)
    return minimize(f,th0,method='L-BFGS-B').x
PH=['z99','e_z99_med','e_persist','e_loc_std','strip_z','rel_whole']
core=['r_nhs','cnn_em','score','p_score_ens','p_clf_D']
for c in PH:d[c]=d[c].fillna(d[c].median())
M={'core+phys':core+PH,'nhs+cnn+phys':['r_nhs','cnn_em','score']+PH,'cnn':['cnn_em','score']}
S=json.load(open(AR.sub93a,encoding='utf-8'));b48=json.load(open(AR.sub48,encoding='utf-8'))
nonB={idx[(k,i)] for k in b48 for i,o in enumerate(b48[k]) if o['label']=='hotspot' and not o['reason'].startswith('研判為模組內部隱裂')}
h=np.zeros(len(d),bool)
for k in S:
    if '/IR/' in k:
        for i,o in enumerate(S[k]):h[idx[(k,i)]]=o['label']=='hotspot'
ci=np.where(col)[0];P={}
for nm,fs in M.items():
    X=build(fs);th=fit(X,H,TP);tp,pc,pg=pred(th,X,np.r_[H,h[None]]);P[nm]=pc;print(nm,'pred TP sub93a',round(tp[-1],1))
P=pd.DataFrame(P,index=ci);P['hs']=h[ci];P['nonB']=[i in nonB for i in ci]
P.to_parquet(f'{AR.out}/llp_P_phys.parquet')
