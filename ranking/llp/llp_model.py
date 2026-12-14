"""LLP 的早期（P 版）實作：以前 54 列提交擬合 p，用於產生 CNN 自訓的「軟標籤」；也含錨定留一評估。

用途
  與 llp_fit.py 同一個模型家族（hotspot 方程式＋panel 方程式、π_gray=.388、G=1075），是 r94→r97 階段的版本：
  方程式的 era 分段、K、C_era 一起擬合，特徵 core 5 項＋物理 6 項；沒有 lam／cal／gr 變體。
  本檔被 llp_soft_labels.py 匯入（取 fit、unpack、X、GXn、C、TH 等）；單獨執行時做 54 列 LOSO 與 48 列 clean 前推評估
  （run：all／clean／fwd6 三組錨定誤差，輸出 errs_<tag>.csv、metrics_<tag>.csv、th_<tag>_all.pt）。
輸入（環境變數；預設值指向發布資產）
  LLP_PQ    節點表 parquet（預設 assets/scores/nodes_phys.parquet）；若評估新的 CNN 分數，指到 aggregate_variants.py 的輸出
  LLP_H／LLP_M  歷史提交矩陣與 meta（預設與 llp_fit.py 相同）；LLP_NROWS 取前 N 列（預設 54，對應比賽期間時點）
  LLP_OUT   輸出資料夾（預設 work/ranking/llp）
指令範例  OMP_NUM_THREADS=4 python ranking/llp/llp_model.py base
已知不確定性
  - 與 llp_fit.py 的 base 版不是同一份程式；兩者的 p 沒有在包內做逐位元比對（推論：模型相同、列數與收斂預算不同）。
  - 讀 Public 排行榜成績（見 ranking/README.md「使用 Public 排行榜成績的部分」）。
  - NTR=48 的分界（clean 版不含 sub91a／92b／92c／93a／94b／94c 之後的列）是比賽期間為避免用到已被 Public 判讀過的批次而定。
"""
import sys,numpy as np,pandas as pd,torch
torch.set_num_threads(4);torch.set_default_dtype(torch.float64)
import os;PQ=os.environ.get('LLP_PQ','assets/scores/nodes_phys.parquet');d=pd.read_parquet(PQ)
NR=int(os.environ.get('LLP_NROWS',54));OUT=os.environ.get('LLP_OUT','work/ranking/llp');os.makedirs(OUT,exist_ok=True)
H=np.load(os.environ.get('LLP_H','assets/public_dependent/submission_history_matrix.npy'))[:NR];m=pd.read_csv(os.environ.get('LLP_M','assets/ranking/submission_history_meta.csv')).iloc[:NR].reset_index(drop=True)
RHO,G0,TH,TP_=.388,1075,.92,.95
col=d.is_color.values==1;S=len(H)
PH=['z99','e_z99_med','e_persist','e_loc_std','strip_z','rel_whole'];core=['r_nhs','cnn_em','score','p_score_ens','p_clf_D']
for c in PH:d[c]=d[c].fillna(d[c].median())
z=lambda x:(x-np.nanmean(x))/np.nanstd(x)
X=torch.tensor(np.nan_to_num(np.c_[[z(d[c].values) for c in core+PH]].T));GXn=torch.tensor(np.nan_to_num(np.c_[z(d.p_score_ens.values),z(d.p_ctx.values)]))
Ht=torch.tensor(H.astype(float));C=torch.tensor(col.astype(float))
img=pd.factorize(d.image_key)[0];NI=img.max()+1;ent=pd.factorize(d.entity_new.fillna(-1).astype(int).astype(str)+np.where(d.entity_new.isna(),d.image_key+d.obj_idx.astype(str),''))[0];NE=ent.max()+1
img_t=torch.tensor(img);ent_t=torch.tensor(ent)
hs=m.hs.values;pn=m.pn.values;era=pd.factorize(m.cr.fillna(m.cr.iloc[0]).round(5))[0];NER=era.max()+1;hasp=~np.isnan(pn)
Nold=H[:,col].sum(1)+RHO*H[:,~col].sum(1);scale=(Nold+G0)/2;TPobs=hs*scale
Ham=(H[:,None,:]!=H[None,:,:]).sum(2)
k=X.shape[1]
def unpack(th,o):
    i=0;out={}
    for n,sz in (('b',1),('w',k),('bg',1),('wg',2),('ag',1),('lG',1),('Ce',NER),('lK',1),('u',NI if o.get('I') else 0),('e',NE if o.get('E') else 0)):
        out[n]=th[i:i+sz];i+=sz
    return out
def npar(o):return 1+k+1+2+1+1+NER+1+(NI if o.get('I') else 0)+(NE if o.get('E') else 0)
def model(th,o,Hs):
    q=unpack(th,o);lin=torch.where(C>0,q['b']+X@q['w'],q['bg']+GXn@q['wg'])
    if o.get('E'):lin=lin+q['e'][ent_t]
    p=torch.sigmoid(lin)
    ag=q['ag'] if o.get('R') else torch.tensor([np.log(RHO/(1-RHO))])
    lpi=torch.where(C>0,torch.tensor(8.),ag.expand_as(C))  # π_color≈1 固定尺度
    if o.get('I'):lpi=lpi+q['u'][img_t]
    pi=torch.sigmoid(lpi);G=torch.exp(q['lG']) if o.get('R') else torch.tensor([G0])
    if not o.get('R'):pi=torch.where(C>0,torch.ones_like(C),torch.full_like(C,RHO))
    Spi=Hs@pi;Sp=Hs@(pi*p*TH);Snp=Hs@(pi*(1-p))
    Fh=2*Sp/(Spi+G)
    K=torch.exp(q['lK']);Fp=2*(q['Ce'][torch.tensor(eraS)]-TP_*Snp)/(K-Spi) if o.get('P') else None
    return Fh,Fp,q
def loss(th,o,ids):
    global eraS;eraS=era[ids];Fh,Fp,q=model(th,o,Ht[ids]);h=torch.tensor(hs[ids]);sc=torch.tensor(scale[ids])
    rh=(Fh-h)*sc
    if o.get('D'):
        nn=[ids[np.argmin(np.where(np.isin(ids,[s]),1e9,Ham[s][ids]))] for s in ids];pos={s:j for j,s in enumerate(ids)};jn=torch.tensor([pos[x] for x in nn])
        rh=rh-rh[jn]
    L=torch.sum(rh**2/(torch.tensor(TPobs[ids])+50))
    if o.get('P'):
        hp=hasp[ids];K=torch.exp(q['lK']);rp=((Fp-torch.tensor(np.nan_to_num(pn[ids])))*K/2)[torch.tensor(hp)]
        L=L+o.get('wp',1.)*torch.sum(rp**2/(torch.tensor(TPobs[ids][hp])+50))
    lam=.3;L=L+lam*(q['w']**2).sum()+lam*(q['wg']**2).sum()
    if o.get('I'):L=L+o.get('lu',3.)*(q['u']**2).sum()
    if o.get('E'):L=L+o.get('le',3.)*(q['e']**2).sum()
    return L
def fit(o,ids):
    th=torch.zeros(npar(o));q=unpack(th,o);q['b'][:]=-3;q['bg'][:]=-3;q['ag'][:]=np.log(RHO/(1-RHO));q['lG'][:]=np.log(G0);q['lK'][:]=np.log(84000);q['Ce'][:]=.4665*84000
    th.requires_grad_(True);opt=torch.optim.LBFGS([th],lr=1,max_iter=500,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
    def cl():
        opt.zero_grad();L=loss(th,o,ids);L.backward();return L
    opt.step(cl);opt.step(cl);return th.detach()
def pred_hs(th,o,s):
    global eraS;eraS=era[[s]];Fh,Fp,_=model(th,o,Ht[[s]]);return float(Fh[0]),(float(Fp[0]) if Fp is not None else np.nan)
# ---------------- r97 評估：P 版，錨定、排除 trivial ----------------
NTR=48  # clean 模式：訓練列 0..47（不含 sub91a/92b/92c/93a/94b/94c 之前後批次：列 48..53）
triv=np.array([np.sort(np.where(np.arange(S)==s,1e9,Ham[s]))[0]==0 for s in range(S)])
def anch_err(th,o,s,ids):
    fh,_=pred_hs(th,o,s);a=ids[np.argmin(Ham[s][ids])];fa,_=pred_hs(th,o,a)
    return ((fh-fa)-(hs[s]-hs[a]))*scale[s],(fh-hs[s])*scale[s]
def run(tag,o={'P':1}):
    res={}
    # all：54 筆 LOSO
    ea=np.zeros(S);eu=np.zeros(S)
    for s in range(S):
        ids=np.array([j for j in range(S) if j!=s]);th=fit(o,ids);ea[s],eu[s]=anch_err(th,o,s,ids)
    nt=~triv;res['all_anch_nontriv']=np.sqrt(np.mean(ea[nt]**2));res['all_anch_nontriv_no5big']=np.sqrt(np.mean(ea[nt&~np.isin(np.arange(S),[1,2,3,19,21])]**2))
    res['all_anch_recent13']=np.sqrt(np.mean(ea[nt][-13:]**2));res['all_unanch']=np.sqrt(np.mean(eu**2));res['n_nontriv']=int(nt.sum())
    # clean：訓練 0..47 內 LOSO，再前推 48..53
    tr=np.arange(NTR);ec=np.zeros(NTR)
    for s in tr:
        ids=np.array([j for j in tr if j!=s]);th=fit(o,ids);ec[s],_=anch_err(th,o,s,ids)
    th=fit(o,tr);ef=np.array([anch_err(th,o,s,tr)[0] for s in range(NTR,S)])
    ntc=~triv[:NTR];res['clean_loso_anch_nontriv']=np.sqrt(np.mean(ec[ntc]**2));res['fwd6_anch']=np.sqrt(np.mean(ef**2));res['fwd6_nontriv_n']=int((~triv[NTR:]).sum())
    res['fwd6_anch_nontriv']=np.sqrt(np.mean(ef[~triv[NTR:]]**2)) if (~triv[NTR:]).any() else np.nan
    res={k:(round(float(v),2) if not isinstance(v,int) else v) for k,v in res.items()};res['tag']=tag
    print(res,flush=True);pd.DataFrame(dict(sub=m['sub'],anch_all=ea,unanch_all=eu,triv=triv)).to_csv(f'{OUT}/errs_{tag}.csv',index=False)
    pd.DataFrame([res]).to_csv(f'{OUT}/metrics_{tag}.csv',index=False)
    thf=fit(o,np.arange(S));torch.save(dict(th=thf,o=o),f'{OUT}/th_{tag}_all.pt')
    return res
if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'base')
