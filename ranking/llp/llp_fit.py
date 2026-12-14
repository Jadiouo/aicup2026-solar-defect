"""LLP（learning from label proportions）：用歷史提交的 Public 分數，擬合「每個 IR hotspot 預測框是真 GT 的機率 p」。

用途
  每個歷史提交 s 的 H 列給出它標了哪些 IR 模組為 hotspot；Public 給出它的 TIoU_hotspot（hs）與 TIoU_solar_panel（pn）。
  模型：每個節點 p_i＝sigmoid(線性函數)（偽色與灰階各一組係數；偽色特徵＝core 5 項＋物理 6 項，z 標準化），
  hotspot 方程式 F_h,s＝2·Σπ_i p_i·TH / (Σπ_i＋G)（π：偽色 1、灰階 ρ=.388；TH=.92；G=1075 固定），
  panel 方程式 F_p,s＝2(C_era − .95·Σπ_i(1−p_i)) / (K−Σπ_i)（era 依 crack 分數分段，K、C_era 一起擬合），
  損失為兩組方程式的加權殘差平方＋係數 L2。選項 o（命令列 key=val）：
    lam=.97／.9  bag 與 instance 內插（把預測壓向批均值）；  cal=1  校準層 p=a+(b-a)σ(lin)；
    eta=…  熵獎勵；  gr=1 rho_g=…  圖平滑隨機效應（kNN k=5，LLP_FAST=1 可縮短收斂預算）；
    dl=… dvar=…  列對差分方程式；環境變數 LLP_EXTRA=path:col[,path:col] 把新分數當額外特徵。
  最終提交鏈用的是 base、lam=.97、cal=1 三個擬合（比賽期間 tag base64、lam9764、cal64）的 p，
  再由 postprocess/ 的批次挑選程式使用（本包不含批次挑選）。
輸入（環境變數；預設值指向發布資產）
  LLP_PQ     節點表 parquet（需含 r_nhs, cnn_em, score, p_score_ens, p_clf_D, z99, e_z99_med, e_persist, e_loc_std,
             strip_z, rel_whole, p_ctx, entity_new, is_color）預設 assets/scores/nodes_phys.parquet
  LLP_H      歷史提交矩陣 H.npy（預設 assets/public_dependent/submission_history_matrix.npy，64 列）
  LLP_M      逐列 meta CSV（預設 assets/ranking/submission_history_meta.csv）
  LLP_NROWS  只取前 N 列（預設全部）；LLP_G 覆寫 G（預設 1075）；LLP_OUT 輸出資料夾（預設 work/ranking/llp）
輸出  $LLP_OUT/p_<tag>.npy（全部 27,536 節點的 p，與 LLP_PQ 同列序）；--eval 時另有 LOSO 評估：
  errs_<tag>.npy、ploso_<tag>.npy、p54_<tag>.npy、metrics_<tag>.csv
指令範例（CPU，數分鐘；--eval 的留一評估要數十分鐘）
  OMP_NUM_THREADS=4 python ranking/llp/llp_fit.py base64
  OMP_NUM_THREADS=4 python ranking/llp/llp_fit.py lam9764 lam=.97
  OMP_NUM_THREADS=4 python ranking/llp/llp_fit.py cal64 cal=1
硬體：比賽期間在本機 CPU（torch，LBFGS）執行，沒有記錄逐指令耗時（TODO：未留紀錄）。
已知不確定性
  - 這個程式讀 Public 排行榜成績與歷史提交矩陣；沒有這兩份輸入就無法擬合（見 ranking/README.md 「使用 Public 排行榜成績的部分」）。
  - 每次提交都會新增方程式，p 的估計隨 H 列數改變；LBFGS 起點固定，非 --eval 的單次擬合是確定性的（同版本 torch 下），
    不同 torch 版本的數值差異未驗證。
  - 低分端的 p 不可信（比賽期間 11/11 起的結論，只用於「CNN 低＋票數低」才刪框）。
"""
# （比賽期間 r101 的變體說明已併入本檔開頭的 docstring）
import sys,os,json,time,numpy as np,pandas as pd,torch
torch.set_num_threads(4);torch.set_default_dtype(torch.float64)
d=pd.read_parquet(os.environ.get('LLP_PQ','assets/scores/nodes_phys.parquet'))
H0=np.load(os.environ.get('LLP_H','assets/public_dependent/submission_history_matrix.npy'));m0=pd.read_csv(os.environ.get('LLP_M','assets/ranking/submission_history_meta.csv'))
keep=list(range(int(os.environ.get('LLP_NROWS',len(m0)))))   # r104：H 已去掉 sub98b；只取前 LLP_NROWS 列
H=H0[keep];m=m0.iloc[keep].reset_index(drop=True)
OUT=os.environ.get('LLP_OUT','work/ranking/llp')
RHO,G0,TH,TP_=.388,float(os.environ.get('LLP_G',1075)),.92,.95
col=d.is_color.values==1;S=len(H)
PH=['z99','e_z99_med','e_persist','e_loc_std','strip_z','rel_whole'];core=['r_nhs','cnn_em','score','p_score_ens','p_clf_D']
for c in PH:d[c]=d[c].fillna(d[c].median())
z=lambda x:(x-np.nanmean(x))/np.nanstd(x)
XN=np.nan_to_num(np.c_[[z(d[c].values) for c in core+PH]].T)
for _sp in [x for x in os.environ.get('LLP_EXTRA','').split(',') if x]:   # R-A：新分數當額外 LLP 特徵（r97_members 協定）；格式 path:col[,path:col]
    _p,_c=_sp.rsplit(':',1);_x=pd.read_parquet(_p);_x['obj_idx']=_x.obj_idx.astype(int);_m=d[['image_key']].assign(obj_idx=d.obj_idx.astype(int)).merge(_x[['image_key','obj_idx',_c]],on=['image_key','obj_idx'],how='left')
    XN=np.c_[XN,np.nan_to_num(z(_m[_c].values.astype(float)))]
X=torch.tensor(XN);GXn=torch.tensor(np.nan_to_num(np.c_[z(d.p_score_ens.values),z(d.p_ctx.values)]))
Ht=torch.tensor(H.astype(float));C=torch.tensor(col.astype(float));N_=len(d)
hs=m.hs.values;pn=m.pn.values;era=pd.factorize(m.cr.fillna(m.cr.iloc[0]).round(5))[0];NER=era.max()+1;hasp=~np.isnan(pn)
w_node=np.where(col,1.,RHO);Nold=(H*w_node).sum(1);scale=(Nold+G0)/2;TPobs=hs*scale;ybar=TPobs/Nold
PIv=torch.tensor(w_node)
Ham=(H[:,None,:]!=H[None,:,:]).sum(2);Ham2=Ham.copy();np.fill_diagonal(Ham2,10**9);triv=Ham2.min(1)==0
k=X.shape[1];BIG=[1,2,3,19,21]
DL_MAX=int(os.environ.get('LLP_DLMAX',300))   # r104：差分方程式——列對 (s,t) 的框差在 1..DL_MAX 內，ΔTP 的噪音只有 Σp(1-p)，不是各列獨立的 sqrt(TP+50)
PAIRS=np.array([(i,j) for i in range(S) for j in range(i) if 1<=Ham[i,j]<=DL_MAX]);_Dm=None
def dmat():
    global _Dm
    if _Dm is None:_Dm=(Ht[PAIRS[:,0]]-Ht[PAIRS[:,1]])*PIv
    return _Dm
# kNN 圖（gr 變體用）
_edges=None
def edges(kn=5):
    global _edges
    if _edges is None:
        from sklearn.neighbors import NearestNeighbors
        E=[]
        for msk in (col,~col):
            idx=np.where(msk)[0];nn=NearestNeighbors(n_neighbors=kn+1).fit(XN[idx]);_,nb=nn.kneighbors(XN[idx])
            E.append(np.c_[np.repeat(idx,kn),idx[nb[:,1:]].ravel()])
        _edges=torch.tensor(np.vstack(E))
    return _edges
def npar(o):return 1+k+1+2+NER+1+2+(N_ if o.get('gr') else 0)
def unpack(th,o):
    i=0;out={}
    for n,sz in (('b',1),('w',k),('bg',1),('wg',2),('Ce',NER),('lK',1),('cal',2),('u',N_ if o.get('gr') else 0)):
        out[n]=th[i:i+sz];i+=sz
    return out
def pfun(q,o):
    lin=torch.where(C>0,q['b']+X@q['w'],q['bg']+GXn@q['wg'])
    if o.get('gr'):lin=lin+q['u']
    p=torch.sigmoid(lin)
    if o.get('cal'):
        a=.4*torch.sigmoid(q['cal'][0]-2);b=.6+.4*torch.sigmoid(q['cal'][1]+2);p=a+(b-a)*p   # 初值 a≈.047、b≈.95
    return p
def model(th,o,ids):
    q=unpack(th,o);p=pfun(q,o);Hs=Ht[ids];pi=PIv
    Spi=Hs@pi;Sp=Hs@(pi*p*TH);Snp=Hs@(pi*(1-p));Fh=2*Sp/(Spi+G0)
    K=torch.exp(q['lK']);Fp=2*(q['Ce'][torch.tensor(era[ids])]-TP_*Snp)/(K-Spi)
    return Fh,Fp,q,p
def loss(th,o,ids):
    Fh,Fp,q,p=model(th,o,ids);h=torch.tensor(hs[ids]);sc=torch.tensor(scale[ids]);lam=o.get('lam',1.)
    L=lam*torch.sum(((Fh-h)*sc)**2/(torch.tensor(TPobs[ids])+50))
    if lam<1:
        Hs=Ht[ids];yb=torch.tensor(ybar[ids]);Nn=torch.tensor(Nold[ids])
        Sq=(Hs*PIv)@(p**2)-2*yb*((Hs*PIv)@p)+yb**2*(Hs@PIv)   # Σπ(p-ȳ)^2
        L=L+(1-lam)*torch.sum(Nn*Sq/(torch.tensor(TPobs[ids])+50))
    hp=hasp[ids];K=torch.exp(q['lK']);rp=((Fp-torch.tensor(np.nan_to_num(pn[ids])))*K/2)[torch.tensor(hp)]
    L=L+torch.sum(rp**2/(torch.tensor(TPobs[ids][hp])+50))+.3*(q['w']**2).sum()+.3*(q['wg']**2).sum()
    if o.get('dl') and len(PAIRS)>0 and len(ids)==S:   # 差分項只在用全部列時（extrap 用）
        Dm=dmat();dTP=Dm@(p*TH);obs=torch.tensor(TPobs[PAIRS[:,0]]-TPobs[PAIRS[:,1]]);var=Dm.abs()@(p*(1-p))*TH**2+o.get('dvar',25.)
        L=L+o['dl']*torch.sum((dTP-obs)**2/var)
    if o.get('eta'):
        pc=p.clamp(1e-6,1-1e-6);Hn=-(pc*torch.log(pc)+(1-pc)*torch.log(1-pc));L=L-o['eta']*torch.sum(PIv*Hn)
    if o.get('cal'):L=L+.05*(q['cal']**2).sum()
    if o.get('gr'):
        e=edges();u=q['u'];L=L+o.get('rho_g',1.)*((u[e[:,0]]-u[e[:,1]])**2).sum()+.05*(u**2).sum()
    return L
def init(o):
    th=torch.zeros(npar(o));q=unpack(th,o);q['b'][:]=-3;q['bg'][:]=-3;q['lK'][:]=np.log(84000);q['Ce'][:]=.4665*84000;return th
FAST=bool(os.environ.get('LLP_FAST'))
def fit(o,ids,th0=None,it=500,maxstep=8,rtol=1e-7):
    if FAST:it,maxstep,rtol=150,3,1e-5   # gr 變體（27k 參數）縮減收斂預算，結果標註
    """LBFGS 反覆步進到損失相對變化 <rtol（r101 發現單步 500 次未收斂，LOSO RMSE 因此浮動 ±8）"""
    th=(init(o) if th0 is None else th0.clone());th.requires_grad_(True)
    opt=torch.optim.LBFGS([th],lr=1,max_iter=it,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-14)
    def cl():
        opt.zero_grad();L=loss(th,o,ids);L.backward();return L
    prev=None
    for _ in range(maxstep):
        L=float(opt.step(cl))
        if prev is not None and abs(prev-L)<=rtol*max(abs(L),1.):break
        prev=L
    return th.detach()
def predF(th,o,rows):
    Fh,Fp,_,_=model(th,o,np.array(rows));return Fh.numpy()
def anch(th,o,s,ids):
    a=ids[np.argmin(Ham[s][ids])];f=predF(th,o,[s,a]);return ((f[0]-f[1])-(hs[s]-hs[a]))*scale[s],(f[0]-hs[s])*scale[s]
COLD=bool(os.environ.get('COLD'));IT=500
def rm(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def run(tag,o):
    t0=time.time();res={'tag':tag,'opts':json.dumps(o)};thA=fit(o,np.arange(S));ea=np.zeros(S);eu=np.zeros(S);PL=[]
    for s in range(S):
        ids=np.array([j for j in range(S) if j!=s]);th=fit(o,ids,None if COLD else thA,IT);ea[s],eu[s]=anch(th,o,s,ids);PL.append(pfun(unpack(th,o),o).numpy().astype(np.float32))
    nt=~triv;res['all_anch_nontriv']=rm(ea[nt]);res['no5big']=rm(ea[nt&~np.isin(np.arange(S),BIG)]);res['recent13']=rm(ea[nt][-13:]);res['unanch']=rm(eu);res['n_nontriv']=int(nt.sum())
    NTR=48;tr=np.arange(NTR);thT=fit(o,tr);ec=[]
    for s in tr:
        ids=np.array([j for j in tr if j!=s]);th=fit(o,ids,None if COLD else thT,IT);ec.append(anch(th,o,s,ids)[0])
    res['clean_loso']=rm(np.array(ec)[~triv[:NTR]]);ef=np.array([anch(thT,o,s,tr)[0] for s in range(NTR,54)]);res['fwd6']=rm(ef)
    # fwd3：用 0..53 擬合，預測三批
    tr=np.arange(54);th54=fit(o,tr,thA);rows=[]
    names={'sub96a_94cRestore45.json':'sub94c_physRmAdd.json','sub96b_96aAddTop400.json':'sub96a_94cRestore45.json','sub98c_96aRmGraySparse100.json':'sub96a_94cRestore45.json'}
    ix={s:i for i,s in enumerate(m['sub'])}
    for nm,base in (names.items() if S>54 else []):
        s,b=ix[nm],ix[base];f=predF(th54,o,[s,b]);dTPp=(f[0]*scale[s]-f[1]*scale[b]);dTPa=TPobs[s]-TPobs[b];dN=Nold[s]-Nold[b]
        rows.append(dict(batch=nm[:6],dN=round(dN,1),pred_dTP=round(dTPp,1),act_dTP=round(dTPa,1),pred_p=round(dTPp/dN,3),act_p=round(dTPa/dN,3),err_TP=round(dTPp-dTPa,1)))
    res['fwd3_rmse']=rm([r['err_TP'] for r in rows]) if rows else float('nan');res['fwd3']=json.dumps(rows)
    for r in rows:res['p_'+r['batch']]=r['pred_p']
    # 全擬合參數與 p
    p=pfun(unpack(thA,o),o).numpy();q=unpack(thA,o)
    if o.get('cal'):res['cal_a']=float(.4*torch.sigmoid(q['cal'][0]-2));res['cal_b']=float(.6+.4*torch.sigmoid(q['cal'][1]+2))
    os.makedirs(OUT,exist_ok=True);np.save(f'{OUT}/p_{tag}.npy',p);np.save(f'{OUT}/errs_{tag}.npy',np.c_[ea,eu]);np.save(f'{OUT}/ploso_{tag}.npy',np.array(PL))
    p54=pfun(unpack(th54,o),o).numpy();np.save(f'{OUT}/p54_{tag}.npy',p54)
    res['sec']=int(time.time()-t0);res={a:(round(b,2) if isinstance(b,float) else b) for a,b in res.items()}
    print(res,flush=True);return res
def parse(a):
    o={}
    for x in a:
        kk,v=x.split('=');o[kk]=float(v) if kk!='gr' else int(v)
    return o
if __name__=='__main__':
    ev=('--eval' in sys.argv);args=[x for x in sys.argv[1:] if x!='--eval'];tag=args[0];o=parse(args[1:])
    os.makedirs(OUT,exist_ok=True)
    if ev:
        r=run(tag,o);pd.DataFrame([r]).to_csv(f'{OUT}/metrics_{tag}.csv',index=False)
    else:   # 只擬合並存 p̂（最終提交鏈用的做法）
        t0=time.time();th=fit(o,np.arange(S));p=pfun(unpack(th,o),o).numpy()
        Fh,Fp,_,_=model(th,o,np.arange(S));res=(Fh.numpy()-hs)*scale
        print(tag,'S',S,'sec',int(time.time()-t0),'loss',float(loss(th,o,np.arange(S))),'hs-resid TP rms',float(np.sqrt((res**2).mean())),flush=True)
        np.save(f'{OUT}/p_{tag}.npy',p);torch.save(th,f'{OUT}/th_{tag}.pt')
