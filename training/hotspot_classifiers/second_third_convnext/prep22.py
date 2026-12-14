"""D 的資料：v13 臂 2 的全部輸入，只把「擬合色盤」那條路（'fit' 變體的 gray_to_pseudo_v2 / pseudo_to_gray_v2，以及 test 偽色幀的反查）換成新色盤 pal22。
其餘（gray、INFERNO、ironbow 變體、外部資料的選取與隨機種子、官方 train 與 HF 的切分與權重）逐位相同；每種都有「未變的部分必須與舊檔相同」的檢查。
用法：python prep22.py train|ext|hf|test|verify_train   （輸出 data22/（DATA_DIR）與 data22h/（DATA2_DIR），未變檔用符號連結）
train：舊 train_patch 的 'fit' 變體（index 1）原本用 hash(fid) 做種子（每次執行不同，無法重現），改成從舊 patch 對灰階 patch 逐幀迴歸出當時的拉伸 (a,b)，
       再用同一 (a,b) 走新色盤；因此拉伸參數與舊資料相同，唯一差別是色盤。迴歸品質與「舊色盤+還原的 (a,b) 能否重現舊 patch」在 verify_train 檢查。"""
import sys, os, glob, json
sys.path.insert(0,'.'); sys.path.insert(0,'.'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, cv2
import prep10 as P10
from prep10 import warp, H, W
from common import *
import pal22
V=R+'work/hotspot/v22/'; D10=R+'work/hotspot/v10/data10/'; D11=R+'work/hotspot/v11/data11/'; O=V+'data22/'; OH=V+'data22h/'
os.makedirs(O,exist_ok=True); os.makedirs(OH,exist_ok=True)
def link(src,dst):
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(src,dst)
def use_new_palette():
    P10.gray_to_pseudo_v2=pal22.gray_to_pseudo_v22; P10.pseudo_to_gray_v2=pal22.pseudo_to_gray_v22
def stretch_ab(g,a,b):
    o=g.astype(np.float32); return np.where(g>0,np.clip(a*o+b,1,255),0).astype(np.uint8)
def old_roundtrip(g): return P10.roundtrip(g,'fit')
# ------------------------------------------------------------------ train
def recover_ab(P0,P1):
    """P0,P1: (n,H,W) 灰階 patch 與舊 fit 變體 patch；回傳 (a,b,殘差 rmse,點數)。只用兩者都在 [12,243] 的像素"""
    x=P0.astype(np.float64).ravel(); y=P1.astype(np.float64).ravel(); k=(x>=12)&(x<=243)&(y>=6)&(y<=249)
    if k.sum()<500: return np.nan,np.nan,np.nan,int(k.sum())
    A=np.stack([x[k],np.ones(k.sum())],1); sol=np.linalg.lstsq(A,y[k],rcond=None)[0]; res=y[k]-A@sol
    return float(sol[0]),float(sol[1]),float(np.sqrt((res**2).mean())),int(k.sum())
def train_frame(a):
    fid,rows,ab,use_new=a
    g=cv2.imread(TR+'image/%s.jpg'%fid)[:,:,0].copy()
    sh=[s for s in load_shapes(fid) if s[0] in('solar_panel','hotspot') and (s[1].max(0)-s[1].min(0)).min()>=4]
    if use_new: use_new_palette()
    v=P10.roundtrip(stretch_ab(g,ab[0],ab[1]),'fit')
    return [warp(v,sh[i][1]) for i in rows],float(np.median(v[v>0])) if (v>0).any() else 1.
def run_train(verify=False):
    m=pd.read_csv(D10+'train_meta.csv'); P=np.load(D10+'train_patch.npy',mmap_mode='r'); F=np.load(D10+'train_fmed.npy')
    by={}
    for r,(f,i) in enumerate(zip(m.frame,m.idx)): by.setdefault(f,[]).append((r,i))
    ab={}; q=[]
    for f,v in by.items():
        rr=[r for r,_ in v]; a,b,rm,n=recover_ab(np.asarray(P[rr,0]),np.asarray(P[rr,1])); a=a if np.isnan(a) else min(max(a,0.45),1.0); b=b if np.isnan(b) else min(max(b,0.0),255*(1-a)); ab[f]=(a,b); q.append((f,a,b,rm,n))
    q=pd.DataFrame(q,columns=['frame','a','b','rmse','n']); q.to_csv(V+'train_ab.csv',index=False)
    print('recovered (a,b): frames',len(q),'NaN',int(q.a.isna().sum()),'a range',q.a.min().round(3),q.a.max().round(3),'b range',q.b.min().round(1),q.b.max().round(1),'rmse p50/p90/max',q.rmse.quantile([.5,.9,1]).round(2).tolist())
    if verify:
        fs=list(by)[:120]; from multiprocessing import Pool
        with Pool(4) as p: res=p.map(train_frame,[(f,[i for _,i in by[f]],ab[f],False) for f in fs],chunksize=4)
        d=[];eq=[];fd=[]
        for f,(pp,fm) in zip(fs,res):
            for (r,_),pa in zip(by[f],pp): d.append(np.abs(pa.astype(int)-P[r,1].astype(int))[P[r,1]>0]); eq.append(((pa==P[r,1])).mean())
            fd.append(abs(fm-F[by[f][0][0],1]))
        d=np.concatenate(d); print('verify（舊色盤 + 還原的 (a,b)）對舊 var1 patch：mean|diff| %.3f  p99 %.1f  frac(diff<=2) %.4f  逐 patch 完全相同比例 %.3f  fmed |diff| mean %.3f max %.2f'%(d.mean(),np.percentile(d,99),(d<=2).mean(),np.mean(eq),np.mean(fd),np.max(fd)))
        return
    from multiprocessing import Pool
    with Pool(4) as p: res=p.map(train_frame,[(f,[i for _,i in v],ab[f],True) for f,v in by.items()],chunksize=8)
    P2=np.array(P,copy=True); F2=F.copy()
    for (f,v),(pp,fm) in zip(by.items(),res):
        for (r,_),pa in zip(v,pp): P2[r,1]=pa; F2[r,1]=fm
    assert (P2[:,[0,2,3]]==np.asarray(P)[:,[0,2,3]]).all()
    np.save(O+'train_patch.npy',P2); np.save(O+'train_fmed.npy',F2); link(D10+'train_meta.csv',O+'train_meta.csv')
    print('train',P2.shape,'變體 1 與舊檔不同的 patch 比例',float((P2[:,1]!=np.asarray(P)[:,1]).any((1,2)).mean()))
# ------------------------------------------------------------------ ext (raptor / suas / ts)
def run_ext():
    use_new_palette(); d=R+'data/ext/'
    def ext(which):
        rng=np.random.default_rng(10)
        if which=='suas':
            dd=d+'suas_pv_fault_cls/PV_Fault_Classification_Dataset/'; pos=sorted(glob.glob(dd+'1/*.jpg')+glob.glob(dd+'2/*.jpg')); neg=sorted(glob.glob(dd+'8/*.jpg')); neg=list(rng.choice(neg,min(1500,len(neg)),replace=False))
            ims=[cv2.imread(f,0) for f in pos+neg]
        elif which=='ts':
            dd=d+'thermosolar/ImageSet/'; ims=[]; boxes=[]
            for sp in ('train','valid'):
                for lf in sorted(glob.glob(dd+sp+'/labels/*.txt')):
                    for l in open(lf):
                        t=l.split()
                        if t[0] in('2','5'): v=np.array(t[1:],float); boxes.append((lf,v))
            sel=rng.choice(len(boxes),min(1800,len(boxes)),replace=False)
            for i in sel:
                lf,v=boxes[i]
                if len(v)==4: x,y_,w,h=v;x0,y0,x1,y1=x-w/2,y_-h/2,x+w/2,y_+h/2
                else: x0,y0,x1,y1=v[0::2].min(),v[1::2].min(),v[0::2].max(),v[1::2].max()
                im=cv2.imread(lf.replace('labels','images').replace('.txt','.jpg'),0); cr=im[max(int(y0*640),0):int(y1*640),max(int(x0*640),0):int(x1*640)]
                if cr.shape[0]>=8 and cr.shape[1]>=8:
                    if cr.shape[1]>cr.shape[0]: cr=cr.T[::-1]
                    ims.append(cr)
        else:
            dd=d+'raptor_infrared_solar_modules/InfraredSolarModules/'; m=json.load(open(dd+'module_metadata.json'))
            keys=[k for k,v in m.items() if v['anomaly_class'] in('Hot-Spot','Hot-Spot-Multi')]; neg=[k for k,v in m.items() if v['anomaly_class']=='No-Anomaly']; neg=list(rng.choice(neg,3000,replace=False))
            ims=[cv2.imread(dd+m[k]['image_filepath'],0) for k in keys+neg]
        return P10.ext_patches(ims,rng)
    for w in ('suas','ts','raptor'):
        Pn,Fn=ext(w); Po=np.load(D10+w+'_patch.npy'); Fo=np.load(D10+w+'_fmed.npy')
        assert Pn.shape==Po.shape, (Pn.shape,Po.shape)
        same=[bool((Pn[:,v]==Po[:,v]).all()) for v in range(4)]
        print(w,Pn.shape,'變體 0/1/2/3 與舊檔逐位相同：',same,' 變體1 不同的 patch 比例 %.3f'%float((Pn[:,1]!=Po[:,1]).any((1,2)).mean()))
        assert same[0] and same[2] and same[3] and np.allclose(Fn[:,[0,2,3]],Fo[:,[0,2,3]])
        np.save(O+w+'_patch.npy',Pn); np.save(O+w+'_fmed.npy',Fn)
        for s in ('_y.npy',):
            if os.path.exists(D10+w+s): link(D10+w+s,O+w+s)
# ------------------------------------------------------------------ hfS
def hf_one(a):
    g0,seed=a; r=np.random.default_rng(seed); vs=[g0]+[P10.roundtrip(P10.stretch(g0,r),p) for p in ('fit','inferno','iron')]
    return np.stack(vs),[float(np.median(v[v>0])) if (v>0).any() else 1. for v in vs]
def run_hf():
    use_new_palette(); t=pd.read_pickle(R+'work/hotspot/v11/hf_table.pkl'); Pg=np.load(D11+'hf_patch.npy',mmap_mode='r'); fold=pd.read_csv(R+'work/hotspot/v11/rext2_folds.csv').set_index('group').fold
    t['fold']=t.group.map(fold); NEG=8000
    for k in (0,1):
        d=t[t.fold==k]; pos=d.index[d.y==1].values; neg=d.index[d.y==0].values; neg=np.random.default_rng(100+k).choice(neg,min(NEG,len(neg)),replace=False)
        idx=np.concatenate([pos,neg]); from multiprocessing import Pool
        with Pool(4) as p: res=p.map(hf_one,[(np.asarray(Pg[i]),int(1000*k+j)) for j,i in enumerate(idx)],chunksize=64)
        Pn=np.stack([a for a,_ in res]); Fn=np.array([b for _,b in res],np.float32); Po=np.load(D11+f'hfS{k}_patch.npy',mmap_mode='r'); Fo=np.load(D11+f'hfS{k}_fmed.npy')
        assert Pn.shape==Po.shape
        same=[bool((Pn[:,v]==np.asarray(Po[:,v])).all()) for v in range(4)]
        print(f'hfS{k}',Pn.shape,'變體 0/1/2/3 與舊檔逐位相同：',same,' 變體1 不同的 patch 比例 %.3f'%float((Pn[:,1]!=np.asarray(Po[:,1])).any((1,2)).mean()))
        assert same[0] and same[2] and same[3] and np.allclose(Fn[:,[0,2,3]],Fo[:,[0,2,3]])
        np.save(OH+f'hfS{k}_patch.npy',Pn); np.save(OH+f'hfS{k}_fmed.npy',Fn)
        for s in ('_y.npy','_w.npy'): link(D11+f'hfS{k}'+s,OH+f'hfS{k}'+s)
    link(D11+'hf_patch.npy',OH+'hf_patch.npy'); link(D11+'hf_fmed.npy',OH+'hf_fmed.npy')
# ------------------------------------------------------------------ test
def run_test():
    tm=pd.read_csv(R+'work/hotspot/cnn2/test_meta.csv'); j=json.load(open(R+'work/geo/test_modules_v2.json'))
    Po=np.load(D10+'test_patch.npy'); Fo=np.load(D10+'test_fmed.npy'); assert len(Po)==len(tm)
    Pn=np.array(Po,copy=True); Fn=Fo.copy(); nchg=0
    for k,g in tm.groupby('key'):
        if not g.ps.iloc[0]: continue
        im=cv2.imread(R+'data/raw/9_30_test_set/'+k); gi=pal22.pseudo_to_gray_v22(im)[0]
        fm=float(np.median(gi[gi>0])) if (gi>0).any() else 1.
        for r,i in zip(g.index,g.idx): Pn[r]=warp(gi,np.array(j[k][i],np.float32)); Fn[r]=fm
    ps=tm.ps.values.astype(bool); assert (Pn[~ps]==Po[~ps]).all() and np.allclose(Fn[~ps],Fo[~ps])
    np.save(O+'test_patch.npy',Pn); np.save(O+'test_fmed.npy',Fn)
    print('test',Pn.shape,'偽色列',int(ps.sum()),'與舊不同的偽色 patch 比例 %.3f'%float((Pn[ps]!=Po[ps]).any((1,2)).mean()),'灰階列逐位相同 True')
    # 順帶檢查：舊色盤用同一程式碼重建偽色 patch，應與舊 test_patch 逐位相同（確認流程沒走樣）
    sub=tm[tm.ps==1].key.unique()[:5]; bad=0; n=0
    for k in sub:
        im=cv2.imread(R+'data/raw/9_30_test_set/'+k); gi=pseudo_to_gray_v2(im)[0]
        for r,i in zip(tm.index[tm.key==k],tm.idx[tm.key==k]): n+=1; bad+=int(not (warp(gi,np.array(j[k][i],np.float32))==Po[r]).all())
    print('檢查：舊色盤重建 5 幀的 patch，與舊 test_patch 不同者',bad,'/',n)
if __name__=='__main__':
    w=sys.argv[1]
    {'train':lambda:run_train(),'verify_train':lambda:run_train(True),'ext':run_ext,'hf':run_hf,'test':run_test}[w]()
