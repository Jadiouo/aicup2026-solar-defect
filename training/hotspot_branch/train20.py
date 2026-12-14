"""train7.py <tag> <epochs> <fold>... ConvNeXt-T, inputs: stretched patch / (patch - frame median) / (patch - patch median); gray-space photometric aug."""
import sys, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, torchvision
D=os.environ.get('DATA_DIR','/vol/data/'); D2=os.environ.get('DATA2_DIR','/vol/data11/'); OUT=os.environ.get('OUT_DIR','/vol/out/'); os.makedirs(OUT,exist_ok=True)
TAG=sys.argv[1]; EP=int(sys.argv[2]); LR=float(os.environ.get('LR','2e-4')); EXT=int(os.environ.get('EXT','1')); SCALE=50.
dev='cuda'; torch.backends.cudnn.benchmark=True
ARCH=os.environ.get('ARCH','tiny'); RH=int(os.environ.get('RH','128')); RW=RH//2; ST=int(os.environ.get('ST','0')); HFH=int(os.environ.get('HFH','0'))
LD=lambda f: np.load(f,mmap_mode='r')
EXTS=[e for e in os.environ.get('EXTSET','raptor,suas').split(',') if e]
meta=pd.read_csv(D+'train_meta.csv'); n=len(meta); grp=meta.group.values
TP=torch.from_numpy(LD(D+'train_patch.npy')); TF=torch.from_numpy(np.load(D+'train_fmed.npy')); Y=torch.tensor(meta.y.values).float()
def _y(e):
    return np.load(D+e+'_y.npy') if os.path.exists(D+e+'_y.npy') else np.ones(len(np.load(D+e+'_fmed.npy')),int)
if EXTS:
    DD=lambda e: D2 if e.startswith('hfS') else D
    EP_=torch.from_numpy(np.concatenate([np.load(DD(e)+e+'_patch.npy') for e in EXTS])); EF=torch.from_numpy(np.concatenate([np.load(DD(e)+e+'_fmed.npy') for e in EXTS]))
    EY=torch.from_numpy(np.concatenate([(np.load(DD(e)+e+'_y.npy') if os.path.exists(DD(e)+e+'_y.npy') else np.ones(len(np.load(DD(e)+e+'_fmed.npy')),int)) for e in EXTS])).float()
    EW=np.concatenate([(np.load(D2+e+'_w.npy') if e.startswith('hfS') else np.ones(len(np.load(D+e+'_fmed.npy')))) for e in EXTS]).astype(np.float64)
else:
    EP_=torch.zeros(1,4,96,48,dtype=torch.uint8); EF=torch.ones(1,4); EY=torch.zeros(1); EW=np.ones(1)
PRED={k:(torch.from_numpy(LD((D2 if k=='hf' else D)+k+'_patch.npy')),torch.from_numpy(np.load((D2 if k=='hf' else D)+k+'_fmed.npy'))) for k in ('hf','test')}
FOLDS={'G01':['G01'],'G02':['G02'],'G03':['G03'],'G04':['G04'],'G05-08':['G05','G06','G07','G08'],'G09-12':['G09','G10','G11','G12']}
def qnt(p,m,qq):
    flat=p.masked_fill(~m,float('inf')).flatten(1); srt=torch.sort(flat,1).values; cnt=m.flatten(1).sum(1).clamp(min=1)
    return srt.gather(1,((cnt-1).float()*qq).long().unsqueeze(1)).squeeze(1)
def make_input(p,fm,train):
    B=p.shape[0]; m=p>0
    if train:
        g=torch.empty(B,device=dev).uniform_(0.7,1.5); a=torch.empty(B,device=dev).uniform_(0.6,1.2); b=torch.empty(B,device=dev).uniform_(-20,20)
        f=lambda v,sh: (a.view(sh)*255*(v/255).clamp(min=1e-3)**g.view(sh)+b.view(sh)).clamp(1,255)
        p=torch.where(m,f(p,(B,1,1)),torch.zeros_like(p)); fm=f(fm,(B,))
        outs=[]
        for c in p.split(32):
            if np.random.rand()<0.6:
                sc=float(np.random.uniform(0.3,1.0)); h,w=max(int(96*sc),6),max(int(48*sc),3)
                c=Fn.interpolate(Fn.interpolate(c[:,None],size=(h,w),mode='area'),size=(96,48),mode='bilinear',align_corners=False)[:,0]
            outs.append(c)
        p=torch.cat(outs)*m
    lo=qnt(p,m,0.01); hi=qnt(p,m,0.995); med=qnt(p,m,0.5)
    c0=((p-lo[:,None,None])/(hi-lo).clamp(min=3)[:,None,None]).clamp(0,1)
    c1=((p-fm[:,None,None])/SCALE).clamp(-3,3); c2=((p-med[:,None,None])/SCALE).clamp(-3,3)
    x=torch.stack([c0,c1,c2],1)*m[:,None].float()
    if train:
        x=x+0.02*torch.randn_like(x)
        fl=torch.rand(B,device=dev)<0.5; x=torch.where(fl[:,None,None,None],x.flip(3),x)
        fl=torch.rand(B,device=dev)<0.5; x=torch.where(fl[:,None,None,None],x.flip(2),x)
    return Fn.interpolate(x,size=(RH,RW),mode='bilinear',align_corners=False)
def new_model():
    os.environ.setdefault('TORCH_HOME','/vol/torch')
    if ARCH=='tiny': m=torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,stochastic_depth_prob=0.3)
    else: m=torchvision.models.convnext_small(weights=torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1,stochastic_depth_prob=0.4)
    m.classifier[2]=nn.Linear(768,1); return m.to(dev).to(memory_format=torch.channels_last)
@torch.no_grad()
def predict(model,P,Fm):
    model.eval(); out=[]
    for i in range(0,len(P),512):
        x=make_input(P[i:i+512].to(dev).float(),Fm[i:i+512].to(dev),False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=(model(x).float()+model(x.flip(3)).float()+model(x.flip(2)).float())/3
        out.append(z.squeeze(1).cpu())
    return torch.cat(out).numpy()
def train(tr,seed=0,model=None,EP=EP,LR=LR,use_ext=True,freeze=0):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); np.random.seed(seed)
    if model is None: model=new_model()
    for i,blk in enumerate(model.features):
        for p in blk.parameters(): p.requires_grad=(i>=freeze)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.05)
    ne=len(EY) if (EXTS and use_ext) else 0
    typ=np.concatenate([np.ones(len(tr),bool),np.zeros(ne,bool)]); ids=np.concatenate([tr,np.arange(ne)]).astype(int)
    ys=np.where(typ,Y.numpy()[np.where(typ,ids,0)],EY.numpy()[np.where(typ,0,np.minimum(ids,len(EY)-1))])
    BS=128; steps=EP*(len(ids)//BS); sched=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total_steps=steps,pct_start=0.1)
    sw=np.concatenate([np.ones(len(tr)),EW[:ne]]); w=np.where(ys>0,4.0,1.0)*sw; w/=w.sum(); t0=time.time()
    for s in range(steps):
        model.train(); sel=rng.choice(len(ids),BS,p=w); ps=[];fs=[];yy=[]
        for k in sel:
            v=int(rng.integers(0,4)) if rng.random()<0.9 else 0
            if typ[k]: ps.append(TP[ids[k],v]); fs.append(TF[ids[k],v]); yy.append(Y[ids[k]])
            else: ps.append(EP_[ids[k],v]); fs.append(EF[ids[k],v]); yy.append(EY[ids[k]])
        x=make_input(torch.stack(ps).to(dev).float(),torch.stack(fs).to(dev),True).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x).float().squeeze(1)
        loss=Fn.binary_cross_entropy_with_logits(z,torch.stack(yy).to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if s%200==0: print(f'step {s}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s',flush=True)
    return model
import copy
FT_EP=int(os.environ.get('FT_EP','2')); FT_LR=float(os.environ.get('FT_LR','5e-5')); FT_FREEZE=int(os.environ.get('FT_FREEZE','6'))
def save(name,model,te=None,do_pred=True):
    o=dict(te=np.where(te)[0] if te is not None else np.zeros(0,int))
    if do_pred:
        for k,(pp,ff) in PRED.items(): o[k]=predict(model,pp,ff)
    if te is not None and te.any():
        for v in (0,1,2,3): o[f'v{v}']=predict(model,TP[te][:,v],TF[te][:,v])
    np.savez(OUT+f'out_{TAG}_{name}.npz',**o)
def st_train(model,pos,neg,PP,FF,STEPS,seed):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    for i,blk in enumerate(model.features):
        for p in blk.parameters(): p.requires_grad=(i>=FT_FREEZE)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=FT_LR,weight_decay=0.05)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,FT_LR,total_steps=STEPS,pct_start=0.1)
    wt=np.where(Y.numpy()>0,4.0,1.0); wt/=wt.sum()
    for s_ in range(STEPS):
        model.train(); ps=[];fs=[];yy=[]
        for k in rng.choice(len(Y),64,p=wt):   # 官方 train 錨定
            v=int(rng.integers(0,4)) if rng.random()<0.9 else 0; ps.append(TP[k,v]); fs.append(TF[k,v]); yy.append(Y[k])
        for j in range(64):   # 目標域偽標籤：30% 正、70% 負
            if rng.random()<0.3: k=pos[rng.integers(len(pos))]; y_=1.
            else: k=neg[rng.integers(len(neg))]; y_=0.
            ps.append(PP[k]); fs.append(FF[k]); yy.append(torch.tensor(y_))
        x=make_input(torch.stack(ps).to(dev).float(),torch.stack(fs).to(dev),True).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x).float().squeeze(1)
        loss=Fn.binary_cross_entropy_with_logits(z,torch.stack(yy).to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return model

# ---- 以下為本包新增（不改訓練迴圈）：存 fp16 權重、記時間與 GPU 峰值記憶體 ----
import json as _json, hashlib as _hl
def save_weights(model, name, info):
    os.makedirs(OUT + 'weights/', exist_ok=True)
    sd = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in model.state_dict().items()}
    meta = dict(tag=TAG, fold=name, arch=ARCH, seed=int(os.environ.get('SEED', '0')), hf_half=int(os.environ.get('HFH', '0')), dtype='float16',
                input='3 通道（模組 128x64：依第 1／99.5 百分位拉伸、減幀中位數、減模組中位數），RH=128', ft_ep=FT_EP, ft_lr=FT_LR, ft_freeze=FT_FREEZE, pre_ep=EP, lr=LR, torch=str(torch.__version__), **info)
    p = OUT + f'weights/{TAG}_{name}.pt'; torch.save(dict(state_dict=sd, meta=meta), p)
    info['sha256'] = _hl.sha256(open(p, 'rb').read()).hexdigest(); info['bytes'] = os.path.getsize(p)
    _json.dump(info, open(OUT + f'weights/{TAG}_{name}.json', 'w'), indent=1)

if __name__=='__main__':
    seed=int(os.environ.get('SEED','0'))
    T0 = time.time(); torch.cuda.reset_peak_memory_stats()  # 新增：計時與 GPU 峰值記憶體
    # 階段 1：只用外部資料預訓練（tr 為空）
    pre=train(np.zeros(0,int),seed,use_ext=True); T_pre_train = time.time() - T0; save('pre',pre); T_pre = time.time() - T0
    st=copy.deepcopy(pre.state_dict()); del pre
    # 階段 2：每個折（含 full）從預訓練權重出發，只用官方 train 微調（FT_EP epoch、FT_LR、凍結 features[:FT_FREEZE]）
    for nm in sys.argv[3:]:
        if nm=='full': tr=np.arange(n); te=np.zeros(n,bool)
        else: te=np.isin(grp,FOLDS[nm]); tr=np.where(~te)[0]
        m=new_model(); m.load_state_dict(st)
        T1 = time.time(); m=train(tr,seed+1,model=m,EP=FT_EP,LR=FT_LR,use_ext=False,freeze=FT_FREEZE); T_ft = time.time() - T1
        save(nm,m,te if nm!='full' else None,do_pred=(nm=='full'))
        if nm == 'full':   # 新增：存 fp16 權重與實測資訊
            save_weights(m, nm, dict(sec_pretrain_train=round(T_pre_train, 1), sec_pretrain_with_predict=round(T_pre, 1), sec_finetune=round(T_ft, 1), sec_total=round(time.time() - T0, 1),
                                     gpu=torch.cuda.get_device_name(0), peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2)))

        if ST and nm=='full':
            A=np.load(os.environ.get('AUX','aux20.npz')); sd=copy.deepcopy(m.state_dict()); H=float(os.environ.get('ST_POS','0.02')); STEPS=int(os.environ.get('ST_STEPS','200'))
            from scipy.stats import rankdata
            for tgt in ('hf','test'):
                if tgt=='hf': idx=A[f'hf_idx{1-HFH}']; base=A[f'hf_base{1-HFH}']
                else: idx=A['te_idx']; base=A['te_base']
                PP,FF=PRED[tgt]
                mm=new_model(); mm.load_state_dict(sd); z=predict(mm,PP[idx],FF[idx])
                sc=rankdata(z)/len(z)+0.5*base; order=np.argsort(-sc); npos=int(H*len(idx)); pos=idx[order[:npos]]
                negpool=idx[order[int(0.4*len(idx)):]]
                print(tgt,'pseudo pos',len(pos),'negpool',len(negpool),flush=True)
                mm=st_train(mm,pos,negpool,PP,FF,STEPS,seed+7)
                np.savez(OUT+f'out_{TAG}_st_{tgt}.npz',**{tgt:predict(mm,PP,FF)}); del mm
