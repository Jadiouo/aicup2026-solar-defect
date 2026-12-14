"""v10 訓練資料：train GT 模組（v7 子抽樣的同一批）× 4 個變體（灰階、擬合色盤+隨機拉伸、INFERNO、類 ironbow）+ sUAS + ThermoSolar + Raptor。
所有偽色變體都用「test 管線」轉回灰階：pseudo_to_gray_v2（擬合色盤最近鄰）。輸出 96x48 uint8 patch + 幀中位數。
用法: python prep10.py train|suas|ts   （輸出 data10/）"""
import sys, os, glob, json
sys.path.insert(0,'.')
from common import *
import pandas as pd
from multiprocessing import Pool
O=R+'work/hotspot/v10/data10/'; os.makedirs(O,exist_ok=True)
H,W=96,48
def warp(g,poly,margin=0.08):
    rect=cv2.minAreaRect(poly.astype(np.float32)); box=cv2.boxPoints(rect)
    e1=np.linalg.norm(box[1]-box[0]); e2=np.linalg.norm(box[2]-box[1])
    src=np.array([box[0],box[1],box[2],box[3]] if e1>=e2 else [box[1],box[2],box[3],box[0]],np.float32)
    c=src.mean(0); src=c+(src-c)*(1+2*margin)
    dst=np.array([[0,0],[0,H-1],[W-1,H-1],[W-1,0]],np.float32)
    return cv2.warpPerspective(g,cv2.getPerspectiveTransform(src,dst),(W,H),flags=cv2.INTER_LINEAR)
def iron_lut():
    a=np.array([[0,0,0],[40,0,90],[190,30,60],[250,140,20],[255,225,60],[255,255,255]],np.float32)  # RGB
    xs=np.linspace(0,255,len(a)); l=np.stack([np.interp(np.arange(256),xs,a[:,c]) for c in range(3)],1)
    return l[:,::-1].astype(np.uint8)  # BGR
LUTS={'fit':None,'inferno':lut('INFERNO'),'iron':iron_lut()}
def stretch(g,rng):
    a=rng.uniform(0.45,1); b=rng.uniform(0,255*(1-a)); o=g.astype(np.float32)
    return np.where(g>0,np.clip(a*o+b,1,255),0).astype(np.uint8)
def roundtrip(g,pal):
    m=g>0
    if pal=='fit': col,_=gray_to_pseudo_v2(g)
    else:
        col=np.zeros((*g.shape,3),np.uint8); col[m]=LUTS[pal][g[m]]
        col=cv2.imdecode(cv2.imencode('.jpg',col,[cv2.IMWRITE_JPEG_QUALITY,95])[1],1)
    if pal=='fit': return pseudo_to_gray_v2(col,mask=m)[0]
    return np.where(m,np.maximum(cv2.cvtColor(col,cv2.COLOR_BGR2GRAY),1),0).astype(np.uint8)  # inferno/iron 用 BT.601 轉回灰階
def variants(g,rng):
    return [g]+[roundtrip(stretch(g,rng),p) for p in ('fit','inferno','iron')]
def train_frame(a):
    fid,rows=a; rng=np.random.default_rng(abs(hash(fid))%2**31)
    g=cv2.imread(TR+'image/%s.jpg'%fid)[:,:,0].copy()
    sh=[s for s in load_shapes(fid) if s[0] in('solar_panel','hotspot') and (s[1].max(0)-s[1].min(0)).min()>=4]
    vs=variants(g,rng); P=[];F=[]
    for i in rows:
        P.append(np.stack([warp(v,sh[i][1]) for v in vs])); F.append([float(np.median(v[v>0])) if (v>0).any() else 1. for v in vs])
    return P,F
def ext_patches(imgs,rng):
    P=[];F=[]
    for g in imgs:
        g=np.maximum(g,1); vs=variants(g,rng) if False else [g]+[roundtrip(stretch(g,rng),p) for p in ('fit','inferno','iron')]
        P.append(np.stack([cv2.resize(v,(W,H),interpolation=cv2.INTER_AREA if v.shape[0]>H else cv2.INTER_LINEAR) for v in vs])); F.append([float(np.median(v)) for v in vs])
    return np.stack(P),np.array(F,np.float32)
if __name__=='__main__':
    which=sys.argv[1]; rng=np.random.default_rng(10)
    if which=='train':
        m=pd.read_csv(R+'work/hotspot/v7/data/train_meta.csv'); by={}
        for r,(f,i) in enumerate(zip(m.frame,m.idx)): by.setdefault(f,[]).append((r,i))
        args=[(f,[i for _,i in v]) for f,v in by.items()]
        with Pool(4) as p: res=p.map(train_frame,args,chunksize=8)
        P=np.zeros((len(m),4,H,W),np.uint8); F=np.zeros((len(m),4),np.float32)
        for (f,v),(pp,ff) in zip(by.items(),res):
            for (r,_),a,b in zip(v,pp,ff): P[r]=a; F[r]=b
        np.save(O+'train_patch.npy',P); np.save(O+'train_fmed.npy',F); m.to_csv(O+'train_meta.csv',index=False); print('train',P.shape)
    elif which=='suas':
        d=R+'data/ext/suas_pv_fault_cls/PV_Fault_Classification_Dataset/'; ims=[];y=[]
        pos=sorted(glob.glob(d+'1/*.jpg')+glob.glob(d+'2/*.jpg')); neg=sorted(glob.glob(d+'8/*.jpg')); neg=list(rng.choice(neg,min(1500,len(neg)),replace=False))
        for f in pos+neg: ims.append(cv2.imread(f,0)); y.append(int(f in pos))
        P,F=ext_patches(ims,rng); np.save(O+'suas_patch.npy',P); np.save(O+'suas_fmed.npy',F); np.save(O+'suas_y.npy',np.array(y)); print('suas',P.shape,sum(y))
    elif which=='ts':
        d=R+'data/ext/thermosolar/ImageSet/'; ims=[]; boxes=[]
        for sp in ('train','valid'):
            for lf in sorted(glob.glob(d+sp+'/labels/*.txt')):
                for l in open(lf):
                    t=l.split(); 
                    if t[0] in('2','5'): v=np.array(t[1:],float); boxes.append((lf,v))
        sel=rng.choice(len(boxes),min(1800,len(boxes)),replace=False); cache={}
        for i in sel:
            lf,v=boxes[i]
            if len(v)==4: x,y_,w,h=v;x0,y0,x1,y1=x-w/2,y_-h/2,x+w/2,y_+h/2
            else: x0,y0,x1,y1=v[0::2].min(),v[1::2].min(),v[0::2].max(),v[1::2].max()
            im=cv2.imread(lf.replace('labels','images').replace('.txt','.jpg'),0)
            cr=im[max(int(y0*640),0):int(y1*640),max(int(x0*640),0):int(x1*640)]
            if cr.shape[0]>=8 and cr.shape[1]>=8:
                if cr.shape[1]>cr.shape[0]: cr=cr.T[::-1]  # 長邊直立
                ims.append(cr)
        P,F=ext_patches(ims,rng); np.save(O+'ts_patch.npy',P); np.save(O+'ts_fmed.npy',F); print('ts',P.shape)
    elif which=='raptor':
        d=R+'data/ext/raptor_infrared_solar_modules/InfraredSolarModules/'
        m=json.load(open(d+'module_metadata.json'))
        keys=[k for k,v in m.items() if v['anomaly_class'] in('Hot-Spot','Hot-Spot-Multi')]
        neg=[k for k,v in m.items() if v['anomaly_class']=='No-Anomaly']; neg=list(rng.choice(neg,3000,replace=False))
        ims=[cv2.imread(d+m[k]['image_filepath'],0) for k in keys+neg]
        P,F=ext_patches(ims,rng); np.save(O+'raptor_patch.npy',P); np.save(O+'raptor_fmed.npy',F); np.save(O+'raptor_y.npy',np.array([1]*len(keys)+[0]*len(neg))); print('raptor',P.shape,len(keys))
