import cv2, numpy as np, json, glob, os
from scipy.spatial import cKDTree
R='./'
TR=R+'data/raw/9_16_train_set/train/IR/'
TE=R+'data/raw/9_30_test_set/test/IR/image/'
CMAPS={n:getattr(cv2,'COLORMAP_'+n) for n in ['INFERNO','JET','TURBO','MAGMA','PLASMA','HOT','VIRIDIS','BONE','HSV','RAINBOW','PARULA','CIVIDIS','TWILIGHT']}
def lut(name):
    g=np.arange(256,dtype=np.uint8).reshape(256,1)
    return cv2.applyColorMap(g,CMAPS[name]).reshape(256,3)  # BGR
_trees={}
def pseudo_to_gray(bgr, name='INFERNO', mask=None):
    """nearest-neighbour inverse of colormap LUT. returns uint8 index map (0 outside mask) and recolored image."""
    if name not in _trees: _trees[name]=cKDTree(lut(name).astype(np.float32))
    h,w=bgr.shape[:2]
    if mask is None: mask=bgr.max(2)>10
    px=bgr[mask].astype(np.float32)
    # unique colors for speed
    u,inv=np.unique(px.astype(np.uint8),axis=0,return_inverse=True)
    d,idx=_trees[name].query(u.astype(np.float32))
    g=np.zeros((h,w),np.uint8); g[mask]=idx[inv.ravel()].astype(np.uint8)
    rec=np.zeros_like(bgr); rec[mask]=lut(name)[g[mask]]
    return g,rec,mask
def is_pseudo(bgr):
    m=bgr.max(2)>10
    if m.sum()==0: return False
    p=bgr[m].astype(int)
    return (abs(p[:,2]-p[:,1])+abs(p[:,1]-p[:,0])).mean()>20
def load_shapes(fid):
    j=json.load(open(TR+'label/%s.json'%fid))
    return [(s['label'],np.array(s['points'],np.float32),s.get('reason')) for s in j['shapes']]

# ---- v2: fitted real palette (step6_palette.py) ----
PAL_FIT=None
def lut_fit():
    global PAL_FIT
    if PAL_FIT is None: PAL_FIT=np.load(R+'work/hotspot/palette_fit.npy')  # 256x3 float BGR, arc-length parametrised
    return PAL_FIT
_tree_fit=None
def pseudo_to_gray_v2(bgr, mask=None):
    """nearest-neighbour inverse on the palette fitted from the 200 test pseudo-colour images (arc-length index 0-255).
    returns (index map uint8, recolored image, mask). Mean recolor error ~8.9 on test (INFERNO: 21.9)."""
    global _tree_fit
    if _tree_fit is None: _tree_fit=cKDTree(lut_fit())
    if mask is None: mask=bgr.max(2)>10
    g=np.zeros(bgr.shape[:2],np.uint8); rec=np.zeros_like(bgr)
    idx=_tree_fit.query(bgr[mask].astype(np.float32),workers=4)[1]
    g[mask]=idx.astype(np.uint8); rec[mask]=np.clip(lut_fit()[idx],0,255).astype(np.uint8)
    return g,rec,mask
def gray_to_pseudo_v2(gray, quality=95):
    """simulate test pseudo-colour: colour with fitted palette, JPEG, return BGR"""
    m=gray>0; col=np.zeros((*gray.shape,3),np.uint8); col[m]=np.clip(lut_fit()[gray[m]],0,255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg',col,[cv2.IMWRITE_JPEG_QUALITY,quality])[1],1), m
