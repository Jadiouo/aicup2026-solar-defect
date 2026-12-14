"""HF 圖的模組分割：偵測器框聯集 = 板面區；板面內以 black-hat 找暗線，線之間的連通塊 = 模組（minAreaRect 四邊形）。"""
import sys, json, cv2, numpy as np
sys.path.insert(0,'.')
from common import pseudo_to_gray_v2
def segment(im, dets, conf=0.35, bh=12, amin=500, amax=6000, fill=0.7):
    g,_,_=pseudo_to_gray_v2(im); gf=g.astype(np.float32); gs=cv2.GaussianBlur(gf,(0,0),0.8)
    keep=np.zeros(g.shape,np.uint8)
    for d in dets:
        if d['c']>=conf: x0,y0,x1,y1=[int(round(v)) for v in d['b']]; keep[max(y0,0):y1,max(x0,0):x1]=1
    keep=cv2.morphologyEx(keep,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)); bhat=cv2.morphologyEx(gs,cv2.MORPH_BLACKHAT,k)
    line=(bhat>bh).astype(np.uint8); line=cv2.dilate(line,np.ones((2,2),np.uint8))
    free=((keep>0)&(line==0)).astype(np.uint8); free=cv2.erode(free,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(free,connectivity=4); polys=[]
    for i in range(1,n):
        a=st[i,4]
        if a<amin*0.6 or a>amax*1.5: continue
        m=(lab==i).astype(np.uint8); cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); c=max(cs,key=cv2.contourArea)
        (cx,cy),(w,h),ang=cv2.minAreaRect(c); box=cv2.boxPoints(((cx,cy),(w*1.12+2,h*1.12+2),ang))  # 補回侵蝕/暗線
        if min(w,h)<12 or a/max(w*h,1)<fill: continue
        polys.append(box.astype(np.float32))
    return polys, g
if __name__=='__main__':
    D='data/external/hf_manishsahu_dji_thermal_subset/embedded/'; det=json.load(open('hf_det_pred.json'))
    ks=['Day1_Plot_16.4_RJPG_DJI_0201_R','Day5_Plot_16.23_RJPG_DJI_0353_R','Day4_Plot_16.15_RJPG_DJI_0833_R']; t=[]
    for k in ks:
        im=cv2.imread(D+k+'.png'); ps,_=segment(im,det[k])
        for p in ps: cv2.polylines(im,[p.astype(np.int32)],True,(0,255,0),1)
        t.append(im); print(k,len(ps))
    cv2.imwrite('work/hotspot2/seg3.jpg',np.hstack(t))
