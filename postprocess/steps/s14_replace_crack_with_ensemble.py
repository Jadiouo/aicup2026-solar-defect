"""sub85: sub84b_i 的 crack 物件整批換成 54 個新的 crack 物件（由 detection/geometry/ 與 crack 偵測器產生，
見 work/intermediate/crack54.json）。純規則，沒有看測試影像。
- 原本的 crack 若與新 crack 沒有 IoU>=.5 的對應 -> 退回 solar_panel
- 與新 crack 的 IoU>=.3 的 solar_panel -> 刪除
其餘物件不動。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,os,sys,hashlib
import numpy as np,cv2
HC=json.load(open('work/intermediate/crack54.json'))
def iou(p,q):
    p=np.array(p,dtype=np.float32);q=np.array(q,dtype=np.float32)
    x0,y0=np.minimum(p.min(0),q.min(0))-2;x1,y1=np.maximum(p.max(0),q.max(0))+2
    s=2;W,H=int((x1-x0)*s)+1,int((y1-y0)*s)+1
    if W*H>4e7:return 0.
    a=np.zeros((H,W),np.uint8);b=a.copy()
    cv2.fillPoly(a,[((p-[x0,y0])*s).astype(np.int32)],1);cv2.fillPoly(b,[((q-[x0,y0])*s).astype(np.int32)],1)
    u=(a|b).sum();return (a&b).sum()/u if u else 0.
def build(base,out):
    A=json.load(open(base));st=dict(replaced=0,to_panel=0,new=0,panels_removed=0)
    for k in A:
        new=HC.get(k,[]);objs=[]
        for o in A[k]:
            if o['label']=='crack':
                if any(iou(o['points'],n['points'])>=.5 for n in new): st['replaced']+=1;continue
                objs.append({'label':'solar_panel','points':o['points']});st['to_panel']+=1
            elif o['label']=='solar_panel' and any(iou(o['points'],n['points'])>=.3 for n in new):
                st['panels_removed']+=1
            else: objs.append(o)
        A[k]=objs+new
    json.dump(A,open(out,'w'),ensure_ascii=False)
    print(st,hashlib.sha256(open(out,'rb').read()).hexdigest()[:16])
build('work/chain/sub84b_i_grayAdd300.json','work/chain/sub85_i_hakCrack.json')
