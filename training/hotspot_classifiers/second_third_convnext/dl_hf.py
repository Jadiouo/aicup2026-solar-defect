"""下載 Plot_17/18 的 labelme json（內嵌影像），解出 PNG + boxes，json 不留。用 HTTP range，不整包下載。
輸入 hf_lists.json（環境變數 HF_LISTS，預設 work/hotspot_classifiers/hf_lists.json）：{"Plot_17": [[zip 內檔名, ...], ...], ...}，
每筆第一欄是 zip 內的檔名（程式只用 .json 結尾的），可用 rzip.open_zip 開遠端 zip 後以 ZipFile.infolist() 列出。
輸出 data/external/hf_manishsahu_dji_thermal_subset/embedded2/<Day_Plot_檔名>.png 與 boxes.json。HTTP range 讀 zip 的小工具見同資料夾 rzip.py。"""
import sys,json,os,base64,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rzip import *
R=os.environ.get('HSC_ROOT','./'); U='https://huggingface.co/datasets/Manishsahu53/Solar-Panel-Thermal-Drone-UAV-Images/resolve/main/%s.zip'
OUT=R+'data/external/hf_manishsahu_dji_thermal_subset/embedded2/'; os.makedirs(OUT,exist_ok=True)
L=json.load(open(os.environ.get('HF_LISTS',R+'work/hotspot_classifiers/hf_lists.json'))); tot=[0]
def work(args):
    plot,names=args; f,z=open_zip(U%plot); res={}
    for n in names:
        key=None
        try:
            j=json.loads(z.read(n)); im=cv2.imdecode(np.frombuffer(base64.b64decode(j['imageData']),np.uint8),1)
            parts=n.split('/'); day=[p for p in parts if p.startswith('Day')][0]; pl=[p for p in parts if p.startswith('Plot_') and '.' in p][0]
            key=f"{day}_{pl}_{parts[-1][:-5]}"
            cv2.imwrite(OUT+key+'.png',im)
            bx=[[float(min(a[0] for a in s['points'])),float(min(a[1] for a in s['points'])),float(max(a[0] for a in s['points'])),float(max(a[1] for a in s['points']))] for s in j['shapes']]
            res[key]=dict(boxes=bx,shape=list(im.shape[:2]),labels=sorted({s['label'] for s in j['shapes']}),src=plot)
        except Exception as e: print('ERR',n,e,flush=True)
    return res,f.nbytes
jobs=[]
for plot,il in L.items():
    js=[n for n,_,_ in il if n.lower().endswith('.json')]
    for i in range(0,len(js),12): jobs.append((plot,js[i:i+12]))
meta={};nb=0
with ThreadPoolExecutor(8) as ex:
    for r,b in ex.map(work,jobs): meta.update(r); nb+=b; print(len(meta),f'{nb/1e6:.0f}MB',flush=True)
json.dump(meta,open(OUT+'boxes.json','w'))
print('done',len(meta),sum(len(v['boxes']) for v in meta.values()),'bytes',nb)
