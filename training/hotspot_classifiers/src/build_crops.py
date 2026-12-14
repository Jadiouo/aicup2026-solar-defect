"""Build 112x112 gray crop pack for all three datasets (CPU, light). Usage: python build_crops.py <repo_root> <out.npz>"""
import json, sys, glob, os, random
import numpy as np, cv2, csv
root, out = sys.argv[1], sys.argv[2]
S = 112
random.seed(0)
imgs, ds, cls, grp, fold = [], [], [], [], []

def add(im, d, c, g=-1, f=-1):
    imgs.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA if max(im.shape) > S else cv2.INTER_CUBIC))
    ds.append(d); cls.append(c); grp.append(g); fold.append(f)

# Raptor
rd = f'{root}/data/external/raptor_infrared/extracted/InfraredSolarModules'
m = json.load(open(f'{rd}/module_metadata.json'))
for k, v in sorted(m.items(), key=lambda kv: int(kv[0])):
    im = cv2.imread(f'{rd}/{v["image_filepath"]}', cv2.IMREAD_GRAYSCALE)
    add(im, 'raptor', v['anomaly_class'])
# sUAS
names = {1:'Cell',2:'Multi-Cell',3:'OC-Substring',4:'Open-Circuit',5:'OC-Multi-Sub',6:'SC-Substring',7:'Short-Circuit',8:'Normal'}
sd = f'{root}/data/external/suas_pv_fault/extracted/PV_Fault_Classification_Dataset'
for k, n in names.items():
    for f in sorted(glob.glob(f'{sd}/{k}/*.jpg')):
        add(cv2.imread(f, cv2.IMREAD_GRAYSCALE), 'suas', n)
# competition train IR
folds = {r['stem']: (int(r['group_id']), int(r['fold'])) for r in csv.DictReader(open(f'{root}/data/splits/folds.csv'))}
def crop(im, pts, ext=0.15):
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(pts, np.float32))
    if w > h: w, h, ang = h, w, ang + 90   # long side vertical
    w, h = w * (1 + ext), h * (1 + ext)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx; M[1, 2] += h / 2 - cy
    return cv2.warpAffine(im, M, (max(int(round(w)),2), max(int(round(h)),2)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
panels, hots = [], []
for jf in sorted(glob.glob(f'{root}/data/train/IR/label/*.json')):
    stem = os.path.basename(jf)[:-5]
    im = cv2.imread(f'{root}/data/train/IR/image/{stem}.jpg', cv2.IMREAD_GRAYSCALE)
    g, fo = folds[stem]
    for s in json.load(open(jf))['shapes']:
        if s['label'] not in ('solar_panel', 'hotspot'): continue
        (hots if s['label'] == 'hotspot' else panels).append((im, s['points'], s['label'], g, fo))
random.shuffle(panels); panels = panels[:5000]
for im, pts, lab, g, fo in hots + panels:
    add(crop(im, pts), 'comp', lab, g, fo)
np.savez_compressed(out, imgs=np.stack(imgs), ds=np.array(ds), cls=np.array(cls), grp=np.array(grp), fold=np.array(fold))
import collections
print(len(imgs), collections.Counter(zip(ds, cls)))
