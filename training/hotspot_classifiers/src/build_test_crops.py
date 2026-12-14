"""Crop all test IR polygons of sub03_hs_C (after ir_normalize), same pipeline as build_crops.py.
Run from the package root:  PYTHONPATH=. python training/hotspot_classifiers/src/build_test_crops.py work/hotspot_classifiers/test_crops112.npz
Input work/chain/sub03_hs_C.json is produced by: python final/build_submission.py --to s02 ."""
import json, sys, numpy as np, cv2
from common.ir_normalize import normalize_bgr
S = 112
def crop(im, pts, ext=0.15):
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(pts, np.float32))
    if w > h: w, h, ang = h, w, ang + 90
    w, h = w * (1 + ext), h * (1 + ext)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx; M[1, 2] += h / 2 - cy
    return cv2.warpAffine(im, M, (max(int(round(w)),2), max(int(round(h)),2)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
d = json.load(open('work/chain/sub03_hs_C.json'))
imgs, key, idx, lab, col, area = [], [], [], [], [], []
for k in sorted(x for x in d if x.startswith('test/IR/')):
    bgr = cv2.imread('data/' + k)
    bgr, c = normalize_bgr(bgr)
    g = bgr[..., 0]
    for i, o in enumerate(d[k]):
        if o['label'] not in ('solar_panel', 'hotspot'): continue
        im = crop(g, o['points'])
        imgs.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA if max(im.shape) > S else cv2.INTER_CUBIC))
        key.append(k); idx.append(i); lab.append(o['label']); col.append(c); area.append(im.shape[0]*im.shape[1])
np.savez_compressed(sys.argv[1], imgs=np.stack(imgs), key=np.array(key), idx=np.array(idx), label=np.array(lab), is_color=np.array(col), size=np.array(area))
print(len(imgs), sum(col))
