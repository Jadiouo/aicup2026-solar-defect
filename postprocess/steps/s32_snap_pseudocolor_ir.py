# -*- coding: utf-8 -*-
"""sub115s：以 sub113s 為底，只對「偽色 IR」影像的物件用黑色遮罩貼邊（M2 分區貼邊，d=2，T=8，δ=DELTA，四邊形擬合），
再套貼邊保護（貼邊前後 IoU<.90 保留原框）。灰階 IR、EO 完全不動；label、reason、順序、物件數不動。
硬規則：reason 不是 B 句的 hotspot（237 個，其中 12 個在偽色影像）points 不動。
偽色判定：common/ir_normalize.is_color（與測試集還原流程相同，不看檔名）。
δ 的決定（沒有偽色 GT，推論）：四種估計 .43（delta_est 原始）／.44（delta_luma 亮度曲線）／.52（delta_est 扣偵測器偏差）／約 .40（maskfit 預測聯集最吻合的 δ＋偏差），中位數 .435 → 取 0.45。
用法（專案根目錄）：CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python postprocess/steps/s32_snap_pseudocolor_ir.py [--delta 0.45] [--dry]"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, hashlib, argparse, collections, copy, time

import numpy as np, cv2
from postprocess.lib.snap_lib import Img, snap_objs, L, pkey, nonblack_vec
from common.ir_normalize import is_color
from shapely.ops import unary_union

ap = argparse.ArgumentParser(); ap.add_argument('--delta', type=float, default=0.45); ap.add_argument('--tau', type=float, default=0.90)
ap.add_argument('--name', default='sub115s_113sColorIrSnap'); ap.add_argument('--dry', action='store_true')
a = ap.parse_args()
BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
BASE = 'work/chain/sub113s_112uRm32.json'
raw = open(BASE, 'rb').read(); sha_b = hashlib.sha256(raw).hexdigest()[:16]
assert sha_b == 'd2f73e9734eca5dd', sha_b
B = json.loads(raw); kw = dict(ensure_ascii=False, separators=(',', ':'))
assert json.dumps(B, **kw).encode('utf-8') == raw
cfg = dict(method='M2', d=2, fit='refine')
colkeys = [k for k in sorted(B) if L.modality(k) == 'IR' and is_color(cv2.imread('data/' + k))]
assert len(colkeys) == 200, len(colkeys)
out = {k: v for k, v in B.items()}
tags = collections.Counter(); st = collections.Counter(); rec = []
inter_ious = []
t0 = time.time()
U0, U1, V = [], [], []
meas = collections.defaultdict(float)
for n, k in enumerate(colkeys):
    objs = B[k]
    if not objs: continue
    im = Img(k, 8, a.delta)
    new, cnt = snap_objs(im, objs, cfg)
    for t, c in cnt.items(): tags[t] += c
    res = []; cache = {}
    for o0, o1 in zip(objs, new):
        if o0['label'] == 'hotspot' and o0.get('reason') != BS:
            st['nonB_hotspot_protected'] += 1; res.append(o0); continue
        if o0['points'] == o1['points']:
            st['unchanged_by_snap'] += 1; res.append(o0); continue
        pk = json.dumps(o0['points'])
        if pk not in cache:
            P, Q = L.make_polygon(o0['points']), L.make_polygon(o1['points']); u = P.union(Q).area
            cache[pk] = P.intersection(Q).area / u if u > 0 else 0.0
        io = cache[pk]
        rec.append((k, o0['label'], L.make_polygon(o0['points']).area, io))
        if io < a.tau:
            st['guard_reverted'] += 1; res.append(o0); continue
        st['moved'] += 1; res.append(o1)
    assert len(res) == len(objs)
    out[k] = res
    # 無標籤吻合度：預測聯集 vs 非黑區（r122 同法：非黑區 buffer 0.5）
    v = nonblack_vec(im.nb, 0.5)
    for tag, src in (('pre', objs), ('post', res)):
        u = unary_union([L.make_polygon(o['points']).buffer(0) for o in src if o['label'] in ('solar_panel', 'hotspot')])
        inter = u.intersection(v).area
        meas[tag + '_out'] += u.area - inter; meas[tag + '_area'] += u.area; meas[tag + '_unc'] += v.area - inter; meas['v_area'] += v.area / 2
        meas[tag + '_iou_img'] += inter / u.union(v).area
    if (n + 1) % 40 == 0: print(n + 1, round(time.time() - t0), flush=True)
print('snap tags', dict(tags)); print('status', dict(st))
R = np.array([(r[3]) for r in rec]); lab = np.array([r[1] for r in rec]); ar = np.array([r[2] for r in rec])
print('moved-candidate objects (points differ before guard):', len(rec))
for c in ('solar_panel', 'hotspot'):
    m = lab == c
    if m.sum(): print(c, 'n', m.sum(), 'IoU(pre,post) 分位 1/5/25/50/75/95:', np.round(np.percentile(R[m], [1, 5, 25, 50, 75, 95]), 4).tolist(), '<.95', int((R[m] < .95).sum()), '<.90', int((R[m] < .90).sum()), '<.80', int((R[m] < .80).sum()))
bins = [0, 1000, 1500, 2000, 3000, 1e9]
b = np.digitize(ar, bins) - 1
for j in range(len(bins) - 1):
    m = b == j
    if m.sum(): print(f'  面積 {bins[j]}–{bins[j+1]}: n={m.sum()} IoU 中位 {np.median(R[m]):.4f} <.95 {(R[m]<.95).mean():.3f}')
n = len(colkeys)
print('偽色影像（全預測框聯集 vs 非黑區 buffer.5）: 聯集落在非黑區外 前 %.3f%% 後 %.3f%%；非黑區沒被蓋到 前 %.3f%% 後 %.3f%%；逐圖 IoU 平均 前 %.4f 後 %.4f' % (
    100 * meas['pre_out'] / meas['pre_area'], 100 * meas['post_out'] / meas['post_area'], 100 * meas['pre_unc'] / (2 * meas['v_area']), 100 * meas['post_unc'] / (2 * meas['v_area']),
    meas['pre_iou_img'] / n, meas['post_iou_img'] / n))
if a.dry: sys.exit()
data = json.dumps(out, **kw).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]
p = f'work/chain/{a.name}.json'
if os.path.exists(p) and open(p, 'rb').read() != data: raise SystemExit(f'停止：{p} 已存在且內容不同')
open(p, 'wb').write(data)
print('wrote', p, sha, os.path.getsize(p))
json.dump(dict(sha=sha, size=os.path.getsize(p), delta=a.delta, tau=a.tau, status=dict(st), tags=dict(tags), n_color=len(colkeys),
               color_keys=colkeys), open('work/meta/snap_color_gen_meta.json', 'w'), ensure_ascii=False)
