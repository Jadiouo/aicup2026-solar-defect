# -*- coding: utf-8 -*-
"""r139（11/30）：sub117g＝sub115s ＋ 灰階 IR（非密集 432 張 α=.5、密集 64 張 α=.25；方法同 sub116a／c：δ=.31、兩道保護、邊界規則）。
sub117gc＝sub117g ＋ 偽色 IR α=.85（方法同 r136 make_sub115_blend：原框＝sub113s 的偽色框，貼邊目標＝同一支 snap（δ=.45）的整步框＝sub115s 的框，h／q 邊界規則，
第一道保護＝整步貼邊前後 IoU<.90 保留原框（sub115s 的 4 個）；第二道保護＝內插後對原框 IoU<.90 保留 sub115s 的框）。
另用同一支程式以 α=.5、.25 重產偽色，與 sub115h／sub115q 的偽色物件逐位元比對（差異列表寫進 work/meta/color_xcheck.json）。
硬規則：reason 非 B 句的 hotspot 不動。用法：env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python postprocess/steps/s33_snap_gray_ir_and_blend.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, hashlib, collections, time

from postprocess.lib.blend_lib import *
from postprocess.lib.snap_lib import Img, snap_objs
from common.ir_normalize import is_color
import cv2, pandas as pd

BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
W, H, TAU = 640.0, 512.0, 0.90
cfg = dict(method='M2', d=2, fit='refine'); kw = dict(ensure_ascii=False, separators=(',', ':'))
def load(p, sha):
    raw = open(p, 'rb').read(); assert hashlib.sha256(raw).hexdigest()[:16] == sha, (p, hashlib.sha256(raw).hexdigest()[:16]); return json.loads(raw)
B113 = load('work/chain/sub113s_112uRm32.json', 'd2f73e9734eca5dd'); S115 = load('work/chain/sub115s_113sColorIrSnap.json', '536d357b915f0be6')
G = pd.read_csv('assets/derived/ir_groups.csv'); dense = {k for k, d in zip(G.image_key, G.dense_gray) if d == 1}
irk = [k for k in sorted(S115) if L.modality(k) == 'IR']
colkeys = [k for k in irk if is_color(cv2.imread('data/' + k))]; grays = [k for k in irk if k not in set(colkeys)]
assert len(colkeys) == 200 and len(grays) == 496 and len(dense) == 64 and dense <= set(grays)

def iou(P, Q):
    u = P.union(Q).area; return P.intersection(Q).area / u if u > 0 else 0.0

def move(objs0, new, base_state, al, delta_tag, st, glist, k, keep_on_second):
    """objs0：原框（sub113s）；new：snap 整步輸出；base_state：底檔該影像的物件（sub115s）；keep_on_second：第二道保護時保留的框來源 'orig'|'base'。"""
    res = []; cache = {}
    for i, (o0, o1, ob) in enumerate(zip(objs0, new, base_state)):
        if o0['label'] == 'crack': res.append(ob); continue
        if o0['label'] == 'hotspot' and o0.get('reason') != BS: st['nonB_protected'] += 1; assert ob == o0; res.append(ob); continue
        if o0['points'] == o1['points']: st['unchanged_by_snap'] += 1; res.append(ob); continue
        pk = json.dumps(o0['points'])
        if pk not in cache:
            P, Q = L.make_polygon(o0['points']), L.make_polygon(o1['points']); io = iou(P, Q)
            nb = None if io < TAU else blend(o0['points'], o1['points'], al, W, H, edge=True, st=st)
            io2 = iou(P, L.make_polygon(nb)) if nb is not None else None
            cache[pk] = (io, nb, io2)
        io, nb, io2 = cache[pk]
        if io < TAU: st['guard_reverted'] += 1; res.append(ob); continue
        if nb is None: st['blend_fallback'] += 1; res.append(ob); continue
        if io2 < TAU: st['second_guard'] += 1; glist.append((k, i, o0['label'], round(io2, 4))); res.append(ob); continue
        st['moved'] += 1; st['moved_' + o0['label']] += 1; res.append(dict(o0, points=nb))
    return res

t0 = time.time(); out_g = dict(S115); stg = collections.Counter(); glist_g = []; ioumin = {}
imin_g = 1.0
for ii, k in enumerate(grays):
    al = 0.25 if k in dense else 0.5
    im = Img(k, 8, 0.31); new, _ = snap_objs(im, B113[k], cfg)
    st = collections.Counter(); gl = []
    out_g[k] = move(B113[k], new, S115[k], al, 'gray', st, gl, k, 'orig')
    stg['dense_' + str(k in dense)] += 0; 
    for kk, v in st.items(): stg[('dense' if k in dense else 'nondense') + '_' + kk] += v
    glist_g += [('dense' if k in dense else 'nondense',) + x for x in gl]
    for o0, o1 in zip(B113[k], out_g[k]):
        if o0['points'] != o1['points']: imin_g = min(imin_g, iou(L.make_polygon(o0['points']), L.make_polygon(o1['points'])))
print('gray done', round(time.time() - t0), dict(stg), 'second_guard list', glist_g, 'min IoU(orig,new)', round(imin_g, 4), flush=True)

# 偽色
res_c = {al: {} for al in (0.85, 0.5, 0.25)}; stc = {al: collections.Counter() for al in res_c}; glc = {al: [] for al in res_c}; imin_c = {al: 1.0 for al in res_c}; raw_full = {}
for k in colkeys:
    im = Img(k, 8, 0.45); new, _ = snap_objs(im, B113[k], cfg); raw_full[k] = [o['points'] for o in new]
    for al in res_c:
        res_c[al][k] = move(B113[k], new, S115[k], al, 'color', stc[al], glc[al], k, 'base')
        for o0, o1 in zip(B113[k], res_c[al][k]):
            if o0['points'] != o1['points']: imin_c[al] = min(imin_c[al], iou(L.make_polygon(o0['points']), L.make_polygon(o1['points'])))
print('color done', round(time.time() - t0), {a: dict(v) for a, v in stc.items()}, flush=True)
json.dump(raw_full, open('work/meta/fullstep_color_raw.json', 'w'), ensure_ascii=False)

xc = {}  # 原版在這裡與另外兩個旁系提交檔逐位元比對；交付包不含旁系檔，略過

def write(name, D):
    data = json.dumps(D, **kw).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]; p = f'work/chain/{name}.json'
    if os.path.exists(p) and open(p, 'rb').read() != data: raise SystemExit(f'停止：{p} 已存在且內容不同')
    open(p, 'wb').write(data); print(name, sha, os.path.getsize(p)); return sha, os.path.getsize(p)
sha_g, size_g = write('sub117g_115sGrayHalfDenseQ', out_g)
out_gc = dict(out_g)
for k in colkeys: out_gc[k] = res_c[0.85][k]
sha_gc, size_gc = write('sub117gc_117gColor85', out_gc)
json.dump(dict(g=dict(sha=sha_g, size=size_g, status=dict(stg), second_guard=glist_g, min_iou=imin_g),
               gc=dict(sha=sha_gc, size=size_gc, status=dict(stc[0.85]), second_guard=glc[0.85], min_iou=imin_c[0.85]),
               color_alpha_runs={str(a): dict(status=dict(stc[a]), second_guard=glc[a], min_iou=imin_c[a]) for a in res_c}, xcheck=xc),
          open('work/meta/gen_meta.json', 'w'), ensure_ascii=False)
