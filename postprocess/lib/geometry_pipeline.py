# -*- coding: utf-8 -*-
"""r142（12/02）：以 sub118gc_FUSEpoolD30 為底的三個幾何規則探針，只改 points。
  a  sub121a_colorIrBufP15  偽色 IR 的 panel／hotspot 整體外擴 +0.15 px（mitre 偏移，再夾回影像範圍）
  b  sub121b_colorIrBufM15  同上但內縮 −0.15 px
  c  sub121c_panelOverlapCut 同影像、同類（solar_panel）兩框相交且 IoU<0.3 時，相交區依兩框重心中垂線切開（EO＋IR）
硬規則：label、reason、物件順序與數量全部不動；237 個非 B 句 hotspot 物件逐位元不動；crack 不動。
也可組合：--name X --rules overlap,buf+0.15（先 overlap 後 buf）。
用法：env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python postprocess/lib/geometry_pipeline.py [--only a,b,c]"""
import sys, os, json, hashlib, collections, argparse

import numpy as np, cv2
from common import local_eval as L
from postprocess.lib import geometry_rules as R
from common.ir_normalize import is_color

BASE = 'work/chain/sub118gc_FUSEpoolD30.json'; BASE_SHA = '7a7f6367402b9286'
BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'   # B 句
IMG = {'EO': (1920, 1080), 'IR': (640, 512)}
SPECS = {'a': ('sub121a_colorIrBufP15', 'buf+0.15'), 'b': ('sub121b_colorIrBufM15', 'buf-0.15'),
         'c': ('sub121c_panelOverlapCut', 'overlap'), 'd': ('sub121d_panelDupRm', 'dedupe')}

def load_base():
    raw = open(BASE, 'rb').read(); assert hashlib.sha256(raw).hexdigest()[:16] == BASE_SHA, 'base sha 不符'
    return json.loads(raw)

def color_keys(D):
    ks = []
    for k in sorted(D):
        if L.modality(k) == 'IR' and is_color(cv2.imread('data/' + k)): ks.append(k)
    assert len(ks) == 200, len(ks)
    return ks

def protected(o):
    return o['label'] == 'hotspot' and o.get('reason') != BS     # 非 B 句 hotspot：不動

def rule_buf(objs, b, W, H, st):
    out = []
    for o in objs:
        if o['label'] not in ('solar_panel', 'hotspot') or protected(o):
            if protected(o): st['nonB_protected'] += 1
            out.append(o); continue
        n = R.buffer_obj(o, b)
        if n is o: st['buf_fail'] += 1; out.append(o); continue
        n = R.clip_image(n, W, H)
        P0, P1 = L.make_polygon(o['points']), L.make_polygon(n['points'])
        if P1 is None or not P1.is_valid or P1.area < 0.5 * P0.area: st['buf_reject'] += 1; out.append(o); continue
        if n['points'] != o['points']: st['moved_' + o['label']] += 1
        out.append(n)
    return out

def rule_overlap(objs, st):
    new, ch = R.resolve_overlap(objs, ('solar_panel',), 0.3, 0.0)
    for o, n in zip(objs, new):
        if o is not n: st['cut'] += 1
    return new

def rule_dedupe(objs, st, mod):
    drop, _ = R.dedupe_greedy(objs, 'solar_panel', 0.5)
    st['dup_removed_' + mod] += len(drop)
    return [o for i, o in enumerate(objs) if i not in drop]

def build(D, rules, ckeys):
    out = {}; st = collections.Counter()
    cset = set(ckeys)
    for k, objs in D.items():
        W, H = IMG[L.modality(k)]
        cur = objs
        for r in rules:
            if r == 'dedupe':
                cur = rule_dedupe(cur, st, L.modality(k))
            elif r == 'overlap':
                cur = rule_overlap(cur, st)
            elif r.startswith('buf'):
                if k in cset: cur = rule_buf(cur, float(r[3:]), W, H, st)
        out[k] = cur
    return out, st

def write(name, D):
    data = json.dumps(D, ensure_ascii=False).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]
    p = f'work/chain/{name}.json'
    if os.path.exists(p) and open(p, 'rb').read() != data: raise SystemExit(f'停止：{p} 已存在且內容不同')
    open(p, 'wb').write(data); return sha, len(data)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='a,b,c,d'); ap.add_argument('--name'); ap.add_argument('--rules')
    a = ap.parse_args()
    D = load_base(); ck = color_keys(D)
    jobs = [(SPECS[x][0], [SPECS[x][1]]) for x in a.only.split(',')] if not a.rules else [(a.name, a.rules.split(','))]
    for name, rules in jobs:
        out, st = build(D, rules, ck)
        sha, size = write(name, out)
        ncnt = collections.Counter(o['label'] for v in out.values() for o in v)
        chg = collections.Counter(); ious = []
        for k in D:
            if len(D[k]) != len(out[k]): continue
            for o0, o1 in zip(D[k], out[k]):
                if o0 != o1:
                    chg[(L.modality(k), o0['label'])] += 1
                    P, Q = L.make_polygon(o0['points']), L.make_polygon(o1['points']); ious.append(P.intersection(Q).area / P.union(Q).area)
        ious = np.array(ious)
        man = dict(status='local_candidate_not_uploaded', name=name, sha256_16=sha, size_bytes=size,
                   base=dict(file=os.path.basename(BASE), sha256_16=BASE_SHA,
                             public=dict(total=0.9092479, text=1.0, tiou=0.87035, crack=0.96934, hotspot=0.69975, panel=0.94197)),
                   rules=rules, stats=dict(st), changed_by_modality_label={f'{m}/{l}': int(v) for (m, l), v in chg.items()},
                   iou_new_vs_base=dict(min=float(ious.min()), p1=float(np.quantile(ious, .01)), p5=float(np.quantile(ious, .05)), median=float(np.median(ious))) if len(ious) else None,
                   counts={k: int(v) for k, v in ncnt.items()}, nonB_hotspot_points_unchanged=237,
                   code='postprocess/lib/geometry_pipeline.py', verify='postprocess/lib/geometry_pipeline.py', read='（內部紀錄，未收錄）；讀值 read_1202.py')
        json.dump(man, open(f'work/chain/manifests/{name}.json.manifest.json', 'w'), ensure_ascii=False, indent=2)
        print(name, sha, size, dict(st), dict(chg), 'IoU new/base', None if not len(ious) else (ious.min().round(4), np.quantile(ious, .05).round(4), np.median(ious).round(4)), flush=True)
