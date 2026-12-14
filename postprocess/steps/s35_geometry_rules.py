# -*- coding: utf-8 -*-
"""r143（12/03）三個提交檔，底檔 sub118gc_FUSEpoolD30（7a7f6367402b9286）。規則函式全部沿用 r142（make_sub121／rules），只改套用順序與參數。
  sub122_dca            d 刪重複 panel → a 偽色 IR 外擴 +0.15 → c panel 疊框切開
  sub122_dcaColor30     同上，a 改 +0.30
  sub122_dcaEoPanel15   同 sub122_dca，另在 c 之前加「EO solar_panel 外擴 +0.15 px」（crack 不動）
順序 d → buf → c：疊框切開放最後，使成品滿足 c 的不變式（同影像 panel 間沒有 IoU<.3 的殘餘相交）；d 先於其他是因為它的 IoU≥.5 判定要用量過的原始幾何。
自訂：--name X --rules dedupe,buf+0.15,eobuf+0.15,overlap（12/04 最終檔用；規則字串由 read_1203.py final_plan 給出）。備援順序檔：--name sub122x_dcaOrderCA --rules dedupe,overlap,buf+0.15。
用法：env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python postprocess/steps/s35_geometry_rules.py [--only dca,color30,eo15]"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, hashlib, collections, argparse

import numpy as np
from common import local_eval as L
from postprocess.lib import geometry_rules as R
from postprocess.lib import geometry_pipeline as M

SPECS = {'dca': ('sub122_dca', ['dedupe', 'buf+0.15', 'overlap']),
         'color30': ('sub122_dcaColor30', ['dedupe', 'buf+0.30', 'overlap']),
         'eo15': ('sub122_dcaEoPanel15', ['dedupe', 'buf+0.15', 'eobuf+0.15', 'overlap'])}
PUB = dict(total=0.9092479, text=1.0, tiou=0.87035, crack=0.96934, hotspot=0.69975, panel=0.94197)
EXPECT = {'dca': 'Δ總分 約 +6.8e-4（三項相加 6.85e-4 扣交互作用 ≤1e-5；區間 +6.4e-4～+7.2e-4）→ 約 0.90993；crack .96934、TEXT 1.0 不變',
          'color30': '探針：Δ（相對 sub122_dca）約 −8.5e-4～+5e-5（偽色外擴曲率 c 0.005～0.025 /px²；推論）',
          'eo15': 'Δ（相對 sub122_dca）約 +1e-4（fold4 官方尺 +1.3e-4，EO panel +.00103 [+.00054,+.00130]；Public 的 fold4 代理常偏保守；推論）；crack 欄必須不變'}

def rule_eobuf(objs, b, st):
    out = []
    for o in objs:
        if o['label'] != 'solar_panel': out.append(o); continue
        n = R.buffer_obj(o, b)
        if n is o: st['eobuf_fail'] += 1; out.append(o); continue
        n = R.clip_image(n, 1920, 1080)
        P0, P1 = L.make_polygon(o['points']), L.make_polygon(n['points'])
        if P1 is None or not P1.is_valid or P1.area < 0.5 * P0.area: st['eobuf_reject'] += 1; out.append(o); continue
        if n['points'] != o['points']: st['moved_EO_panel'] += 1
        out.append(n)
    return out

def build(D, rules, ckeys):
    out = {}; st = collections.Counter(); cset = set(ckeys)
    for k, objs in D.items():
        mod = L.modality(k); W, H = M.IMG[mod]; cur = objs
        for r in rules:
            if r == 'dedupe': cur = M.rule_dedupe(cur, st, mod)
            elif r == 'overlap': cur = M.rule_overlap(cur, st)
            elif r.startswith('buf'):
                if k in cset: cur = M.rule_buf(cur, float(r[3:]), W, H, st)
            elif r.startswith('eobuf'):
                if mod == 'EO': cur = rule_eobuf(cur, float(r[5:]), st)
            else: raise SystemExit('未知規則 ' + r)
        out[k] = cur
    return out, st

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='dca,color30,eo15'); ap.add_argument('--name'); ap.add_argument('--rules'); a = ap.parse_args()
    D = M.load_base(); ck = M.color_keys(D)
    jobs = [(a.name, a.rules.split(','), 'custom')] if a.rules else [(SPECS[x][0], SPECS[x][1], x) for x in a.only.split(',')]
    for name, rules, x in jobs:
        out, st = build(D, rules, ck)
        sha, size = M.write(name, out)
        ncnt = collections.Counter(o['label'] for v in out.values() for o in v)
        chg = collections.Counter(); ious = []
        for k in D:
            if len(D[k]) != len(out[k]): continue          # dedupe 使物件數變少的影像：IoU 分布另由 verify 核對
            for o0, o1 in zip(D[k], out[k]):
                if o0 != o1:
                    chg[(L.modality(k), o0['label'])] += 1
                    P, Q = L.make_polygon(o0['points']), L.make_polygon(o1['points']); ious.append(P.intersection(Q).area / P.union(Q).area)
        ious = np.array(ious)
        man = dict(status='local_candidate_not_uploaded', name=name, sha256_16=sha, size_bytes=size,
                   base=dict(file=os.path.basename(M.BASE), sha256_16=M.BASE_SHA, public=PUB),
                   rules_in_order=rules, stats=dict(st), changed_by_modality_label_same_count_images={f'{m}/{l}': int(v) for (m, l), v in chg.items()},
                   iou_new_vs_base_same_count_images=dict(min=float(ious.min()), p5=float(np.quantile(ious, .05)), median=float(np.median(ious))),
                   counts={k: int(v) for k, v in ncnt.items()}, nonB_hotspot_unchanged=237, expected=EXPECT.get(x, '自訂規則組合（12/04 最終檔或備援）'),
                   code='postprocess/steps/s35_geometry_rules.py', verify='postprocess/steps/s35_geometry_rules.py', read='（內部紀錄，未收錄）；讀值 read_1203.py')
        json.dump(man, open(f'work/chain/manifests/{name}.json.manifest.json', 'w'), ensure_ascii=False, indent=2)
        print(name, sha, size, dict(st), {f'{m}/{l}': v for (m, l), v in chg.items()}, 'IoU(same-count imgs)', ious.min().round(4), np.quantile(ious, .05).round(4), np.median(ious).round(4), dict(ncnt), flush=True)
