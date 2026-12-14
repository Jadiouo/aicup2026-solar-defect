# -*- coding: utf-8 -*-
"""對「計畫檔」指定的 30 個 IR 物件，各新增一個 points 相同、reason 為 B 句的 hotspot（原本的 solar_panel 保留，順序在該影像物件串列的最後）。
這 30 個物件由 FUSE 排序（nnPU 與 RECT 的 rank 平均）在 Public 影像裡取前 30 名決定，名單直接寫在計畫檔（見 README「使用 Public 成績的部分」）。
輸入：work/chain/sub117gc_117gColor85.json、assets/public_dependent/hotspot_twins_fuse30.json
輸出：work/chain/sub118gc_FUSEpoolD30.json
用法：python postprocess/steps/s34_add_fuse_top30_twins.py"""
import os, sys, json, collections
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from common import submission_format as make_submission
from common.reason_l1 import HOTSPOT_L1
BS = HOTSPOT_L1[1]
base = json.load(open('work/chain/sub117gc_117gColor85.json', encoding='utf-8'))
plan = json.load(open('assets/public_dependent/hotspot_twins_fuse30.json', encoding='utf-8'))
assert len(plan['groups']) == 1 and plan['groups'][0]['op'] == 'H'
objs = plan['groups'][0]['select']['objects']
assert len(objs) == 30 and len({(o['image_key'], o['obj_idx']) for o in objs}) == 30
adds = collections.defaultdict(list)
for o in objs:
    x = base[o['image_key']][o['obj_idx']]
    assert x['label'] == 'solar_panel', o
    adds[o['image_key']].append({'label': 'hotspot', 'points': x['points'], 'reason': BS})
out = {k: (v + adds[k] if k in adds else v) for k, v in base.items()}
data = json.dumps(out, ensure_ascii=False).encode('utf-8')
open('work/chain/sub118gc_FUSEpoolD30.json', 'wb').write(data)
errs = make_submission.check('work/chain/sub118gc_FUSEpoolD30.json', make_submission.load_test_list('assets/reference/test_images.csv'))
assert not errs, errs[:3]
print('sub118gc_FUSEpoolD30 written; twins added:', sum(len(v) for v in adds.values()))
