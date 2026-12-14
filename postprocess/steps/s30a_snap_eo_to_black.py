# -*- coding: utf-8 -*-
"""r122 apply_snap：把提交檔 EO 影像裡每個 polygon 用黑色遮罩貼邊（M2 分區貼邊，d=2，δ=0.27，擬合四邊形）。
- 輸入一個提交檔 JSON、輸出新的 JSON；只改 EO 影像物件的 points。label、reason、物件順序、IR 全部不動。
- 同影像內 points 完全相同的物件映到相同的新 points（以 points 字串為單位計算一次）。
- 不合格者（點數不在 3..100、無效、面積<=0、與原 polygon IoU<0.5）保留原 points。
- fold4 本地結果（內部紀錄，未收錄）：EO-only M2 d2 δ.27 → ΔF1_TIoU +0.0019 [+0.0014,+0.0021]；IR 任何方法都掉分，所以預設不碰 IR。

用法（在專案根目錄）：
  python postprocess/steps/s30a_snap_eo_to_black.py IN.json OUT.json [--mods EO] [--d 2] [--delta-eo 0.27] [--delta-ir 0.0] [--limit N]
影像讀取路徑：IN.json 的 key（如 test/EO/image/test_001.jpg）在 data/ 之下。需要 shapely、opencv、numpy。純 CPU、不載入模型。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, argparse, time, collections
from postprocess.lib.snap_lib import Img, snap_objs, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--mods', default='EO', help='要處理的模態，逗號分隔（預設只有 EO）')
    ap.add_argument('--method', default='M2'); ap.add_argument('--d', type=float, default=2.0)
    ap.add_argument('--fit', default='refine'); ap.add_argument('--T', type=int, default=8)
    ap.add_argument('--delta-eo', type=float, default=0.27); ap.add_argument('--delta-ir', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=None, help='只處理前 N 個 key（測試用；其餘原樣輸出）')
    a = ap.parse_args()
    mods = set(a.mods.split(','))
    cfg = dict(method=a.method, d=a.d, fit=a.fit)
    sub = json.load(open(a.inp, encoding='utf-8'))
    out = {}
    stats = collections.Counter()
    ratios = []
    t0 = time.time()
    done = 0
    for k, objs in sub.items():
        mod = L.modality(k)
        if mod not in mods or (a.limit is not None and done >= a.limit) or not objs:
            out[k] = objs
            continue
        im = Img(k, a.T, a.delta_eo if mod == 'EO' else a.delta_ir)
        new, cnt = snap_objs(im, objs, cfg)
        for t, n in cnt.items():
            stats[t] += n
        for o0, o1 in zip(objs, new):
            if o0['points'] != o1['points']:
                stats['changed'] += 1
                a0 = L.make_polygon(o0['points']).area
                if a0 > 0:
                    ratios.append(L.make_polygon(o1['points']).area / a0)
        out[k] = new
        done += 1
        if done % 50 == 0:
            print(done, round(time.time() - t0), flush=True)
    # 不變量檢查
    for k in sub:
        assert len(sub[k]) == len(out[k])
        pm = {}
        for o0, o1 in zip(sub[k], out[k]):
            assert {x: o0[x] for x in o0 if x != 'points'} == {x: o1[x] for x in o1 if x != 'points'}, k
            assert 3 <= len(o1['points']) <= 100, k
            pk = json.dumps(o0['points'])
            assert pm.setdefault(pk, json.dumps(o1['points'])) == json.dumps(o1['points']), ('twin mismatch', k)
            if L.modality(k) not in mods:
                assert o0['points'] == o1['points']
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    import numpy as np
    print('processed images', done, 'objects', sum(stats[t] for t in stats if t != 'changed'), 'changed', stats['changed'])
    print('tags', {t: n for t, n in stats.items() if t != 'changed'})
    if ratios:
        print('area ratio new/old q05,25,50,75,95:', [round(float(x), 4) for x in np.percentile(ratios, [5, 25, 50, 75, 95])])


if __name__ == '__main__':
    main()
