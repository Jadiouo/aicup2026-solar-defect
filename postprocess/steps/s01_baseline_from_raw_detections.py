# -*- coding: utf-8 -*-
"""sub02：EO 沿用 sub01 hybrid（obb 0.5）；IR 的 200 張彩色圖改用 ir_normalize 還原後的偵測（其餘沿用 sub01 raw）。
  python postprocess/steps/s01_baseline_from_raw_detections.py --raw-dir assets/raw_detections/baseline --norm-dir assets/raw_detections/ir_pseudocolor_restored --out-dir work/chain
還原後的偵測由 detection/ 的偽色推論腳本產生（imgsz 960、conf 0.1）。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import argparse, json, os, sys
from common import reason_l1 as l1
from common.baseline_builder import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', required=True); ap.add_argument('--norm-dir', required=True)
    ap.add_argument('--out-dir', default='submissions')
    a = ap.parse_args()
    merged = 'work/baseline/merged'; os.makedirs(merged, exist_ok=True)
    for mod in ('EO', 'IR'):
        for k in ('seg', 'obb'):
            d = json.load(open(f'{a.raw_dir}/raw_test_{mod}_{k}.json'))
            if mod == 'IR':
                d.update(json.load(open(f'{a.norm_dir}/raw_IR_{k}_norm.json')))
            json.dump(d, open(f'{merged}/raw_test_{mod}_{k}.json', 'w'))
    clf = l1.fit()
    for name, ir in (('sub02_irseg', ('seg', 0.6)), ('sub02_irobb', ('obb', 0.5))):
        p = build(merged, 'obb', 0.5, ir)
        print(name, 'hotspot 群別', l1.apply(p, clf))
        json.dump(p, open(f'{a.out_dir}/{name}.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
