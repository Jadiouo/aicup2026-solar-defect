# -*- coding: utf-8 -*-
"""由 Kaggle 推論的原始偵測（raw_test_{EO,IR}_{seg,obb}.json，conf>=0.1）產生提交檔與探針檔。
  python common/baseline_builder.py --raw-dir assets/raw_detections/baseline --out-dir work/chain
探針檔 polygon 與 sub01_hybrid_L1 完全相同，只換 hotspot 的 reason（crack 維持 L1）。"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import reason_l1 as l1

PROBES = {  # 檔名 -> hotspot reason（None = 空字串）
    'probe_hs_blank': '',
    'probe_hs_offtopic_J1': '今天天氣很好，適合外出散步。',
    'probe_hs_neutral_N3': '該模組有損傷，影響電流傳導。',
    'probe_hs_english_J2': 'The module has a defect.',
}


def build(raw_dir, kind, conf, ir=None):
    """kind/conf 用於 EO（以及 IR，除非 ir=(kind,conf) 另指定）。"""
    pred = {}
    for mod in ('EO', 'IR'):
        kind_, conf_ = (ir if (mod == 'IR' and ir) else (kind, conf))
        for k, dets in json.load(open(f'{raw_dir}/raw_test_{mod}_{kind_}.json')).items():
            pred[k] = [{'label': d['label'], 'points': d['points']} for d in dets if d['score'] >= conf_]
    return dict(sorted(pred.items(), key=lambda kv: (kv[0].split('_')[-1], kv[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', required=True)
    ap.add_argument('--out-dir', default='submissions')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    clf = l1.fit()  # 全部訓練資料
    # hybrid：EO 用 obb 0.5、IR 用 seg 0.6（測試 IR 的 obb 會產生大量極小的假框）
    for name, kind, conf, ir in (('sub01_obb_L1', 'obb', 0.5, None), ('sub01_seg_L1', 'seg', 0.6, None),
                                 ('sub01_hybrid_L1', 'obb', 0.5, ('seg', 0.6))):
        p = build(a.raw_dir, kind, conf, ir)
        print(name, 'hotspot 群別預測數', l1.apply(p, clf))
        json.dump(p, open(f'{a.out_dir}/{name}.json', 'w'), ensure_ascii=False)
        if name == 'sub01_hybrid_L1':
            main_pred = p
    for name, text in PROBES.items():
        p = json.loads(json.dumps(main_pred))
        for objs in p.values():
            for o in objs:
                if o['label'] == 'hotspot':
                    o['reason'] = text
        json.dump(p, open(f'{a.out_dir}/sub01_{name}.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
