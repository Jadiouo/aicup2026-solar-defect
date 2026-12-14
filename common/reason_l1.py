# -*- coding: utf-8 -*-
"""根因 L1（根因句選擇的研究；詳見 README）。

crack  : 固定句（Q7 全資料固定句 raw）。
hotspot: 7 個幾何特徵（log 面積、中心 x/y、bbox 寬高、長寬比、同圖 hotspot 數；座標與面積都除以影像大小）
         -> StandardScaler + LogisticRegression(C=0.3) 預測語意群 A/B/C/D -> 送該群的句子。
         訓練資料 = data/train 的 hotspot 標註（只取規則分得出 A-D 的物件；其他類別 4 不訓練）。

句子選擇：A、C、D 用 Q7 全資料搜尋句（訓練折分數略高於群中心句）；
B 用群中心句（Q7 的 B 句有兩個「或」連用，不通順）。

用法：
  python -m common.reason_l1 --pred in.json --out out.json [--exclude-fold 4]
  in.json 為 {key: [{label, points, ...}]}，key 含 /EO/ 或 /IR/；只改 crack/hotspot 的 reason。
"""
import argparse
import json
import re

import numpy as np

CRACK_L1 = '模組面板破裂，導電結構受損。'
HOTSPOT_L1 = {
    0: '推測模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。',   # A（Q7 raw）
    1: '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。',       # B（群中心句）
    2: '電池片局部溫度異常，研判裂紋損害導電路徑，使電阻上升而發熱。',       # C（Q7 raw）
    3: '推測旁路二極體導通或電池串工作異常。',                              # D（Q7 raw）
}
IR_WH = (640, 512)
FEATS = ['log_area', 'cx', 'cy', 'bw', 'bh', 'aspect', 'ndef']


def hotspot_group(r):  # 同 src/reason/core.py classify_hotspot；4 = 其他
    if re.search(r'旁路二極體|部分電池串|電池串(工作|本身|內部|輸出)|整串|該串|單一電池串', r): return 3
    if re.search(r'隱裂|微裂|電性|接觸', r): return 1
    if re.search(r'裂紋', r): return 2
    if re.search(r'破|裂|碎', r): return 0
    return 4


def geom_features(points, ndef, wh=IR_WH):
    p = np.asarray(points, float).reshape(-1, 2)
    W, H = wh
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    bw, bh = x.max() - x.min(), y.max() - y.min()
    return [np.log(max(area / (W * H), 1e-9)), x.mean() / W, y.mean() / H, bw / W, bh / H, bw / max(bh, 1), ndef]


def train_rows(exclude_fold=None):
    """從 data/train 標註取 hotspot 特徵與群別；exclude_fold 指定時排除該折（val 檢查用）。"""
    import glob, os
    import pandas as pd
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    folds = None
    if exclude_fold is not None:
        f = pd.read_csv(f'{ROOT}/data/splits/folds.csv')
        folds = dict(zip(f['stem'].str[6:10], f['fold']))
    X, y = [], []
    for fn in sorted(glob.glob(f'{ROOT}/data/train/IR/label/*.json')):
        k = os.path.basename(fn)[6:10]
        if folds is not None and folds[k] == exclude_fold:
            continue
        sh = [s for s in json.load(open(fn))['shapes'] if s['label'] == 'hotspot']
        for s in sh:
            g = hotspot_group(s['reason'])
            if g < 4:
                X.append(geom_features(s['points'], len(sh)))
                y.append(g)
    return np.array(X), np.array(y)


def fit(exclude_fold=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = train_rows(exclude_fold)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    clf.fit(X, y)
    return clf


def apply(pred, clf):
    """就地改 reason；回傳 hotspot 各群預測數。"""
    cnt = {}
    for key, objs in pred.items():
        hs = [o for o in objs if o['label'] == 'hotspot']
        if hs:
            X = np.array([geom_features(o['points'], len(hs)) for o in hs])
            for o, g in zip(hs, clf.predict(X)):
                o['reason'] = HOTSPOT_L1[int(g)]
                cnt[int(g)] = cnt.get(int(g), 0) + 1
        for o in objs:
            if o['label'] == 'crack':
                o['reason'] = CRACK_L1
    return cnt


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude-fold', type=int)
    a = ap.parse_args()
    pred = json.load(open(a.pred))
    print('hotspot 群別預測數', apply(pred, fit(a.exclude_fold)))
    json.dump(pred, open(a.out, 'w'), ensure_ascii=False)
