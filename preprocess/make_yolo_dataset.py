# -*- coding: utf-8 -*-
"""labelme 標註 -> YOLO 格式（seg 與 obb 兩種），EO、IR 各一份，並產生每折的影像清單。

用途
    detection/train_yolo.py 的前置步驟。把官方 labelme JSON 轉成 Ultralytics 要的標註，並依 folds.csv
    寫出每折的訓練／驗證影像清單。

輸入
    data/train/{EO,IR}/image/*.jpg、data/train/{EO,IR}/label/*.json
    data/splits/folds.csv（preprocess/make_folds.py 的輸出，或隨附的 preprocess/reference/folds_used_for_submission.csv）

輸出（預設在 data/yolo/，images 用 symlink 指到原圖、不複製）
    <out>/{EO,IR}_{seg,obb}/images/<stem>.jpg   symlink -> data/train/{EO,IR}/image/
    <out>/{EO,IR}_{seg,obb}/labels/<stem>.txt
    <out>/{EO,IR}_{seg,obb}/fold{k}_{train,val}.txt  影像清單（"./images/xxx.jpg"，相對該 txt 所在目錄）

標註格式
    seg 行：cls x1 y1 x2 y2 ...（正規化並 clip 到 [0,1]）
    obb 行：cls x1 y1 ... x4 y4（cv2.minAreaRect 轉四點，正規化並 clip 到 [0,1]）
    類別：EO {0: solar_panel, 1: crack}；IR {0: solar_panel, 1: hotspot}
    頂點數 < 3 的 shape 無法成面，會略過並計數（官方訓練集實測沒有這種 shape；EO 標註檔只有 solar_panel 與 crack）。

指令範例（以 PKG 根目錄為工作目錄）
    python preprocess/make_yolo_dataset.py --data-root data --folds-csv data/splits/folds.csv --out-dir data/yolo
    python preprocess/make_yolo_dataset.py --data-root data --verify          # 加印物件數核對與 obb 對原 polygon 的 IoU
    python preprocess/make_yolo_dataset.py --data-root data --draw-checks work/yolo_check   # 疊圖目視檢查

依賴
    numpy、pandas、opencv-python、Pillow；--verify 另需 shapely

已知的不確定性
    - 與比賽期間的轉檔程式的差別：不再寫 configs/yolo/*.yaml（train_yolo.py 會在 work-dir 自己產生 yaml）。
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

CLS = {'EO': ['solar_panel', 'crack'], 'IR': ['solar_panel', 'hotspot']}
FMTS = ['seg', 'obb']


def fmt(v):
    return f'{v:.6f}'


def convert_shape(pts, W, H, kind):
    """pts: (n,2) 像素座標 -> 正規化並 clip 的 flat list。"""
    pts = np.asarray(pts, np.float64)
    if kind == 'obb':
        pts = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float64)
    n = pts / np.array([W, H])
    return np.clip(n, 0.0, 1.0).ravel()


def list_stems(data):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{data}/train/EO/image/*.jpg'))


def build(data, yolo):
    stems = list_stems(data)
    stats = {}
    for mod in ('EO', 'IR'):
        names = CLS[mod]
        for kind in FMTS:
            d = f'{yolo}/{mod}_{kind}'
            os.makedirs(f'{d}/images', exist_ok=True)
            os.makedirs(f'{d}/labels', exist_ok=True)
        n_json = n_skip = 0
        for s in stems:
            img = os.path.abspath(f'{data}/train/{mod}/image/{s}.jpg')
            W, H = Image.open(img).size
            lab = json.load(open(f'{data}/train/{mod}/label/{s}.json', encoding='utf-8'))
            lines = {'seg': [], 'obb': []}
            for sh in lab['shapes']:
                if sh['label'] not in names:
                    raise ValueError(f'{mod} {s}: 未知類別 {sh["label"]}')
                n_json += 1
                if len(sh['points']) < 3:
                    n_skip += 1
                    continue
                c = names.index(sh['label'])
                for kind in FMTS:
                    v = convert_shape(sh['points'], W, H, kind)
                    lines[kind].append(f'{c} ' + ' '.join(fmt(x) for x in v))
            for kind in FMTS:
                d = f'{yolo}/{mod}_{kind}'
                open(f'{d}/labels/{s}.txt', 'w').write('\n'.join(lines[kind]) + ('\n' if lines[kind] else ''))
                link = f'{d}/images/{s}.jpg'
                if os.path.islink(link) or os.path.exists(link):
                    os.remove(link)
                os.symlink(os.path.relpath(img, os.path.abspath(f'{d}/images')), link)
        stats[mod] = dict(n_json=n_json, n_skip=n_skip)
    return stems, stats


def write_fold_lists(stems, yolo, folds_csv):
    df = pd.read_csv(folds_csv)
    fold = dict(zip(df.stem, df.fold))
    for mod in ('EO', 'IR'):
        for kind in FMTS:
            d = f'{yolo}/{mod}_{kind}'
            for k in range(5):
                for part, sel in (('train', lambda f: f != k), ('val', lambda f: f == k)):
                    with open(f'{d}/fold{k}_{part}.txt', 'w') as f:
                        f.write(''.join(f'./images/{s}.jpg\n' for s in stems if sel(fold[s])))


def verify(data, yolo, stems, stats):
    from shapely.geometry import Polygon
    print('== 物件數（JSON vs 轉出的行數）==')
    ious = {}
    for mod in ('EO', 'IR'):
        cnt = {k: 0 for k in FMTS}
        for kind in FMTS:
            for p in glob.glob(f'{yolo}/{mod}_{kind}/labels/*.txt'):
                cnt[kind] += sum(1 for l in open(p) if l.strip())
        st = stats[mod]
        ok = cnt['seg'] == cnt['obb'] == st['n_json'] - st['n_skip']
        print(f'{mod}: JSON shapes={st["n_json"]} 略過(<3點)={st["n_skip"]} seg={cnt["seg"]} obb={cnt["obb"]} -> {"OK" if ok else "不一致!"}')
        for s in stems:
            lab = json.load(open(f'{data}/train/{mod}/label/{s}.json', encoding='utf-8'))
            for sh in lab['shapes']:
                if len(sh['points']) < 3:
                    continue
                pts = np.array(sh['points'], float)
                a = Polygon(pts)
                if not a.is_valid:
                    a = a.buffer(0)
                b = Polygon(cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))))
                u = a.union(b).area
                ious.setdefault((mod, sh['label']), []).append(a.intersection(b).area / u if u else 0)
    print('== obb(minAreaRect) 對原 polygon 的 IoU 分布 ==')
    allv = []
    for key, v in sorted(ious.items()):
        v = np.array(v)
        allv += list(v)
        print(f'{key[0]}/{key[1]:12s} n={len(v):6d} p1={np.percentile(v, 1):.4f} p5={np.percentile(v, 5):.4f} p50={np.percentile(v, 50):.4f}')
    v = np.array(allv)
    print(f'ALL n={len(v)} p1={np.percentile(v, 1):.4f} p5={np.percentile(v, 5):.4f} p50={np.percentile(v, 50):.4f}')


def draw_checks(yolo, stems, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for mod, lab in (('EO', 'crack'), ('IR', 'hotspot'), ('EO', None)):
        pick = None
        for s in stems[100:]:
            has = any(l.startswith('1 ') for l in open(f'{yolo}/{mod}_seg/labels/{s}.txt'))
            if (lab and has) or (not lab and not has):
                pick = s
                break
        im = cv2.imread(f'{yolo}/{mod}_seg/images/{pick}.jpg')  # 經由 symlink 讀
        H, W = im.shape[:2]
        for kind, color, th in (('seg', (0, 255, 0), 2), ('obb', (0, 0, 255), 1)):
            for l in open(f'{yolo}/{mod}_{kind}/labels/{pick}.txt'):
                t = l.split()
                c = int(t[0])
                p = (np.array(t[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
                cv2.polylines(im, [p], True, (255, 0, 255) if (c == 1 and kind == 'seg') else color, th + (2 if c == 1 else 0))
        sc = 1280 / W if W > 1280 else 2
        im = cv2.resize(im, None, fx=sc, fy=sc)
        path = f'{out_dir}/{mod}_{pick}{"_crack" if lab else ""}.jpg'
        cv2.imwrite(path, im)
        out.append(path)
    print('== 疊圖（綠=seg 面板，洋紅=seg 瑕疵，紅=obb）==')
    print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--folds-csv', default='data/splits/folds.csv')
    ap.add_argument('--out-dir', default='data/yolo')
    ap.add_argument('--verify', action='store_true', help='核對物件數與 obb 對 polygon 的 IoU（需 shapely）')
    ap.add_argument('--draw-checks', default=None, help='把疊圖範例存到這個資料夾')
    a = ap.parse_args()
    stems, stats = build(a.data_root, a.out_dir)
    write_fold_lists(stems, a.out_dir, a.folds_csv)
    print('done:', stats)
    if a.verify:
        verify(a.data_root, a.out_dir, stems, stats)
    if a.draw_checks:
        draw_checks(a.out_dir, stems, a.draw_checks)


if __name__ == '__main__':
    main()
