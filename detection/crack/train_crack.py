# -*- coding: utf-8 -*-
"""訓練 EO 裂痕（crack）偵測器：YOLO11s-seg，兩類（solar_panel、crack），整張 EO 影像。

用途
    提交檔內全部 EO crack 物件的來源。推論時只取 crack 類（見 infer_crack.py），再由後處理把 crack 的
    位置換成「同一片模組」的四邊形外框、套固定句子（見 detection/README.md 的「crack 管線」）。

輸入
    <data-root>/train/EO/image/<stem>.jpg 與 <data-root>/train/EO/label/<stem>.json（labelme）。
    預訓練權重 yolo11s-seg.pt 由 Ultralytics 自動下載（或用 --weights 指定本機檔）。
    訓練資料是官方訓練集全部 1046 張 EO（沒有切驗證折，val=False），影像先縮到 1280x720（INTER_AREA，
    JPEG quality 93），標註為 YOLO-seg：0 = solar_panel，1 = crack（EO 標註只有這兩種；座標正規化並 clip 到 [0,1]）。

輸出
    <out-dir>/run/weights/{best,last}.pt；--copy-to 指定時另把 last.pt 複製成權重檔。
    提交所用的是訓練結束的 last.pt（val=False 時 best.pt 沒有意義）。

指令範例（以 PKG 根目錄為工作目錄）
    python detection/crack/train_crack.py --data-root data --work-dir work/crack_ds --out-dir runs/crack \\
        --copy-to weights/detection/eo_crack_seg.pt

超參數（出處：提交所用權重 seg2.pt 內嵌的 train_args，用 torch.load 讀出；原訓練程式為
        EO 裂痕流程的 Modal 啟動器與訓練程式（不隨包））
    model yolo11s-seg.pt、epochs 60、imgsz 1280、batch 8、workers 8、seed 0、AMP、cache=ram、val=False、
    flipud 0.5、fliplr 0.5、close_mosaic 5、plots=False；
    其餘為 Ultralytics 預設（optimizer=auto 實際選到 AdamW、lr0 0.001667；hsv 0.015/0.7/0.4；mosaic 1.0；
    scale 0.5；translate 0.1；patience 100；deterministic True）。

硬體與時間
    Modal L40S（48GB）上訓練 + 兩次推論共 2042 秒（約 0.57 GPU 小時；出處：當時 Modal 執行紀錄的
    總秒數）。當時環境：ultralytics 8.4.197、torch 2.8.0、torchvision 0.23.0、numpy<2.3。

已知的不確定性
    - 提交所用權重由 ultralytics 8.4.197 訓練；本套件其餘部分用 8.4.175。兩版對 YOLO11 的訓練預設是否
      完全相同：未驗證。
    - 重訓不保證逐位元重現（GPU 非決定性運算、batch 8 在不同顯存下可能被迫改小）。
    - 訓練影像縮到 1280x720；推論時餵原圖 1920x1080 並設 imgsz 1280（Ultralytics 會自行縮放並補邊），
      與當時推論相同。
    - 提交所用影像是 EO 裂痕流程的資料準備程式（不隨包）產生；本腳本重寫了 labelme 讀取（不用當時的評分程式），
      邏輯相同（座標除以原圖寬高、clip、5 位小數），但沒有逐檔比對輸出。
"""
import argparse
import glob
import json
import os
import shutil
import time

import cv2
import numpy as np

NAMES = ['solar_panel', 'crack']


def build_dataset(data_root, work_dir):
    """EO 訓練影像縮到 1280x720、標註轉 YOLO-seg；回傳 (影像資料夾, 影像清單)。"""
    img_dir = f'{work_dir}/images'
    lab_dir = f'{work_dir}/labels'
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{data_root}/train/EO/image/*.jpg'))
    if not stems:
        raise FileNotFoundError(f'{data_root}/train/EO/image/*.jpg')
    for s in stems:
        im = cv2.imread(f'{data_root}/train/EO/image/{s}.jpg')
        h, w = im.shape[:2]
        im = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{img_dir}/{s}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        lab = json.load(open(f'{data_root}/train/EO/label/{s}.json', encoding='utf-8'))
        lines = []
        for sh in lab['shapes']:
            if sh['label'] not in NAMES:
                raise ValueError(f'{s}: 未知類別 {sh["label"]}')
            if len(sh['points']) < 3:
                continue
            c = NAMES.index(sh['label'])
            p = np.clip(np.array(sh['points'], float) / [w, h], 0, 1)
            lines.append(str(c) + ' ' + ' '.join(f'{v:.5f}' for v in p.ravel()))
        open(f'{lab_dir}/{s}.txt', 'w').write('\n'.join(lines))
    return img_dir, [os.path.abspath(f'{img_dir}/{s}.jpg') for s in stems]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--work-dir', default='work/crack_ds', help='縮圖後的資料集放這裡')
    ap.add_argument('--out-dir', default='runs/crack')
    ap.add_argument('--weights', default='yolo11s-seg.pt')
    ap.add_argument('--device', default='0')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--cache', default='ram')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--copy-to', default=None, help='訓練完把 last.pt 複製到這個路徑（例如 weights/detection/eo_crack_seg.pt）')
    a = ap.parse_args()

    _, ims = build_dataset(a.data_root, a.work_dir)
    out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    open(f'{out_dir}/tr.txt', 'w').write('\n'.join(ims))
    open(f'{out_dir}/va.txt', 'w').write('\n'.join(ims[:8]))  # val=False，只是 yaml 需要一個清單
    open(f'{out_dir}/d.yaml', 'w').write(
        f'path: {out_dir}\ntrain: {out_dir}/tr.txt\nval: {out_dir}/va.txt\nnames: {{0: solar_panel, 1: crack}}\n')

    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(a.weights)
    cache = {'false': False}.get(a.cache.lower(), a.cache)
    model.train(data=f'{out_dir}/d.yaml', epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                device=a.device, cache=cache, val=False, project=out_dir, name='run', exist_ok=True,
                flipud=0.5, fliplr=0.5, close_mosaic=5, plots=False, seed=a.seed, amp=True)
    last = f'{out_dir}/run/weights/last.pt'
    if a.copy_to:
        os.makedirs(os.path.dirname(os.path.abspath(a.copy_to)), exist_ok=True)
        shutil.copy(last, a.copy_to)
    print(f'[train_crack] done {time.time() - t0:.0f}s -> {last}')


if __name__ == '__main__':
    main()
