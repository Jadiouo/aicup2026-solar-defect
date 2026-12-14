# -*- coding: utf-8 -*-
"""EO 單類「模組」資料集：官方 EO 訓練影像全部 1046 張，縮到 1280x720，所有 shape（solar_panel 與 crack）都標成類別 0。

輸出（預設 work/geometry/ds/EO1280/）：images/<stem>.jpg（JPEG quality 93）、labels/<stem>.txt（"0 x1 y1 x2 y2 ..."，座標以原圖尺寸正規化並 clip 到 [0,1]）。
原程式：幾何模型流程的資料準備程式（EO 部分，改成單類；不隨包）。
用法：python detection/geometry/make_geo_dataset.py [--data-root data] [--out work/geometry/ds/EO1280]
"""
import argparse, glob, json, os
import cv2, numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="work/geometry/ds/EO1280")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/images", exist_ok=True); os.makedirs(f"{a.out}/labels", exist_ok=True)
    n = 0
    for jp in sorted(glob.glob(f"{a.data_root}/train/EO/label/*.json")):
        stem = os.path.basename(jp)[:-5]
        im = cv2.imread(f"{a.data_root}/train/EO/image/{stem}.jpg")
        h, w = im.shape[:2]
        cv2.imwrite(f"{a.out}/images/{stem}.jpg", cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 93])
        lines = []
        for s in json.load(open(jp, encoding="utf-8"))["shapes"]:
            p = np.clip(np.array(s["points"], float) / [w, h], 0, 1)
            lines.append("0 " + " ".join(f"{v:.5f}" for v in p.ravel()))
        open(f"{a.out}/labels/{stem}.txt", "w").write("\n".join(lines)); n += 1
    print("EO images", n)


if __name__ == "__main__":
    main()
