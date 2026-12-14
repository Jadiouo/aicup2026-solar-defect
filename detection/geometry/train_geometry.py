# -*- coding: utf-8 -*-
"""訓練 EO 單類模組幾何模型（提交檔的 crack 四邊形由它產生）。YOLO11s-seg，EO 1280，用全部 1046 張 EO 訓練（不切折、val=False）。

設定（出處：權重內嵌的 train_args 與幾何模型流程的本機訓練程式（不隨包））：預訓練 yolo11s-seg.pt（Ultralytics 官方下載，不隨包）、
epochs 100 且 time=1.0 小時（先到者停；權重內記錄的排程為 129 個 epoch）、imgsz 1280、batch 4（原程式從 8 遇 OOM 減半）、
workers 4、cache=ram、val=False、flipud 0.5、fliplr 0.5、close_mosaic 5、seed 0、AMP，其餘為 Ultralytics 8.4.197 預設（optimizer 實際為 AdamW、lr0 0.002）。
硬體與時間：本機 RTX 5070 Ti，約 3,690 秒（比賽期間紀錄）。重訓不保證得到相同權重；提交所用權重在 weights/detection/eo_geometry_seg.pt。
用法：python detection/geometry/train_geometry.py [--ds work/geometry/ds/EO1280] [--out work/geometry/run] [--copy-to weights/detection/eo_geometry_seg.pt]
前置：python detection/geometry/make_geo_dataset.py
"""
import argparse, glob, os, shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="work/geometry/ds/EO1280")
    ap.add_argument("--out", default="work/geometry/run")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--copy-to", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    ds = os.path.abspath(a.ds); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    tr = sorted(glob.glob(f"{ds}/images/*.jpg"))
    open(f"{out}/tr.txt", "w").write("\n".join(tr)); open(f"{out}/va.txt", "w").write("\n".join(tr[:8]))
    open(f"{out}/d.yaml", "w").write(f"path: {out}\ntrain: {out}/tr.txt\nval: {out}/va.txt\nnames: {{0: module}}\n")
    YOLO("yolo11s-seg.pt").train(data=f"{out}/d.yaml", epochs=100, time=a.hours, imgsz=1280, batch=a.batch, workers=4, device=a.device,
                                 cache="ram", val=False, project=out, name="run", exist_ok=True, flipud=0.5, fliplr=0.5,
                                 close_mosaic=5, plots=False, verbose=False, seed=0, amp=True)
    if a.copy_to:
        os.makedirs(os.path.dirname(a.copy_to) or ".", exist_ok=True)
        shutil.copy(f"{out}/run/weights/last.pt", a.copy_to)


if __name__ == "__main__":
    main()
