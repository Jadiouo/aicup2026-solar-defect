# -*- coding: utf-8 -*-
"""EO 單類模組幾何模型推論：對測試集 EO 原始解析度影像推論，輸出每張影像的原始多邊形（conf >= 0.05）。

設定（比賽期間的推論程式）：imgsz 1920（EO，餵原始影像，座標即原圖座標）、conf 0.05、iou 0.6、retina_masks、max_det 300、
batch 8、GPU 上用 --half。輸出 {影像編號（不含副檔名）: [{"conf": c, "pts": [[x,y],...]}]}，與隨包的 assets/raw_detections/geometry_eo_raw.json 同格式。
隨包檔是比賽期間在本機 GPU（FP16）上的輸出；GPU 非決定性，重跑的框數與低分框可能有微小差異。
用法：python detection/geometry/infer_geometry.py [--weights weights/detection/eo_geometry_seg.pt] [--img-dir data/test/EO/image] [--out work/geometry/test_finalEO.json]
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/detection/eo_geometry_seg.pt")
    ap.add_argument("--img-dir", default="data/test/EO/image")
    ap.add_argument("--out", default="work/geometry/test_finalEO.json")
    ap.add_argument("--device", default="0")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只推論前 N 張（冒煙測試用）")
    ap.add_argument("--timing-json", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.weights); paths = sorted(glob.glob(f"{a.img_dir}/*.jpg")); preds = {}
    if a.limit:
        paths = paths[:a.limit]
    from common.gpu_timing import InferTimer
    timer = InferTimer(a.timing_json, tag="geometry_1920", batch=8, half=a.half, imgsz=1920, device=a.device, extra=dict(weights=os.path.basename(a.weights), conf=0.05))
    timer.start()
    for i in range(0, len(paths), 8):
        for r in m.predict(paths[i:i + 8], imgsz=1920, conf=0.05, iou=0.6, retina_masks=True, max_det=300, verbose=False, device=a.device, half=a.half):
            objs = []
            if r.masks is not None:
                for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                    if len(xy) >= 3:
                        objs.append({"conf": round(c, 4), "pts": xy.round(1).tolist()})
            preds[os.path.basename(r.path)[:-4]] = objs
    timer.stop(len(paths))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(preds, open(a.out, "w")); print("images", len(preds))


if __name__ == "__main__":
    main()
