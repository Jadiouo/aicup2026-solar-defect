# -*- coding: utf-8 -*-
"""用 EO 裂痕偵測器（YOLO11s-seg 兩類）對測試集 EO 推論，只輸出 crack 類的輪廓與信心。

用途
    產生 crack 的原始偵測 crack_raw_<imgsz>.json。後續（postprocess/）把每個 crack 輪廓與「同一片模組」配對
    （IoU >= 0.3），以模組的最高 crack 信心當分數，門檻 conf >= 0.7（提交所用），再把 crack 位置換成該模組的
    四邊形外框。這個配對與換框步驟不在本腳本內。

輸入
    --weights     eo_crack_seg.pt（見 detection/README.md；訓練見 train_crack.py）
    --image-dir   EO 影像資料夾，預設 data/test/EO/image

輸出（--out；預設 outputs/raw/crack_raw_<imgsz>.json）
    {"test/EO/image/test_001.jpg": [{"conf": 0.8123, "pts": [[x, y], ...]}, ...], ...}
    - key = 影像路徑字串；沒有 crack 的影像值為空 list
    - conf：該 crack 實例的信心（4 位小數）；pts：實例輪廓（Ultralytics masks.xy，原圖像素座標，1 位小數，>= 3 點）
    - 只保留類別 1（crack）；solar_panel（類別 0）丟掉
    注意欄位名稱與 detection/infer_raw_detections.py 的 (score, points) 不同，這是沿用當時的格式。

推論設定（與提交所用相同）
    conf 0.05、iou 0.6、retina_masks=True、max_det 300、FP16（--half）；imgsz 1280（提交所用）。
    原流程另跑過 imgsz 1920，結果較差，沒有採用。不使用 agnostic NMS。

指令範例（以 PKG 根目錄為工作目錄）
    python detection/crack/infer_crack.py --weights weights/detection/eo_crack_seg.pt --imgsz 1280 --half

已知的不確定性
    - FP16／GPU 推論不保證逐位元重現。提交所用的 crack_raw_1280.json 是在 Modal L40S、ultralytics 8.4.197
      上產生的。
    - 提交檔最終只有 54 個 crack 物件（分布在 53 張影像），是 conf >= 0.7 再配對到模組之後的結果。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--image-dir', default='data/test/EO/image')
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--iou', type=float, default=0.6)
    ap.add_argument('--max-det', type=int, default=300)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--split', default='test', help='輸出 key 的第一段（test 或 train）')
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit', type=int, default=0, help='只推論前 N 張（冒煙測試用）')
    ap.add_argument('--timing-json', default=None)
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = sorted(f for f in os.listdir(a.image_dir) if f.lower().endswith('.jpg'))
    if a.limit:
        names = names[:a.limit]
    out = {}
    t0 = time.time()
    from common.gpu_timing import InferTimer
    timer = InferTimer(a.timing_json, tag=f'crack_{a.imgsz}', batch=a.batch, half=a.half, imgsz=a.imgsz, device=a.device,
                       extra=dict(weights=os.path.basename(a.weights), conf=a.conf))
    timer.start()
    for i in range(0, len(names), a.batch):
        ch = names[i:i + a.batch]
        rs = model.predict([f'{a.image_dir}/{n}' for n in ch], imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                           retina_masks=True, max_det=a.max_det, verbose=False, device=a.device, half=a.half)
        for n, r in zip(ch, rs):
            objs = []
            if r.masks is not None:
                for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    if int(k) == 1 and len(xy) >= 3:
                        objs.append({'conf': round(c, 4), 'pts': xy.round(1).tolist()})
            out[f'{a.split}/EO/image/{n}'] = objs
    timer.stop(len(names))
    out_path = a.out or f'outputs/raw/crack_raw_{a.imgsz}.json'
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(out, open(out_path, 'w'))
    print(f'[infer_crack] {len(out)} images, {sum(len(v) for v in out.values())} crack preds, '
          f'{time.time() - t0:.0f}s -> {out_path}')


if __name__ == '__main__':
    main()
