# -*- coding: utf-8 -*-
"""用訓練好的 YOLO11m-seg／obb 權重對整個資料夾推論，輸出「原始偵測」JSON（低信心門檻，之後再過濾）。

用途
    產生後處理鏈（postprocess/）吃的輸入檔 raw_{split}_{EO|IR}_{seg|obb}[_{imgsz}].json。
    門檻、類別整併、多模型融合都在後處理做；這裡只負責把每張影像的所有候選框存下來。

輸入
    --weights     detection 權重（見 detection/README.md 模型表）
    --modality    EO 或 IR；--task seg 或 obb（要與權重種類一致）
    --image-dir   影像資料夾，預設 data/<split>/<modality>/image
    --split       test（預設，輸出 key 為 test/...）或 train（驗證折；要搭配 --list）
    --list        選填：fold 清單 txt（例如 data/yolo/EO_seg/fold4_val.txt），只推論清單內的影像
    --restore-pseudocolor
                  只對 IR 有意義：影像若是偽色調色盤，先用 preprocess/restore_ir_pseudocolor.py 還原成灰階
                  （JPEG quality 98，存到 --stage-dir 再推論）；灰階圖原樣使用。
                  測試集 IR 有 200 張偽色，提交所用的偵測都是還原後的結果。EO 不需要。
    --only-pseudocolor
                  搭配上一項：只推論被還原的偽色影像（輸出只含那 200 張的 key），用來產生
                  raw_IR_{seg,obb}_norm.json，後處理會用它取代基準 raw 內同 key 的結果。
    --with-contour
                  只對 seg 有意義：另存次像素輪廓 "contour"（遮罩裁到外框 + 6px、高斯平滑 sigma=1、
                  skimage.find_contours(0.5)、取最大輪廓、approxPolyDP 0.3px）。需要 scikit-image。

輸出（--out；預設 outputs/raw/raw_<split>_<modality>_<task>_<imgsz>.json）
    {"test/IR/image/test_001.jpg": [{"label": "solar_panel", "score": 0.963, "points": [[x,y],[x,y],[x,y],[x,y]]}, ...], ...}
    - key = 影像路徑字串（<split>/<modality>/image/<檔名>），與提交檔 key 同格式
    - label：EO 為 solar_panel／crack，IR 為 solar_panel／hotspot
    - score：0~1；points：4 個頂點（像素座標，已 clip 到影像範圍，小數 2 位）
      · obb：直接取旋轉框 4 角點
      · seg：遮罩 -> findContours（最大輪廓）-> approxPolyDP（epsilon 取周長的 0.01、0.02、0.03、0.04、0.06 倍，
        由小到大，第一個得到 4 點的就用），否則 minAreaRect 的 4 點
    - contour（只有加 --with-contour 的 seg 才有）：浮點輪廓 [[x,y],...]，可能為 null
    沒有偵測到的影像仍會有 key，值為空 list。

指令範例（以 PKG 根目錄為工作目錄；conf 0.1、iou 0.7、agnostic NMS、retina_masks、FP16 與提交所用相同）
    # EO，原圖直接推論
    python detection/infer_raw_detections.py --modality EO --task obb --weights weights/detection/eo_panel_obb_1280.pt --imgsz 1280
    python detection/infer_raw_detections.py --modality EO --task seg --weights weights/detection/eo_panel_seg_1280.pt --imgsz 1280 --with-contour
    # IR，偽色先還原
    python detection/infer_raw_detections.py --modality IR --task seg --weights weights/detection/ir_panel_seg_960.pt --imgsz 960 --restore-pseudocolor --with-contour
    python detection/infer_raw_detections.py --modality IR --task obb --weights weights/detection/ir_panel_obb_960.pt --imgsz 960 --restore-pseudocolor
    # 驗證折（fold 4）
    python detection/infer_raw_detections.py --modality EO --task obb --weights weights/detection/eo_panel_obb_1280.pt --imgsz 1280 \\
        --split train --image-dir data/train/EO/image --list data/yolo/EO_obb/fold4_val.txt
  完整的 9 組多尺度設定見 detection/README.md。

已知的不確定性
    - GPU／FP16 推論不保證逐位元重現；提交所用的 raw 檔是在 Kaggle T4、Modal T4 上用 ultralytics 8.4.175 跑的，
      換卡或換版本後框數與分數可能略有出入（接近 conf 0.1 的低分框最容易增減）。
    - 提交所用的 raw 有兩個來源：Kaggle 的 raw_test_{EO,IR}_{seg,obb}.json（不含 contour；IR 偽色影像另用
      CPU 推論補上，imgsz 960）與 Modal 的 test_{EO,IR}_{kind}_{imgsz}.json（含 contour）。本腳本兩者通用，
      差別只在 --with-contour 與 --device。
    - --restore-pseudocolor 的 stage 資料夾會把灰階圖也複製進去（與提交所用的 stage 同樣做法）。
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'preprocess'))
sys.path.insert(0, os.path.dirname(HERE))

EPS_FRACS = (0.01, 0.02, 0.03, 0.04, 0.06)  # approxPolyDP 的 epsilon = 比例 * 周長，由小到大試，第一個得到 4 點的就用


def clip_pts(pts, W, H):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, W)
    pts[:, 1] = np.clip(pts[:, 1], 0, H)
    return pts


def mask_to_quad(mask):
    """二值 mask (H,W) -> (4,2) 四邊形；沒有輪廓回 None。"""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    peri = cv2.arcLength(c, True)
    for f in EPS_FRACS:
        ap = cv2.approxPolyDP(c, f * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float64)
    return cv2.boxPoints(cv2.minAreaRect(c.astype(np.float32))).astype(np.float64)


def contour_of(mask):
    """次像素輪廓（只有 seg 且加 --with-contour 才用）。"""
    from skimage.measure import find_contours
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None
    pad = 6
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    sub = cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.0)
    sub = np.pad(sub, 1)
    cs = find_contours(sub, 0.5)
    if not cs:
        return None
    c = max(cs, key=lambda c: cv2.contourArea(c[:, ::-1].astype(np.float32)))
    # 像素中心座標 -> 與 findContours 同一座標系（+0.5 對齊像素邊界）
    pts = np.stack([c[:, 1] - 1 + x0 + 0.5, c[:, 0] - 1 + y0 + 0.5], 1).astype(np.float32)
    pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 0.3, True).reshape(-1, 2)
    return np.round(pts, 2).tolist()


def result_to_dets(r, kind, with_contour=False):
    """Ultralytics Results -> [{"label","score","points"[,"contour"]}]。"""
    H, W = r.orig_shape
    names = r.names
    dets = []
    if kind == 'obb':
        if r.obb is None or len(r.obb) == 0:
            return []
        quads = r.obb.xyxyxyxy.cpu().numpy()
        conf = r.obb.conf.cpu().numpy()
        cls = r.obb.cls.cpu().numpy().astype(int)
        for q, s, c in zip(quads, conf, cls):
            dets.append((names[c], float(s), clip_pts(q, W, H), None))
    else:
        if r.masks is None or len(r.masks) == 0:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5  # retina_masks=True -> 原圖大小
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for m, s, c in zip(masks, conf, cls):
            q = mask_to_quad(m)
            if q is not None:  # 沒有有效輪廓的遮罩直接略過
                dets.append((names[c], float(s), clip_pts(q, W, H), contour_of(m) if with_contour else None))
    out = []
    for l, s, p, ct in dets:
        d = {'label': l, 'score': s, 'points': p.round(2).tolist()}
        if with_contour:
            d['contour'] = ct
        out.append(d)
    return out


def list_images(image_dir, list_file):
    if list_file:
        names = []
        for line in open(list_file):
            line = line.strip()
            if line:
                names.append(os.path.splitext(os.path.basename(line))[0] + '.jpg')
        return sorted(names)
    return sorted(f for f in os.listdir(image_dir) if f.lower().endswith('.jpg'))


def stage_ir(image_dir, names, stage_dir):
    """偽色 IR 還原成灰階（JPEG q98），灰階圖原樣複製；回傳 (stage 資料夾, 被還原的檔名 list)。"""
    import shutil
    from restore_ir_pseudocolor import normalize_bgr
    os.makedirs(stage_dir, exist_ok=True)
    restored = []
    for n in names:
        im, c = normalize_bgr(cv2.imread(f'{image_dir}/{n}'))
        if c:
            cv2.imwrite(f'{stage_dir}/{n}', im, [cv2.IMWRITE_JPEG_QUALITY, 98])
            restored.append(n)
        else:
            shutil.copyfile(f'{image_dir}/{n}', f'{stage_dir}/{n}')
    print(f'[stage] {len(restored)} pseudo-color images restored, {len(names) - len(restored)} gray copied -> {stage_dir}', flush=True)
    return stage_dir, restored


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--modality', required=True, choices=['EO', 'IR'])
    ap.add_argument('--task', required=True, choices=['seg', 'obb'])
    ap.add_argument('--imgsz', type=int, required=True, help='EO 提交用 1280；IR 提交用 960（另有 640／1280 成員）')
    ap.add_argument('--split', default='test', choices=['test', 'train'])
    ap.add_argument('--image-dir', default=None)
    ap.add_argument('--list', default=None)
    ap.add_argument('--restore-pseudocolor', action='store_true')
    ap.add_argument('--only-pseudocolor', action='store_true',
                    help='搭配 --restore-pseudocolor：只推論並輸出被還原的偽色影像（提交所用的 raw_IR_{seg,obb}_norm.json 就是這樣，測試集 200 張）')
    ap.add_argument('--stage-dir', default='work/ir_restored')
    ap.add_argument('--with-contour', action='store_true')
    ap.add_argument('--conf', type=float, default=0.1)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--max-det', type=int, default=300)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0', help="'0' 或 'cpu'")
    ap.add_argument('--half', action='store_true', help='FP16（GPU 上提交所用的設定；CPU 請不要加）')
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit', type=int, default=0, help='只推論排序後的前 N 張（冒煙測試用；0 為全部）')
    ap.add_argument('--timing-json', default=None, help='把推論秒數與 GPU 峰值記憶體累加寫入這個 JSON（common/gpu_timing.py）')
    a = ap.parse_args()

    image_dir = a.image_dir or f'data/{a.split}/{a.modality}/image'
    names = list_images(image_dir, a.list)
    if a.limit:
        names = names[:a.limit]
    src_dir = image_dir
    if a.restore_pseudocolor:
        if a.modality != 'IR':
            raise SystemExit('--restore-pseudocolor 只用於 IR')
        src_dir, restored = stage_ir(image_dir, names, f'{a.stage_dir}/{a.modality}')
        if a.only_pseudocolor:
            names = restored
    out_path = a.out or f'outputs/raw/raw_{a.split}_{a.modality}_{a.task}_{a.imgsz}.json'

    from ultralytics import YOLO
    from common.gpu_timing import InferTimer
    model = YOLO(a.weights)
    res = {}
    t0 = time.time()
    timer = InferTimer(a.timing_json, tag=f'{a.modality}_{a.task}_{a.imgsz}' + ('_restored' if a.restore_pseudocolor else ''),
                       batch=a.batch, half=a.half, imgsz=a.imgsz, device=a.device,
                       extra=dict(weights=os.path.basename(a.weights), with_contour=a.with_contour, conf=a.conf,
                              only_pseudocolor=a.only_pseudocolor, out=os.path.basename(out_path)))
    timer.start()
    for i in range(0, len(names), a.batch):
        ch = names[i:i + a.batch]
        rs = model.predict([f'{src_dir}/{n}' for n in ch], imgsz=a.imgsz, conf=a.conf, iou=a.iou, agnostic_nms=True,
                           retina_masks=True, device=a.device, half=a.half, max_det=a.max_det, verbose=False)
        for n, r in zip(ch, rs):
            res[f'{a.split}/{a.modality}/image/{n}'] = result_to_dets(r, a.task, a.with_contour)
    timer.stop(len(names))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(res, open(out_path, 'w'))
    print(f'[infer] {a.modality}_{a.task}_{a.imgsz}: {len(res)} images, '
          f'{sum(len(v) for v in res.values())} dets, {time.time() - t0:.0f}s -> {out_path}')


if __name__ == '__main__':
    main()
