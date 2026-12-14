# -*- coding: utf-8 -*-
"""EO crack 遮罩 -> 對到「同一片模組」-> 取該模組的 v3 四邊形，得到提交檔的 crack 物件（54 個）。

步驟（原程式：EO 裂痕流程的評估與組檔程式中的 assign() 與 crack 段（不隨包））：
  1. 讀 crack 偵測器的原始輸出（crack_raw_1280.json，每個遮罩有 conf 與輪廓 pts）。
  2. 每個遮罩與同一張影像的每片模組（v2 四邊形）算 IoU；IoU >= 0.3 且最大者，視為該模組的 crack，模組分數 = 對到它的遮罩的最高 conf。
  3. 模組分數 >= 0.7 的模組判為 crack；其 points 換成同序號的 v3 四邊形（外包四邊形）。
  4. reason 用固定的 crack 句（見 README「根因文字」一節）。
輸入：assets/raw_detections/crack_raw_1280.json（或 detection/crack/infer_crack.py 重新推論的結果）、
      work/geometry/eo_modules_v2.json、eo_modules_v3.json（detection/geometry/build_eo_modules.py 的輸出）。
輸出：work/intermediate/crack54.json，格式 {影像 key: [{"label": "crack", "points": [[x,y]x4], "reason": "..."}]}。
用法：python detection/geometry/crack_from_modules.py [--raw ...] [--v2 ...] [--v3 ...] [--out ...] [--thr 0.7]
"""
import argparse, json, os


def to_polygon(points):
    from shapely.geometry import Polygon
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if len(pts) < 3:
        return None
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return None if p.is_empty or p.area <= 0 else p


def iou(a, b):
    if a is None or b is None or not a.intersects(b):
        return 0.0
    i = a.intersection(b).area
    return i / (a.area + b.area - i)


CRACK_SENTENCE = "模組面板破裂，導電結構受損。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="assets/raw_detections/crack_raw_1280.json")
    ap.add_argument("--v2", default="work/geometry/eo_modules_v2.json")
    ap.add_argument("--v3", default="work/geometry/eo_modules_v3.json")
    ap.add_argument("--out", default="work/intermediate/crack54.json")
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--assign-iou", type=float, default=0.3)
    a = ap.parse_args()
    raw = json.load(open(a.raw)); m2 = json.load(open(a.v2)); m3 = json.load(open(a.v3))
    score = {}
    for k in m2:
        if "/EO/" not in k:
            continue
        mp = [to_polygon(q) for q in m2[k]]
        for o in raw.get(k, []):
            p = to_polygon(o["pts"])
            best, bi = 0.0, -1
            for i, q in enumerate(mp):
                v = iou(p, q)
                if v > best:
                    best, bi = v, i
            if best >= a.assign_iou:
                score[(k, bi)] = max(score.get((k, bi), 0), o["conf"])
    out = {}
    for (k, i) in sorted(kk for kk, v in score.items() if v >= a.thr):
        out.setdefault(k, []).append({"label": "crack", "points": [[float(x), float(y)] for x, y in m3[k][i]], "reason": CRACK_SENTENCE})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False)
    print("crack objects", sum(len(v) for v in out.values()), "images", len(out))


if __name__ == "__main__":
    main()
