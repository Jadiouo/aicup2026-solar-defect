# -*- coding: utf-8 -*-
"""比較兩個提交檔（預設：新產生的檔 vs 正式提交檔），輸出差異統計。用於 GPU 重新推論後，估算與正式檔差多少。

統計內容：
  1. 逐位元是否相同（sha256）。
  2. 每個類別（solar_panel／hotspot／crack）的物件數與兩檔的差。
  3. 依「同影像、同類別、IoU 最大且 ≥ 0.5」做貪婪配對：配對率（以正式檔物件數為分母）、配對的 IoU 平均與中位數、IoU≥0.9 的比例。
  4. 配對成功的 hotspot／crack 物件，reason 是否相同的比例。
  5. 影像層級：物件數不同的影像數。
用法：python final/compare_with_official.py outputs/final_submission.json [--ref assets/reference/official_final_submission.json] [--json 輸出.json]
"""
import argparse, collections, hashlib, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

CLASSES = ('solar_panel', 'hotspot', 'crack')


def poly(pts):
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return p
    except Exception:
        return Polygon()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


def match_class(ref_objs, new_objs):
    """回傳 [(ref_idx, new_idx, iou)]；貪婪：依 IoU 由大到小配對，一對一。"""
    if not ref_objs or not new_objs:
        return []
    rp = [poly(o['points']) for o in ref_objs]; npoly = [poly(o['points']) for o in new_objs]
    tree = STRtree(npoly)
    cand = []
    for i, p in enumerate(rp):
        if p.is_empty:
            continue
        for j in tree.query(p):
            q = npoly[j]
            if q.is_empty:
                continue
            u = p.union(q).area
            iou = p.intersection(q).area / u if u > 0 else 0.0
            if iou >= 0.5:
                cand.append((iou, i, int(j)))
    cand.sort(reverse=True)
    used_r, used_n, out = set(), set(), []
    for iou, i, j in cand:
        if i in used_r or j in used_n:
            continue
        used_r.add(i); used_n.add(j); out.append((i, j, iou))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('candidate'); ap.add_argument('--ref', default='assets/reference/official_final_submission.json')
    ap.add_argument('--json', help='把統計另存成 JSON')
    a = ap.parse_args()
    same_bytes = sha(a.candidate) == sha(a.ref)
    cand = json.load(open(a.candidate, encoding='utf-8')); ref = json.load(open(a.ref, encoding='utf-8'))
    res = dict(identical_bytes=same_bytes, candidate_sha256=sha(a.candidate), reference_sha256=sha(a.ref))
    res['keys_only_in_candidate'] = len(set(cand) - set(ref)); res['keys_only_in_reference'] = len(set(ref) - set(cand))
    cnt_c = collections.Counter(o['label'] for v in cand.values() for o in v); cnt_r = collections.Counter(o['label'] for v in ref.values() for o in v)
    res['counts'] = {c: dict(candidate=cnt_c[c], reference=cnt_r[c], diff=cnt_c[c] - cnt_r[c]) for c in CLASSES}
    res['images_with_different_object_count'] = sum(1 for k in ref if k in cand and len(ref[k]) != len(cand[k]))
    per = {c: dict(ref=0, matched=0, ious=[], reason_same=0, reason_n=0) for c in CLASSES}
    for k in ref:
        if k not in cand:
            for o in ref[k]:
                per[o['label']]['ref'] += 1
            continue
        for c in CLASSES:
            ro = [o for o in ref[k] if o['label'] == c]; no = [o for o in cand[k] if o['label'] == c]
            per[c]['ref'] += len(ro)
            for i, j, iou in match_class(ro, no):
                per[c]['matched'] += 1; per[c]['ious'].append(iou)
                if c != 'solar_panel':
                    per[c]['reason_n'] += 1; per[c]['reason_same'] += ro[i].get('reason') == no[j].get('reason')
    res['matching'] = {}
    for c in CLASSES:
        p = per[c]; ious = np.array(p['ious']) if p['ious'] else np.array([0.0])
        res['matching'][c] = dict(reference_objects=p['ref'], matched_iou_ge_0_5=p['matched'], match_rate=round(p['matched'] / max(p['ref'], 1), 5),
                                  mean_iou=round(float(ious.mean()), 5), median_iou=round(float(np.median(ious)), 5),
                                  frac_iou_ge_0_9=round(float((ious >= 0.9).mean()), 5),
                                  frac_iou_ge_0_99=round(float((ious >= 0.99).mean()), 5), frac_iou_eq_1=round(float((ious >= 0.99999).mean()), 5),
                                  iou_quantiles={q: round(float(np.quantile(ious, q / 100)), 4) for q in (0, 1, 5, 25, 50)},
                                  n_matched_iou_lt_0_9=int((ious < 0.9).sum()),
                                  reason_same_rate=(round(p['reason_same'] / p['reason_n'], 5) if p['reason_n'] else None))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.json:
        json.dump(res, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
