# -*- coding: utf-8 -*-
"""本地評分器（模擬 AI CUP 2026 太陽能板瑕疵檢測；官方 evaluation kit 未公布，以下全是假設）。

預測檔格式同 make_submission.py：{ "train/EO/image/train_0001.jpg": [{label, points, reason}, ...], ... }。
points 只有 2 點時，視為對角矩形，展開為 (x0,y0),(x1,y0),(x1,y1),(x0,y1)。

評分假設
--------
1. 每張圖、每個類別各自配對：Hungarian（scipy linear_sum_assignment），代價 = IoU 只計 >= thr 的配對
   （低於 thr 的配對權重 0），所以最大化「達門檻配對的 IoU 總和」。IoU 為 shapely polygon IoU，
   無效（自交）polygon 用 buffer(0) 修正。IoU >= thr 為 TP；多出的預測為 FP；沒配到的 GT 為 FN。
   thr 同時報 0.5 與 0.75。
2. F1_loc（瑕疵定位 F1）= 把 solar_panel、crack、hotspot 全部類別累計 TP/FP/FN 後的 micro F1
   （所有 label 一起算；這是假設，官方可能只算瑕疵或含 Normal 權重不同）。
   另外報：每類 P/R/F1、macro F1（各類 F1 的平均；該範圍內有 GT 或預測的類別才算）、
   defect micro F1（只含 crack/hotspot）。EO、IR 分開，ALL = EO 與 IR 的計數合併。
3. F1_text（文字分數，假設）。只看「配對成功（TP）的 crack/hotspot」，其 BERTScore F1
   （bert-score 0.3.12, bert-base-chinese 第 8 層, lang='zh', 不 rescale, CPU）：
     - text_mode='f1like'（預設）：F1_text = sum(TP 的 BERTScore) / ((預測瑕疵數 + GT 瑕疵數) / 2)
       （未配對的預測與 GT 都算 0 分；BERTScore 全為 1 時等於瑕疵 F1）。
     - text_mode='mean_x_f1'：F1_text = mean(TP 的 BERTScore) × defect micro F1
       （「配對成功實例的平均 × 瑕疵定位 F1」）。
   兩種都會輸出（text_f1like、text_mean_x_f1），另附 text_mean（單純平均）；total 用 text_mode 選的那個。
   沒有任何 TP 時 mean 記 0。--no-text 時 F1_text 記 0，total 無意義（只印 loc）。
4. total = 0.7 × F1_loc + 0.3 × F1_text。
5. 空預測、缺少的 key：視為該圖沒有預測。預測中多出、不在評分範圍的 key 會被忽略。

CLI：python tools/local_eval.py --pred pred.json --gt-split val --fold 0 [--no-text]
     --gt-split val 取 fold==k 的影像；train 取其餘；all 取全部。
sanity：--pred-from-gt identity|minarearect 由 GT 產生預測（minarearect = OBB 方案上限）。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CLASSES = ('solar_panel', 'hotspot', 'crack')
DEFECTS = ('hotspot', 'crack')
THRS = (0.5, 0.75)
MODS = ('EO', 'IR')


# ----------------------------------------------------------------- geometry
def expand_points(points):
    """2 點 -> 對角矩形 4 點；其餘原樣回傳 float list。"""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (xa, ya), (xb, yb) = pts
        x0, x1 = min(xa, xb), max(xa, xb)
        y0, y1 = min(ya, yb), max(ya, yb)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return pts


def make_polygon(points):
    from shapely.geometry import Polygon
    pts = expand_points(points)
    if len(pts) < 3:
        return Polygon()
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return p
    except Exception:
        return Polygon()


def iou_matrix(pred_polys, gt_polys):
    M = np.zeros((len(pred_polys), len(gt_polys)))
    for i, a in enumerate(pred_polys):
        if a.is_empty or a.area <= 0:
            continue
        for j, b in enumerate(gt_polys):
            if b.is_empty or b.area <= 0:
                continue
            if not a.intersects(b):
                continue
            inter = a.intersection(b).area
            u = a.area + b.area - inter
            M[i, j] = inter / u if u > 0 else 0.0
    return M


def match(M, thr):
    """回傳 [(pred_idx, gt_idx, iou)]，只含 IoU >= thr 的配對。"""
    from scipy.optimize import linear_sum_assignment
    if M.size == 0:
        return []
    W = np.where(M >= thr, M, 0.0)
    r, c = linear_sum_assignment(-W)
    return [(int(i), int(j), float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= thr and W[i, j] > 0]


# ----------------------------------------------------------------- IO
def modality(key):
    return 'EO' if '/EO/' in key else 'IR'


def key_of(mod, stem, split='train'):
    return f'{split}/{mod}/image/{stem}.jpg'


def load_gt(keys, data_dir=DATA):
    """keys: 'train/EO/image/train_0001.jpg' -> {key: [{label, points, reason}]}（labelme JSON）。"""
    gt = {}
    for k in keys:
        sp, mod, _, fn = k.split('/')
        d = json.load(open(os.path.join(data_dir, sp, mod, 'label', fn[:-4] + '.json'), encoding='utf-8'))
        gt[k] = [{'label': s['label'], 'points': s['points'], 'reason': s.get('reason') or ''}
                 for s in d['shapes'] if s['label'] in CLASSES]
    return gt


def fold_keys(fold, split, folds_csv=None):
    import pandas as pd
    df = pd.read_csv(folds_csv or os.path.join(DATA, 'splits', 'folds.csv'))
    if split == 'val':
        df = df[df.fold == fold]
    elif split == 'train':
        df = df[df.fold != fold]
    return [key_of(m, s) for s in df.stem for m in MODS]


# ----------------------------------------------------------------- text
_BERT = {}


def bert_f1(cands, refs):
    """bert-score F1（bert-base-chinese, lang='zh'）；HF_HOME 預設 work/hf。"""
    os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'work', 'hf'))
    if 'sc' not in _BERT:
        from bert_score import BERTScorer
        _BERT['sc'] = BERTScorer(lang='zh', device='cpu', batch_size=64)
    if not cands:
        return []
    _, _, F = _BERT['sc'].score(list(cands), list(refs))
    return [float(x) for x in F]


# ----------------------------------------------------------------- core
def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _summ(cnt, text_pairs, use_text, text_mode, bert_fn):
    """cnt: {cls: [tp, fp, fn]}；text_pairs: [(pred_reason, gt_reason)] 為 TP 的瑕疵。"""
    out = {'classes': {}}
    f1s = []
    for c in CLASSES:
        tp, fp, fn = cnt.get(c, [0, 0, 0])
        if tp + fp + fn == 0:
            continue
        p, r, f = _f1(tp, fp, fn)
        out['classes'][c] = dict(tp=tp, fp=fp, fn=fn, P=p, R=r, F1=f)
        f1s.append(f)
    T = [sum(cnt.get(c, [0, 0, 0])[i] for c in CLASSES) for i in range(3)]
    out['micro'] = dict(zip(('tp', 'fp', 'fn'), T))
    out['micro'].update(zip(('P', 'R', 'F1'), _f1(*T)))
    out['macro_F1'] = float(np.mean(f1s)) if f1s else 0.0
    D = [sum(cnt.get(c, [0, 0, 0])[i] for c in DEFECTS) for i in range(3)]
    dP, dR, dF = _f1(*D)
    out['defect_micro'] = dict(tp=D[0], fp=D[1], fn=D[2], P=dP, R=dR, F1=dF)
    F1_loc = out['micro']['F1']
    out['F1_loc'] = F1_loc
    if use_text:
        scores = bert_fn([a for a, _ in text_pairs], [b for _, b in text_pairs]) if text_pairs else []
        s = float(sum(scores))
        n_pred, n_gt = D[0] + D[1], D[0] + D[2]
        t_like = s / ((n_pred + n_gt) / 2) if n_pred + n_gt else 0.0
        t_mean = s / len(scores) if scores else 0.0
        t_prod = t_mean * dF
        out.update(text_mean=t_mean, text_f1like=t_like, text_mean_x_f1=t_prod)
        ft = t_like if text_mode == 'f1like' else t_prod
        out['F1_text'] = ft
        out['total'] = 0.7 * F1_loc + 0.3 * ft
    else:
        out['F1_text'] = None
        out['total'] = None
    return out


def evaluate(preds, gts, thrs=THRS, use_text=True, text_mode='f1like', bert_fn=None):
    """preds/gts: {key: [{label, points, reason?}]}。評分範圍 = gts 的 key。
    回傳 {thr: {'EO':…, 'IR':…, 'ALL':…}}。"""
    bert_fn = bert_fn or bert_f1
    res = {}
    for thr in thrs:
        cnt = {m: {} for m in MODS}
        txt = {m: [] for m in MODS}
        for key, gobjs in gts.items():
            m = modality(key)
            pobjs = preds.get(key) or []
            for c in CLASSES:
                G = [o for o in gobjs if o['label'] == c]
                Pp = [o for o in pobjs if o.get('label') == c]
                if not G and not Pp:
                    continue
                M = iou_matrix([make_polygon(o['points']) for o in Pp], [make_polygon(o['points']) for o in G])
                mt = match(M, thr)
                tp = len(mt)
                v = cnt[m].setdefault(c, [0, 0, 0])
                v[0] += tp
                v[1] += len(Pp) - tp
                v[2] += len(G) - tp
                if c in DEFECTS:
                    for i, j, _ in mt:
                        txt[m].append((str(Pp[i].get('reason') or ''), str(G[j].get('reason') or '')))
        allc = {}
        for m in MODS:
            for c, v in cnt[m].items():
                a = allc.setdefault(c, [0, 0, 0])
                for i in range(3):
                    a[i] += v[i]
        # BERT 對每個 (cand, ref) 去重後只算一次
        cache = {}

        def fn(cands, refs, _cache=cache):
            need = sorted({(a, b) for a, b in zip(cands, refs) if (a, b) not in _cache})
            need_ok = [(a, b) for a, b in need if a.strip() and b.strip()]
            for a, b in need:
                if not (a.strip() and b.strip()):
                    _cache[(a, b)] = 0.0  # 空 reason 記 0 分
            if need_ok:
                for (a, b), s in zip(need_ok, bert_fn([a for a, _ in need_ok], [b for _, b in need_ok])):
                    _cache[(a, b)] = s
            return [_cache[(a, b)] for a, b in zip(cands, refs)]
        res[thr] = {m: _summ(cnt[m], txt[m], use_text, text_mode, fn) for m in MODS}
        res[thr]['ALL'] = _summ(allc, txt['EO'] + txt['IR'], use_text, text_mode, fn)
    return res


# ----------------------------------------------------------------- TIoU (opt-in, --metric tiou)
def _clean(poly):
    return poly if (poly is not None and not poly.is_empty and poly.area > 0) else None


def tiou_pair(D, G, others, tol=0.0):
    """Liu et al., CVPR 2019 (arXiv 1904.00813) Eq.10-15 的單一配對版本。
    D=預測 polygon、G=GT polygon、others=同圖其他 GT polygon 列表。回傳 (iou, tiou_recall, tiou_precision)。
      f(Ct) = 1 - Ct/A(G)，Ct = A(G) - A(D∩G)；若 Ct/A(G) <= tol 則 f=1（官方參考碼 tol=0.01，論文式 tol=0）
      f(Ot) = 1 - Ot/A(D)，Ot = A( ∪_n [ (G_n∩D) - (G_n∩D∩G) ] )，同 tol 規則
      TIoU_R = A(D∩G)·f(Ct)/A(D∪G)；TIoU_P = A(D∩G)·f(Ot)/A(D∪G)
    """
    from shapely.ops import unary_union
    inter = D.intersection(G).area
    uni = D.area + G.area - inter
    if uni <= 0 or inter <= 0:
        return 0.0, 0.0, 0.0
    iou = inter / uni
    x = (G.area - inter) / G.area
    fc = 1.0 if x <= tol else 1.0 - x
    parts = []
    for o in others:
        if o.intersects(D):
            piece = o.intersection(D).difference(G)
            if not piece.is_empty and piece.area > 1e-10:
                parts.append(piece)
    ot = unary_union(parts).area if parts else 0.0
    y = ot / D.area
    fo = 1.0 if y <= tol else 1.0 - y
    return iou, iou * fc, iou * fo


def evaluate_tiou(preds, gts, thr=0.5, ot_scope='class', tol=0.0):
    """TIoU 版 F1（只有定位，不含文字）。配對沿用本檔 Hungarian（IoU>=thr）；
    Recall = sum(TIoU_R of matched)/N_gt，Precision = sum(TIoU_P of matched)/N_pred（論文 Eq.21-22），F1 = 調和平均。
    ot_scope: 'class' 只拿同類 GT 當 outlier（推論：官方可能分類別評分）；'all' 同圖所有類別 GT（參考碼把整張圖 GT 都算）。
    回傳 {scope: {cls: dict(n_gt,n_pred,tp,R,P,F1,mean_iou,mean_tiou_r,mean_tiou_p)}}，scope = EO/IR/ALL，
    且每個 scope 有 'macro_F1'（類別 F1 平均）。ALL 的每類 = EO、IR 該類累計後再算。"""
    acc = {m: {} for m in MODS}
    for key, gobjs in gts.items():
        m = modality(key)
        pobjs = preds.get(key) or []
        gpolys_all = [(o['label'], make_polygon(o['points'])) for o in gobjs]
        for c in CLASSES:
            Gi = [i for i, (l, _) in enumerate(gpolys_all) if l == c]
            Pp = [o for o in pobjs if o.get('label') == c]
            if not Gi and not Pp:
                continue
            G = [gpolys_all[i][1] for i in Gi]
            P = [make_polygon(o['points']) for o in Pp]
            M = iou_matrix(P, G)
            a = acc[m].setdefault(c, dict(n_gt=0, n_pred=0, tp=0, iou=0.0, tr=0.0, tp_=0.0))
            a['n_gt'] += len(G)
            a['n_pred'] += len(Pp)
            for i, j, iou in match(M, thr):
                if ot_scope == 'all':
                    oth = [g for k, (l, g) in enumerate(gpolys_all) if k != Gi[j] and not g.is_empty]
                else:
                    oth = [g for k, g in zip(Gi, G) if k != Gi[j]]
                oth = [g for g in oth if _clean(g) is not None]
                _, tr, tp_ = tiou_pair(P[i], G[j], oth, tol)
                a['tp'] += 1
                a['iou'] += iou
                a['tr'] += tr
                a['tp_'] += tp_
    allm = {}
    for m in MODS:
        for c, a in acc[m].items():
            b = allm.setdefault(c, dict(n_gt=0, n_pred=0, tp=0, iou=0.0, tr=0.0, tp_=0.0))
            for k in b:
                b[k] += a[k]
    out = {}
    for scope, A in (('EO', acc['EO']), ('IR', acc['IR']), ('ALL', allm)):
        r = {}
        for c, a in A.items():
            R = a['tr'] / a['n_gt'] if a['n_gt'] else 0.0
            Pr = a['tp_'] / a['n_pred'] if a['n_pred'] else 0.0
            F = 2 * R * Pr / (R + Pr) if R + Pr else 0.0
            t = a['tp'] or 1
            r[c] = dict(n_gt=a['n_gt'], n_pred=a['n_pred'], tp=a['tp'], R=R, P=Pr, F1=F,
                        mean_iou=a['iou'] / t, mean_tiou_r=a['tr'] / t, mean_tiou_p=a['tp_'] / t)
        r['macro_F1'] = float(np.mean([v['F1'] for k, v in r.items()])) if r else 0.0
        out[scope] = r
    return out


def format_tiou_report(res):
    L = []
    for scope in ('EO', 'IR', 'ALL'):
        L.append(f'[{scope}]')
        for c, v in res[scope].items():
            if c == 'macro_F1':
                continue
            L.append(f"  {c:12s} GT={v['n_gt']:5d} pred={v['n_pred']:5d} TP={v['tp']:5d}  TIoU-R={v['R']:.4f} TIoU-P={v['P']:.4f} "
                     f"F1_TIoU={v['F1']:.4f}  meanIoU={v['mean_iou']:.4f}")
        L.append(f"  macro F1_TIoU={res[scope]['macro_F1']:.4f}")
    return '\n'.join(L)


# ----------------------------------------------------------------- 官方定位分數（--metric official，evalkit README 第 5 節）
def match_greedy(M, thr=0.5):
    """README 第 6 節：IoU>=thr 的 (GT,預測) 依 IoU 降序（同分先 GT 序、再預測序）貪婪一對一。
    M 形狀 (n_pred, n_gt)；回傳 [(pred_idx, gt_idx, iou)]。（舊 match() 是 Hungarian，兩者可能不同。）"""
    cand = [(-float(M[i, j]), j, i) for i in range(M.shape[0]) for j in range(M.shape[1]) if M[i, j] >= thr]
    cand.sort()
    up, ug, out = set(), set(), []
    for nv, j, i in cand:
        if i in up or j in ug:
            continue
        up.add(i)
        ug.add(j)
        out.append((i, j, -nv))
    return out


def official_class_image(P, G):
    """單張圖單一類別：P、G 為 shapely polygon 列表（順序即提交/標註順序）。
    回傳 (sum_r, sum_s)。無效（空/面積 0）多邊形不重疊任何物件，s=r=0。"""
    from shapely.ops import unary_union
    ok = lambda q: q is not None and not q.is_empty and q.area > 0
    I = np.zeros((len(P), len(G)))
    for i, a in enumerate(P):
        if not ok(a):
            continue
        for j, b in enumerate(G):
            if ok(b) and a.intersects(b):
                I[i, j] = a.intersection(b).area
    sum_r = 0.0
    for j, g in enumerate(G):
        if not ok(g) or len(P) == 0 or I[:, j].max() <= 0:
            continue
        i = int(np.argmax(I[:, j]))  # argmax 同分取第一個 = 提交檔較前
        inter = I[i, j]
        sum_r += inter / (P[i].area + g.area - inter) * (inter / g.area)
    s = np.zeros(len(P))
    tgt = [-1] * len(P)
    for i, p in enumerate(P):
        if not ok(p) or len(G) == 0 or I[i].max() <= 0:
            continue
        j = int(np.argmax(I[i]))
        tgt[i] = j
        inter = I[i, j]
        iou = inter / (p.area + G[j].area - inter)
        others = [G[k].intersection(p) for k in range(len(G)) if k != j and I[i, k] > 0]
        o = 0.0
        if others:
            o = unary_union(others).difference(G[j]).area / p.area
        s[i] = iou * (1 - o)
    best = {}
    for i, j in enumerate(tgt):
        if j < 0:
            continue
        if j not in best or s[i] > s[best[j]]:  # 嚴格大於 -> 同分保留較前
            best[j] = i
    keep = set(best.values())
    for i in range(len(P)):
        if tgt[i] >= 0 and i not in keep:
            s[i] = 0.0
    return sum_r, float(s.sum())


def evaluate_official(preds, gts):
    """官方 F1_TIoU（README 第 5 節）。分母為整個資料集總數。
    回傳 {scope: {cls: dict(n_gt,n_pred,R,P,F1), 'F1_TIoU': 有GT或有預測的類別 F1 平均}}，scope=EO/IR/ALL。"""
    acc = {m: {} for m in MODS}
    for key, gobjs in gts.items():
        m = modality(key)
        pobjs = preds.get(key) or []
        for c in CLASSES:
            Gs = [make_polygon(o['points']) for o in gobjs if o['label'] == c]
            Ps = [make_polygon(o['points']) for o in pobjs if o.get('label') == c]
            if not Gs and not Ps:
                continue
            a = acc[m].setdefault(c, dict(n_gt=0, n_pred=0, sr=0.0, sp=0.0))
            sr, sp = official_class_image(Ps, Gs)
            a['n_gt'] += len(Gs)
            a['n_pred'] += len(Ps)
            a['sr'] += sr
            a['sp'] += sp
    allm = {}
    for m in MODS:
        for c, a in acc[m].items():
            b = allm.setdefault(c, dict(n_gt=0, n_pred=0, sr=0.0, sp=0.0))
            for k in b:
                b[k] += a[k]
    out = {}
    for scope, A in (('EO', acc['EO']), ('IR', acc['IR']), ('ALL', allm)):
        r = {}
        for c, a in A.items():
            R = a['sr'] / a['n_gt'] if a['n_gt'] else 0.0
            Pr = a['sp'] / a['n_pred'] if a['n_pred'] else 0.0
            r[c] = dict(n_gt=a['n_gt'], n_pred=a['n_pred'], R=R, P=Pr, F1=2 * R * Pr / (R + Pr) if R + Pr else 0.0)
        r['F1_TIoU'] = float(np.mean([v['F1'] for v in r.values()])) if r else 0.0
        out[scope] = r
    return out


def format_official_report(res):
    L = []
    for scope in ('EO', 'IR', 'ALL'):
        L.append(f'[{scope}]')
        for c, v in res[scope].items():
            if c == 'F1_TIoU':
                continue
            L.append(f"  {c:12s} GT={v['n_gt']:5d} pred={v['n_pred']:5d}  R={v['R']:.4f} P={v['P']:.4f} F1_{c}={v['F1']:.4f}")
        L.append(f"  F1_TIoU={res[scope]['F1_TIoU']:.4f}")
    return '\n'.join(L)


# ----------------------------------------------------------------- sanity helpers
def preds_from_gt(gts, mode='identity'):
    import cv2
    out = {}
    for k, objs in gts.items():
        o2 = []
        for o in objs:
            pts = expand_points(o['points'])
            if mode == 'minarearect' and len(pts) >= 3:
                pts = cv2.boxPoints(cv2.minAreaRect(np.array(pts, np.float32))).tolist()
            o2.append({'label': o['label'], 'points': [list(p) for p in pts], 'reason': o.get('reason', '')})
        out[k] = o2
    return out


# ----------------------------------------------------------------- report
def format_report(res, text_mode='f1like'):
    L = []
    for thr, R in res.items():
        L.append(f'\n=== IoU >= {thr} ===')
        for scope in ('EO', 'IR', 'ALL'):
            r = R[scope]
            L.append(f'[{scope}]')
            for c, v in r['classes'].items():
                L.append(f"  {c:12s} TP={v['tp']:5d} FP={v['fp']:5d} FN={v['fn']:5d}  P={v['P']:.4f} R={v['R']:.4f} F1={v['F1']:.4f}")
            m = r['micro']
            L.append(f"  micro F1={m['F1']:.4f} (P={m['P']:.4f} R={m['R']:.4f})  macro F1={r['macro_F1']:.4f}  defect-micro F1={r['defect_micro']['F1']:.4f}")
            if r['F1_text'] is not None:
                L.append(f"  text[{text_mode}]={r['F1_text']:.4f}  (f1like={r['text_f1like']:.4f}, mean_x_f1={r['text_mean_x_f1']:.4f}, mean={r['text_mean']:.4f})"
                         f"  total=0.7*{r['F1_loc']:.4f}+0.3*{r['F1_text']:.4f}={r['total']:.4f}")
            else:
                L.append(f"  F1_loc={r['F1_loc']:.4f} (--no-text)")
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', help='預測 JSON（與 --pred-from-gt 擇一）')
    ap.add_argument('--pred-from-gt', choices=['identity', 'minarearect'])
    ap.add_argument('--gt-split', choices=['val', 'train', 'all'], default='val')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--folds-csv')
    ap.add_argument('--no-text', action='store_true')
    ap.add_argument('--text-mode', choices=['f1like', 'mean_x_f1'], default='f1like')
    ap.add_argument('--json-out')
    ap.add_argument('--metric', choices=['iou', 'tiou', 'official'], default='iou', help='official: evalkit 第 5 節官方定位分數；tiou: Tightness-aware IoU F1（僅定位，見 evaluate_tiou）')
    ap.add_argument('--tiou-ot-scope', choices=['class', 'all'], default='class')
    ap.add_argument('--tiou-tol', type=float, default=0.0, help='f(Ct)/f(Ot) 容忍度；論文式 0，官方參考碼 0.01')
    a = ap.parse_args()
    keys = fold_keys(a.fold, a.gt_split, a.folds_csv)
    gts = load_gt(keys)
    if a.pred_from_gt:
        preds = preds_from_gt(gts, a.pred_from_gt)
    elif a.pred:
        preds = json.load(open(a.pred, encoding='utf-8'))
        extra = [k for k in preds if k not in gts]
        if extra:
            print(f'注意：{len(extra)} 個預測 key 不在評分範圍，已忽略（例如 {extra[0]}）', file=sys.stderr)
    else:
        ap.error('需要 --pred 或 --pred-from-gt')
    if a.metric == 'official':
        print(f'影像數 {len(gts)}（fold={a.fold}, split={a.gt_split}）官方定位分數（README 第 5 節）')
        r = evaluate_official(preds, gts)
        print(format_official_report(r))
        if a.json_out:
            json.dump(r, open(a.json_out, 'w'), indent=1)
        return
    if a.metric == 'tiou':
        print(f'影像數 {len(gts)}（fold={a.fold}, split={a.gt_split}）TIoU scope={a.tiou_ot_scope} tol={a.tiou_tol}')
        r = evaluate_tiou(preds, gts, 0.5, a.tiou_ot_scope, a.tiou_tol)
        print(format_tiou_report(r))
        if a.json_out:
            json.dump(r, open(a.json_out, 'w'), indent=1)
        return
    res = evaluate(preds, gts, use_text=not a.no_text, text_mode=a.text_mode)
    print(f'影像數 {len(gts)}（fold={a.fold}, split={a.gt_split}）')
    print(format_report(res, a.text_mode))
    if a.json_out:
        json.dump({str(k): v for k, v in res.items()}, open(a.json_out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
