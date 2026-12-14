# -*- coding: utf-8 -*-
"""hotspot 排序分數的重新推論（入口 b 的階段 2）：用 weights/hotspot、weights/ranking 的權重對測試集 IR 模組 crop 推論。

做的事（--family 選一組或 all）
  cls7   七成員 hotspot 分類器 b、c、d、cnx112、dino、dinob、vits（各 2 個 seed，共 14 個）；crop 取自 sub03_hs_C 的 IR 物件（--polys-cls），
         輸出 test_logits_<name>.npy（形狀 (2, N)）與 hotspot_ensemble_scores.csv（七成員 rank 平均）、hotspot_score_rankavg.csv（b、c 的 rank 平均）。
  ctx    上下文 CNN ctx_i_s0、ctx_i_s1（4 通道），輸出 context_cnn/ctx_i_s{0,1}/test_scores.parquet。
  cnnem  自訓 CNN（cnn_em）最終檔用到的三組共 80 個權重（base 20、softclean 30、S3 30），輸出 raw/s_<組>_<variant>_s<seed>_f<fold>.npy
         （27,536 個 crop 的 local_spot 機率）。聚合成 cnn_em 的分數表只做與 assets 的比對（見 --compare），不覆寫 assets。
  fuse   nnPU（PU15_s0、s1）與 RECT（RECT_s0、s1）四個模型，輸出 fuse_member_scores/<run>/test_scores.parquet。
輸入（PKG 根為工作目錄）
  --polys-cls   cls7 的 crop 多邊形（sub03_hs_C 的提交 JSON，預設 work/chain/sub03_hs_C.json）
  --pack        crop 包資料夾（ranking/cnn/build_crop_pack.py test 的輸出：test_crop.npy、test_img.npy、test_meta.parquet）
  --ctx-pack    ctx 包（ranking/cnn/build_ctx_pack.py test 的輸出：test_ctx.npy）
  --rect-pack   RECT 包（ranking/fuse/build_rect_pack.py test 的輸出：test_rect.npy）
  data/test/IR/image/（cls7 要讀影像切 crop，偽色先還原）
輸出  --out（預設 work/infer/scores_raw）；--timing-json 累加每個模型的推論秒數與 GPU 峰值記憶體（common/gpu_timing.py）
        work/infer/scores/ 與 work/infer/ranking/：與 assets/scores/、assets/ranking/ 同目錄結構的重算分數表（入口 b 的 build 階段逐檔取代 assets）
指令範例
  python ranking/infer_scores.py --family cls7 --half
  python ranking/infer_scores.py --family all
已知不確定性
  - 推論用 torch.autocast fp16（與原訓練腳本內的 predict 相同）；不同 GPU／版本的結果與原分數有 1e-3 級差異（比對結果在 README）。
  - cnn_em 的 80 個權重是重訓的（與原模型接近但不逐位元相同），S3 組差異較大（見 WEIGHTS.md 第 3 節）。
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
HC = os.path.join(PKG, 'training', 'hotspot_classifiers')
sys.path[:0] = [PKG, os.path.join(HC, 'src'), os.path.join(HC, 'cnn_em')]

MEMBERS = ['b', 'c', 'd', 'cnx112', 'dino', 'dinob', 'vits']
HEADS = ['local_spot', 'cell', 'diode', 'whole_hot', 'vegetation', 'shadow', 'crack_break', 'soiling', 'other_anomaly']


def load_sd(path):
    import torch
    d = torch.load(path, map_location='cpu')
    sd = d.get('state_dict', d) if isinstance(d, dict) else d
    meta = d.get('meta', {}) if isinstance(d, dict) else {}
    return {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, meta


def mk_timer(a, tag, **kw):
    from common.gpu_timing import InferTimer
    return InferTimer(a.timing_json, tag=tag, batch=kw.pop('batch', None), half=True, imgsz=kw.pop('imgsz', None), device='0', extra=kw)


# ------------------------------------------------------------------ cls7
def crop(im, pts, ext=0.15):
    import cv2
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(pts, np.float32))
    if w > h:
        w, h, ang = h, w, ang + 90
    w, h = w * (1 + ext), h * (1 + ext)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy
    return cv2.warpAffine(im, M, (max(int(round(w)), 2), max(int(round(h)), 2)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def build_cls_crops(polys_json, limit=0, S=112):
    """sub03_hs_C 的每個 IR solar_panel／hotspot 物件一個 112x112 灰階 crop（與 training/hotspot_classifiers/src/build_test_crops.py 相同做法）。"""
    import cv2
    from common.ir_normalize import normalize_bgr
    d = json.load(open(polys_json, encoding='utf-8'))
    imgs, key, idx, lab, col = [], [], [], [], []
    ks = sorted(x for x in d if x.startswith('test/IR/'))
    if limit:
        ks = ks[:limit]
    for k in ks:
        bgr, c = normalize_bgr(cv2.imread('data/' + k))
        g = bgr[..., 0]
        for i, o in enumerate(d[k]):
            if o['label'] not in ('solar_panel', 'hotspot'):
                continue
            im = crop(g, o['points'])
            imgs.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA if max(im.shape) > S else cv2.INTER_CUBIC))
            key.append(k); idx.append(i); lab.append(o['label']); col.append(c)
    return np.stack(imgs), np.array(key), np.array(idx), np.array(lab), np.array(col)


def run_cls7(a):
    import timm
    import torch
    import train_cnx as T
    import train_gen as G
    t0 = time.time()
    tst, key, idx, lab, col = build_cls_crops(a.polys_cls, a.limit)
    print(f'[cls7] {len(tst)} crops built in {time.time() - t0:.0f}s', flush=True)
    outd = os.path.join(a.out, 'cls7'); os.makedirs(outd, exist_ok=True)
    L = {}
    for name in MEMBERS:
        lg = []
        for sd in (0, 1):
            w = os.path.join(a.weights_hotspot, f'retrain_cls_{name}_s{sd}.pt')
            state, meta = load_sd(w)
            m = timm.create_model(meta['arch'], pretrained=False, num_classes=1, **meta.get('kwargs', {}))
            m.load_state_dict(state)
            m = m.cuda()
            tm = mk_timer(a, f'cls7_{name}_s{sd}', batch=512 if name in ('b', 'c', 'd') else 256, imgsz=meta.get('size', 128), weights=os.path.basename(w))
            tm.start()
            lg.append(T.predict(m, tst) if name in ('b', 'c', 'd') else G.predict(m, tst, meta['size']))
            tm.stop(len(tst))
            del m
            torch.cuda.empty_cache()
        L[name] = np.stack(lg)
        np.save(os.path.join(outd, f'test_logits_{name}.npy'), L[name])
    # 與 experiments 的集成相同：七成員各取兩 seed 平均 -> 只留 solar_panel 列 -> 各成員 rank（高分者 rank 小）平均，取負號
    from scipy.stats import rankdata
    pan = np.where(lab == 'solar_panel')[0]
    S = {n: L[n].mean(0)[pan] for n in MEMBERS}
    ens = -np.mean([rankdata(-S[n]) for n in MEMBERS], axis=0)
    base = pd.DataFrame(dict(image_key=key[pan], obj_idx=idx[pan], orig_label=lab[pan], is_color=col[pan].astype(bool)))
    sc = os.path.join(a.final_scores, 'scores'); os.makedirs(sc, exist_ok=True)
    d = base.copy(); d['score_ens'] = ens
    d.to_csv(os.path.join(sc, 'hotspot_ensemble_scores.csv'), index=False)
    d = base.copy(); d['score_b'] = S['b']; d['score_c'] = S['c']
    d['score_rankavg'] = -(rankdata(-S['b']) + rankdata(-S['c'])) / 2
    d.to_csv(os.path.join(sc, 'hotspot_score_rankavg.csv'), index=False)
    print('[cls7] done', flush=True)


# ------------------------------------------------------------------ ctx
def prep_ctx(xb):
    import torch
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=xb.device).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=xb.device).view(1, 3, 1, 1)
    x = torch.nn.functional.interpolate(xb.float() / 255.0, size=(128, 128), mode='bilinear', align_corners=False)
    img = (x[:, :1].repeat(1, 3, 1, 1) - MEAN) / STD
    return torch.cat([img, (x[:, 1:] > 0.5).float()], 1).contiguous(memory_format=torch.channels_last)


def predict_batches(model, arr, prep, bs=512):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(arr), bs):
            xb = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                out.append(torch.sigmoid(model(prep(xb)).float()).cpu())
    return torch.cat(out).numpy()


def run_ctx(a):
    import timm
    import torch
    arr = np.load(os.path.join(a.ctx_pack, 'test_ctx.npy'), mmap_mode='r')
    if a.limit:
        arr = arr[:a.limit]
    meta = pd.read_parquet(os.path.join(a.pack, 'test_meta.parquet')).sort_values('offset').reset_index(drop=True) if os.path.exists(os.path.join(a.pack, 'test_meta.parquet')) else None
    for sd in (0, 1):
        w = os.path.join(a.weights_hotspot, f'orig_ctx_i_s{sd}.pt')
        state, _ = load_sd(w)
        m = timm.create_model('convnext_tiny', pretrained=False, num_classes=9)
        old = m.stem[0]
        m.stem[0] = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
        m.load_state_dict(state)
        m = m.cuda().to(memory_format=torch.channels_last)
        tm = mk_timer(a, f'ctx_i_s{sd}', batch=512, imgsz=128, weights=os.path.basename(w))
        tm.start()
        P = predict_batches(m, arr, prep_ctx)
        tm.stop(len(arr))
        d = pd.DataFrame(P, columns=HEADS)
        if meta is not None and len(meta) >= len(d):
            d.insert(0, 'obj_idx', meta.obj_idx.values[:len(d)]); d.insert(0, 'image_key', meta.image_key.values[:len(d)])
        od = os.path.join(a.final_scores, 'scores', 'context_cnn', f'ctx_i_s{sd}'); os.makedirs(od, exist_ok=True)
        d.to_parquet(os.path.join(od, 'test_scores.parquet'), index=False)
        del m
        torch.cuda.empty_cache()
    print('[ctx] done', flush=True)


# ------------------------------------------------------------------ cnnem
def run_cnnem(a):
    import timm
    import torch
    import train_t4 as T4
    arrs = {n: np.load(os.path.join(a.pack, f'test_{n}.npy'), mmap_mode='r') for n in ('crop', 'img')}
    outd = os.path.join(a.out, 'cnnem_raw'); os.makedirs(outd, exist_ok=True)
    ws = sorted(glob.glob(os.path.join(a.weights_hotspot, 'retrain_cnnem_*.pt')))
    if a.limit_models:
        ws = ws[:a.limit_models]
    for w in ws:
        state, meta = load_sd(w)
        if meta['arch'] == 'tiny':
            m = timm.create_model('convnext_tiny', pretrained=False, num_classes=len(T4.HEADS))
        else:
            m = timm.create_model('convnext_small.in12k_ft_in1k', pretrained=False, num_classes=len(T4.HEADS))
        m.load_state_dict(state)
        m = m.cuda().to(memory_format=torch.channels_last)
        arr = arrs[meta['norm']]
        if a.limit:
            arr = arr[:a.limit]
        lt = meta['labtag']
        tm = mk_timer(a, f"cnnem_{lt}_{meta['variant']}_s{meta['seed']}_f{meta['fold']}", batch=512, imgsz=128, weights=os.path.basename(w), arch=meta['arch'])
        tm.start()
        S = T4.predict(m, arr)[:, 0]
        tm.stop(len(arr))
        np.save(os.path.join(outd, f"s_{lt}_{meta['variant']}_s{meta['seed']}_f{meta['fold']}.npy"), S.astype(np.float32))
        del m
        torch.cuda.empty_cache()
    print('[cnnem] done', flush=True)


# ------------------------------------------------------------------ fuse
def run_fuse(a):
    import timm
    import torch
    import train_t4 as T4
    for run, packf in (('PU15_s0', 'crop'), ('PU15_s1', 'crop'), ('RECT_s0', 'rect'), ('RECT_s1', 'rect')):
        fam = 'nnpu' if run.startswith('PU') else 'rect'
        w = os.path.join(a.weights_ranking, f'{fam}_{run}.pt')
        state, _ = load_sd(w)
        m = timm.create_model('convnext_tiny', pretrained=False, num_classes=len(T4.HEADS))
        m.load_state_dict(state)
        m = m.cuda().to(memory_format=torch.channels_last)
        arr = np.load(os.path.join(a.pack, 'test_crop.npy') if packf == 'crop' else os.path.join(a.rect_pack, 'test_rect.npy'), mmap_mode='r')
        if a.limit:
            arr = arr[:a.limit]
        tm = mk_timer(a, f'fuse_{run}', batch=512, imgsz=128, weights=os.path.basename(w))
        tm.start()
        P = T4.predict(m, arr)
        tm.stop(len(arr))
        d = pd.DataFrame(P, columns=T4.HEADS)
        meta = pd.read_parquet(os.path.join(a.pack, 'test_meta.parquet')).sort_values('offset').reset_index(drop=True)
        if len(meta) >= len(d):
            d.insert(0, 'obj_idx', meta.obj_idx.values[:len(d)]); d.insert(0, 'image_key', meta.image_key.values[:len(d)])
        od = os.path.join(a.final_scores, 'ranking', 'fuse_member_scores', run); os.makedirs(od, exist_ok=True)
        d.to_parquet(os.path.join(od, 'test_scores.parquet'), index=False)
        del m
        torch.cuda.empty_cache()
    print('[fuse] done', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', default='all', choices=['cls7', 'ctx', 'cnnem', 'fuse', 'all'])
    ap.add_argument('--polys-cls', default='work/chain/sub03_hs_C.json')
    ap.add_argument('--pack', default='work/ranking/crop_pack')
    ap.add_argument('--ctx-pack', default='work/ranking/ctx_pack')
    ap.add_argument('--rect-pack', default='work/ranking/rect_pack')
    ap.add_argument('--weights-hotspot', default='weights/hotspot')
    ap.add_argument('--weights-ranking', default='weights/ranking')
    ap.add_argument('--out', default='work/infer/scores_raw')
    ap.add_argument('--final-scores', default='work/infer', help='與 assets 同結構的重算分數表放在這個資料夾下的 scores/、ranking/')
    ap.add_argument('--timing-json', default='work/infer/timing_scores.json')
    ap.add_argument('--limit', type=int, default=0, help='只推論前 N 個 crop（冒煙測試；cls7 為前 N 張影像）')
    ap.add_argument('--limit-models', type=int, default=0, help='cnnem 只跑前 N 個權重（冒煙測試）')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fams = ['cls7', 'ctx', 'cnnem', 'fuse'] if a.family == 'all' else [a.family]
    for f in fams:
        {'cls7': run_cls7, 'ctx': run_ctx, 'cnnem': run_cnnem, 'fuse': run_fuse}[f](a)


if __name__ == '__main__':
    main()
