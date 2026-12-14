# -*- coding: utf-8 -*-
"""測試集 IR 有 200/696 張是偽色調色盤（紫->品紅->橘->黃->白，黑底），訓練 IR 全是灰階。
本模組把彩色 IR 用「調色盤反查」還原成單通道純量（熱=亮，0-255），再複製成 3 通道；灰階圖原樣不動。

調色盤：與 matplotlib inferno 最接近但不相同，所以 LUT 是由 200 張彩色圖
自己的顏色統計出來的（pooled，Y 每一階取 RGB 中位數），存在 assets/reference/ir_palette_lut.npy（256x3，index 0 = 黑 = 冷，255 = 近白 = 熱）。
重建：python common/ir_normalize.py build-lut --images data/test/IR/image
是否彩色：看「色度 max(R,G,B)-min(R,G,B) > 20 的像素比例」> 0.02（彩色圖 >= 0.18，灰階圖 = 0，中間沒有圖），不看檔名。

  from common.ir_normalize import normalize_bgr, is_color
  python common/ir_normalize.py write --src data/test/IR/image --dst work/ir_norm/test/IR/image   # 只輸出被還原的圖
"""
import argparse, glob, os
import numpy as np
import cv2

LUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'reference', 'ir_palette_lut.npy')
CHROMA_T, FRAC_T = 20, 0.02
_cache = {}


def color_fraction(bgr):
    im = bgr.astype(np.int16)
    return float(((im.max(2) - im.min(2)) > CHROMA_T).mean())


def is_color(bgr):
    return color_fraction(bgr) > FRAC_T


def _tree():
    if 'tree' not in _cache:
        from scipy.spatial import cKDTree
        _cache['lut'] = np.load(LUT_PATH)
        _cache['tree'] = cKDTree(_cache['lut'])
    return _cache['tree']


def decode(bgr):
    """彩色 BGR (H,W,3) -> uint8 (H,W) 純量，熱=亮。每個不同的顏色只查一次。"""
    rgb = bgr[..., ::-1].reshape(-1, 3)
    key = (rgb[:, 0].astype(np.int32) << 16) | (rgb[:, 1].astype(np.int32) << 8) | rgb[:, 2]
    u, inv = np.unique(key, return_inverse=True)
    ur = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], 1).astype(np.float64)
    _, idx = _tree().query(ur)
    return idx.astype(np.uint8)[inv].reshape(bgr.shape[:2])


def normalize_bgr(bgr):
    """回傳 (bgr3, was_color)。彩色 -> 還原後的 3 通道灰階；灰階 -> 原樣。"""
    if not is_color(bgr):
        return bgr, False
    g = decode(bgr)
    return np.repeat(g[..., None], 3, 2), True


def build_lut(files):
    rng = np.random.default_rng(0)
    P = []
    for f in files:
        a = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB).reshape(-1, 3)
        P.append(a[rng.choice(len(a), min(8000, len(a)), replace=False)])
    P = np.concatenate(P).astype(float)
    Y = np.rint(P @ [.299, .587, .114]).astype(int)
    lut = np.full((256, 3), np.nan)
    for y in range(256):
        m = Y == y
        if m.sum() >= 20:
            lut[y] = np.median(P[m], 0)
    idx = np.arange(256); ok = ~np.isnan(lut[:, 0])
    for c in range(3):
        lut[:, c] = np.interp(idx, idx[ok], lut[ok, c])
    k = np.ones(5) / 5  # 輕微平滑（不動端點）
    sm = np.stack([np.convolve(np.pad(lut[:, c], 2, mode='edge'), k, 'valid') for c in range(3)], 1)
    sm[0] = 0
    return sm


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build-lut'); b.add_argument('--images', required=True)
    w = sub.add_parser('write'); w.add_argument('--src', required=True); w.add_argument('--dst', required=True)
    a = ap.parse_args()
    if a.cmd == 'build-lut':
        fs = [f for f in sorted(glob.glob(a.images + '/*.jpg')) if is_color(cv2.imread(f))]
        np.save(LUT_PATH, build_lut(fs)); print(len(fs), 'color images ->', LUT_PATH)
    else:
        os.makedirs(a.dst, exist_ok=True); n = 0
        for f in sorted(glob.glob(a.src + '/*.jpg')):
            im, c = normalize_bgr(cv2.imread(f))
            if c:
                cv2.imwrite(os.path.join(a.dst, os.path.basename(f)), im, [cv2.IMWRITE_JPEG_QUALITY, 98]); n += 1
        print(n, 'restored ->', a.dst)


if __name__ == '__main__':
    main()
