# -*- coding: utf-8 -*-
"""把偽色（調色盤）紅外線影像還原成灰階，供偵測模型使用。

用途
    測試集 IR 有 200/696 張是偽色調色盤（紫 -> 品紅 -> 橘 -> 黃 -> 白，黑底），官方訓練集的 IR 全是灰階。
    本模組用「調色盤反查」把彩色 IR 還原成單通道純量（熱=亮，0-255），再複製成 3 通道；灰階圖原樣不動。
    調色盤與 matplotlib inferno 最接近但不相同，所以 LUT 是由測試集 200 張彩色圖自己的顏色統計出來的
    （pooled，Y 每一階取 RGB 中位數；只用影像、不用任何標籤），存在本資料夾的 ir_palette_lut.npy
    （256x3，index 0 = 黑 = 冷，255 = 近白 = 熱）。
    是否彩色：看「色度 max(R,G,B)-min(R,G,B) > 20 的像素比例」> 0.02（實測彩色圖 >= 0.18，灰階圖 = 0，
    中間沒有圖），不看檔名。

    注意：這是 common/ir_normalize.py 的複本（preprocess 自成一體用）。邏輯與比賽期間的 ir_normalize.py 相同，
    只多了 write 子指令的 --copy-gray 選項與 build-lut 的 --lut-out 選項。

輸入
    write      --src 含 *.jpg 的 IR 影像資料夾（例如 data/test/IR/image）
    build-lut  --images 同上（會自己挑出彩色圖來統計）

輸出
    write      --dst 資料夾：被還原的圖（JPEG quality 98）；加 --copy-gray 時，灰階圖也原樣放進去
               （偵測推論時可直接把 --dst 當 --image-dir，這就是「偽色還原後的 stage」）
    build-lut  覆寫（或用 --lut-out 另存）ir_palette_lut.npy

指令範例（以 PKG 根目錄為工作目錄）
    python preprocess/restore_ir_pseudocolor.py write --src data/test/IR/image \\
        --dst work/ir_restored/IR --copy-gray
    python preprocess/restore_ir_pseudocolor.py build-lut --images data/test/IR/image \\
        --lut-out work/ir_palette_lut_rebuilt.npy

程式內呼叫
    from restore_ir_pseudocolor import normalize_bgr, is_color

已知的不確定性
    - 重建出的 LUT 與隨附的 ir_palette_lut.npy 是否逐位元相同：未驗證（取樣用 numpy default_rng(0)，
      但與 numpy／opencv 版本有關）。要重現提交檔請直接用隨附的 LUT。
    - 還原後存 JPEG（quality 98）會有輕微壓縮誤差；提交所用的偵測是以這種 JPEG 為輸入。
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

LUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ir_palette_lut.npy')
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
    Y = np.rint(np.dot(P, [.299, .587, .114])).astype(int)
    lut = np.full((256, 3), np.nan)
    for y in range(256):
        m = Y == y
        if m.sum() >= 20:
            lut[y] = np.median(P[m], 0)
    idx = np.arange(256)
    ok = ~np.isnan(lut[:, 0])
    for c in range(3):
        lut[:, c] = np.interp(idx, idx[ok], lut[ok, c])
    k = np.ones(5) / 5  # 輕微平滑（不動端點）
    sm = np.stack([np.convolve(np.pad(lut[:, c], 2, mode='edge'), k, 'valid') for c in range(3)], 1)
    sm[0] = 0
    return sm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build-lut')
    b.add_argument('--images', required=True)
    b.add_argument('--lut-out', default=LUT_PATH, help='預設覆寫本資料夾的 ir_palette_lut.npy')
    w = sub.add_parser('write')
    w.add_argument('--src', required=True)
    w.add_argument('--dst', required=True)
    w.add_argument('--copy-gray', action='store_true', help='灰階圖也原樣複製到 --dst')
    a = ap.parse_args()
    if a.cmd == 'build-lut':
        fs = [f for f in sorted(glob.glob(a.images + '/*.jpg')) if is_color(cv2.imread(f))]
        os.makedirs(os.path.dirname(os.path.abspath(a.lut_out)), exist_ok=True)
        np.save(a.lut_out, build_lut(fs))
        print(len(fs), 'color images ->', a.lut_out)
    else:
        os.makedirs(a.dst, exist_ok=True)
        n = n_gray = 0
        for f in sorted(glob.glob(a.src + '/*.jpg')):
            im, c = normalize_bgr(cv2.imread(f))
            out = os.path.join(a.dst, os.path.basename(f))
            if c:
                cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, 98])
                n += 1
            elif a.copy_gray:
                shutil.copyfile(f, out)
                n_gray += 1
        print(n, 'restored,', n_gray, 'gray copied ->', a.dst)


if __name__ == '__main__':
    main()
