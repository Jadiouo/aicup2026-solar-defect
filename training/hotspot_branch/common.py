"""共用函式（由比賽期間的 common.py 與 pal22.py 的色盤函式合併而成；函式本體逐字保留，只把路徑改成環境變數）。

環境變數（都是資料夾或檔案路徑，結尾斜線有無皆可）：
  HSB_TRAIN_IR    官方 train IR 資料夾，內含 image/、label/（train_XXXX.jpg 與同名 json）
  HSB_TEST_ROOT   含 test/IR/image/test_XXX.jpg 的根資料夾（即官方資料的 data/）
  HSB_PAL_OLD     舊擬合色盤 palette_fit.npy（256x3 float BGR）
  HSB_PAL_NEW     新擬合色盤 palette_fit22.npy（Y 分階中位數版）
"""
import os, json
import cv2, numpy as np
from scipy.spatial import cKDTree

CMAPS = {n: getattr(cv2, 'COLORMAP_' + n) for n in ['INFERNO', 'JET', 'TURBO', 'MAGMA', 'PLASMA', 'HOT', 'VIRIDIS', 'BONE', 'HSV', 'RAINBOW', 'PARULA', 'CIVIDIS', 'TWILIGHT']}
def lut(name):
    g = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(g, CMAPS[name]).reshape(256, 3)  # BGR

def _d(name):
    v = os.environ.get(name, '')
    return (v.rstrip('/') + '/') if v else ''
TR = _d('HSB_TRAIN_IR')
TEST_ROOT = _d('HSB_TEST_ROOT')
PAL_OLD = os.environ.get('HSB_PAL_OLD', '')
PAL_NEW = os.environ.get('HSB_PAL_NEW', '')

def load_shapes(fid):
    j = json.load(open(TR + 'label/%s.json' % fid))
    return [(s['label'], np.array(s['points'], np.float32), s.get('reason')) for s in j['shapes']]

# ---- v2: 舊擬合色盤（由 200 張 test 偽色圖擬合，弧長參數化 0-255）----
PAL_FIT = None
def lut_fit():
    global PAL_FIT
    if PAL_FIT is None: PAL_FIT = np.load(PAL_OLD)  # 256x3 float BGR
    return PAL_FIT
_tree_fit = None
def pseudo_to_gray_v2(bgr, mask=None):
    """舊色盤最近鄰反查。回傳 (索引圖 uint8, 以色盤重上色的影像, mask)。"""
    global _tree_fit
    if _tree_fit is None: _tree_fit = cKDTree(lut_fit())
    if mask is None: mask = bgr.max(2) > 10
    g = np.zeros(bgr.shape[:2], np.uint8); rec = np.zeros_like(bgr)
    idx = _tree_fit.query(bgr[mask].astype(np.float32), workers=4)[1]
    g[mask] = idx.astype(np.uint8); rec[mask] = np.clip(lut_fit()[idx], 0, 255).astype(np.uint8)
    return g, rec, mask
def gray_to_pseudo_v2(gray, quality=95):
    """灰階 -> 以舊色盤上色 -> JPEG -> BGR（模擬 test 的偽色圖）"""
    m = gray > 0; col = np.zeros((*gray.shape, 3), np.uint8); col[m] = np.clip(lut_fit()[gray[m]], 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1), m

# ---- 新色盤（pal22.py 的 lut_fit22 / pseudo_to_gray_v22 / gray_to_pseudo_v22）----
_PAL = None; _TREE = None
def lut_fit22():
    global _PAL
    if _PAL is None: _PAL = np.load(PAL_NEW)
    return _PAL
def pseudo_to_gray_v22(bgr, mask=None):
    global _TREE
    if _TREE is None: _TREE = cKDTree(lut_fit22())
    if mask is None: mask = bgr.max(2) > 10
    g = np.zeros(bgr.shape[:2], np.uint8); rec = np.zeros_like(bgr)
    idx = _TREE.query(bgr[mask].astype(np.float32), workers=4)[1]
    g[mask] = idx.astype(np.uint8); rec[mask] = np.clip(lut_fit22()[idx], 0, 255).astype(np.uint8)
    return g, rec, mask
def gray_to_pseudo_v22(gray, quality=95):
    m = gray > 0; col = np.zeros((*gray.shape, 3), np.uint8); col[m] = np.clip(lut_fit22()[gray[m]], 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1), m
