"""偽色往返增強（CPU, numpy+cv2）。gray crop(uint8 HxW) -> 自動拉伸 -> LUT 上色(BGR) -> JPEG -> 還原(灰階)。
LUT: src/ir_palette_lut.npy 為 256x3 RGB，index=灰階值（ir_normalize.decode 用 cKDTree 最近鄰把 RGB 查回 index），故 gray->BGR 直接 lut[g][::-1]。
還原用 64^3 量化最近鄰表（decode_table.npy，由同一 LUT + cKDTree 預先建，比逐像素 KDTree 快 ~100x）。"""
import numpy as np, cv2, os
HERE = os.path.dirname(os.path.abspath(__file__))
LUT = np.load(os.path.join(HERE, "ir_palette_lut.npy")).astype(np.float64)  # RGB
LUT_BGR_U8 = np.clip(np.rint(LUT[:, ::-1]), 0, 255).astype(np.uint8)

def build_table(path):
    from scipy.spatial import cKDTree
    t = cKDTree(LUT); g = (np.arange(64) * 4 + 2).astype(np.float64)  # cell centers
    R, G, B = np.meshgrid(g, g, g, indexing="ij")
    _, idx = t.query(np.stack([R, G, B], -1).reshape(-1, 3)); np.save(path, idx.astype(np.uint8).reshape(64, 64, 64))

_TAB = None
def table():
    global _TAB
    p = os.path.join(HERE, "decode_table.npy")
    if _TAB is None:
        if not os.path.exists(p): build_table(p)
        _TAB = np.load(p)
    return _TAB

def decode_fast(bgr):
    t = table(); return t[bgr[..., 2] >> 2, bgr[..., 1] >> 2, bgr[..., 0] >> 2]

def autostretch(g, rng):
    """隨機線性拉伸：crop 最亮 q∈[0.5,3]% 的像素飽和到 255；低端 lo 取 crop 的 [lo_q] 分位 *a（讓整體偏亮、動態範圍變寬）。"""
    x = g.astype(np.float32); q = rng.uniform(0.5, 3.0)
    hi = np.percentile(x, 100 - q); lo_q = rng.uniform(0, 35); lo = np.percentile(x, lo_q) * rng.uniform(0.7, 1.0)
    return np.clip((x - lo) / max(hi - lo, 8.0) * 255.0, 0, 255).astype(np.uint8)

def roundtrip(g, rng, stretch=True, jpeg=True):
    if stretch: g = autostretch(g, rng)
    bgr = LUT_BGR_U8[g]
    if jpeg:
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.randint(70, 96))]); bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return decode_fast(bgr)

def batch_aug(imgs_u8, rng, p=0.5):
    out = imgs_u8.copy()
    for i in np.where(rng.rand(len(out)) < p)[0]: out[i] = roundtrip(out[i], rng)
    return out
