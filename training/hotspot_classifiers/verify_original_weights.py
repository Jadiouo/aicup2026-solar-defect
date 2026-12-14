"""驗證「原始權重」對應到本機保存的 test_scores.parquet：載入權重，對隨機 N 個 test crop 做 CPU fp32 推論，
與同資料夾的 test_scores.parquet 的 local_spot 欄逐列比對（原分數是 GPU fp16 autocast 算的，所以預期有約 1e-3 級誤差，看 Spearman 與最大差）。
用法（PKG 根目錄）：python <本檔> <輸出 json> [N=800]
每筆：(名稱, 權重路徑, 分數檔, 輸入陣列, 模型型態)。模型型態 t4 = train_t4.py 的 ConvNeXt-T 9 頭；ctx = train_r84b.py 的 4 通道 stem 版。
"""
import json, os, sys
import numpy as np, pandas as pd, torch
import timm
from scipy.stats import spearmanr
torch.set_num_threads(4)
R = os.getcwd()
# 原始權重與原分數（比賽期間在學校 GPU 伺服器上產生，不隨包；fp16 版在 weights/hotspot 與 weights/ranking）。位置用環境變數指定：
S = os.environ.get("ORIG_SCHOOL", "work/hotspot_classifiers/original/school")      # ctx_i_s0／ctx_i_s1
T4 = os.environ.get("ORIG_T4", "work/hotspot_classifiers/original/t4")               # runs/M0_s0、M1_s0 與 test_crop.npy、test_img.npy
R140 = os.environ.get("ORIG_NNPU", "work/hotspot_classifiers/original/nnpu_rect")  # runs/PU15_s*、RECT_s*、pack_rect/test_rect.npy
TEST_CTX = os.environ.get("TEST_CTX", "work/ranking/ctx_pack/test_ctx.npy")
ITEMS = [
    ("M0_s0", f"{T4}/runs/M0_s0/last.pt", f"{T4}/runs/M0_s0/test_scores.parquet", f"{T4}/test_crop.npy", "t4"),
    ("M1_s0", f"{T4}/runs/M1_s0/last.pt", f"{T4}/runs/M1_s0/test_scores.parquet", f"{T4}/test_img.npy", "t4"),
    ("PU15_s0", f"{R140}/runs/PU15_s0/last.pt", f"{R140}/runs/PU15_s0/test_scores.parquet", f"{T4}/test_crop.npy", "t4"),
    ("PU15_s1", f"{R140}/runs/PU15_s1/last.pt", f"{R140}/runs/PU15_s1/test_scores.parquet", f"{T4}/test_crop.npy", "t4"),
    ("RECT_s0", f"{R140}/runs/RECT_s0/last.pt", f"{R140}/runs/RECT_s0/test_scores.parquet", f"{R140}/pack_rect/test_rect.npy", "t4"),
    ("RECT_s1", f"{R140}/runs/RECT_s1/last.pt", f"{R140}/runs/RECT_s1/test_scores.parquet", f"{R140}/pack_rect/test_rect.npy", "t4"),
    ("ctx_i_s0", f"{S}/ctx_i_s0/last.pt", f"{S}/ctx_i_s0/test_scores.parquet", TEST_CTX, "ctx"),
    ("ctx_i_s1", f"{S}/ctx_i_s1/last.pt", f"{S}/ctx_i_s1/test_scores.parquet", TEST_CTX, "ctx"),
]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep_t4(xb):  # = train_t4.prep(train=False)
    x = xb.float().unsqueeze(1) / 255.0
    x = torch.nn.functional.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return (x - MEAN) / STD


def prep_ctx(xb):  # = train_r84b.prep(train=False)
    x = torch.nn.functional.interpolate(xb.float() / 255.0, size=(128, 128), mode="bilinear", align_corners=False)
    img = (x[:, :1].repeat(1, 3, 1, 1) - MEAN) / STD
    return torch.cat([img, (x[:, 1:] > 0.5).float()], 1)


def build(kind):
    m = timm.create_model("convnext_tiny", pretrained=False, num_classes=9)
    if kind == "ctx":
        old = m.stem[0]; new = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None); m.stem[0] = new
    return m


def main(out, n):
    rng = np.random.RandomState(0); res = {}
    for name, w, sc, arr, kind in ITEMS:
        sd = torch.load(w, map_location="cpu"); sd = sd.get("state_dict", sd)
        m = build(kind); m.load_state_dict(sd); m.eval()
        a = np.load(arr, mmap_mode="r"); idx = np.sort(rng.choice(len(a), n, replace=False))
        ref = pd.read_parquet(sc).local_spot.values[idx]
        outp = []
        with torch.no_grad():
            for i in range(0, n, 100):
                xb = torch.from_numpy(np.ascontiguousarray(a[idx[i:i + 100]]))
                outp.append(torch.sigmoid(m((prep_ctx if kind == "ctx" else prep_t4)(xb)))[:, 0])
        p = torch.cat(outp).numpy()
        res[name] = dict(n=n, spearman=float(spearmanr(p, ref)[0]), max_abs_diff=float(np.abs(p - ref).max()), mean_abs_diff=float(np.abs(p - ref).mean()),
                         weights=w, scores=sc, array=arr)
        print(name, res[name]["spearman"], res[name]["max_abs_diff"], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 800)
