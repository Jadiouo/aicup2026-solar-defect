"""把「原始」權重（fp32 last.pt）轉成 fp16 放進 weights/hotspot/，並驗證轉換前後的 test 分數差異（CPU，隨機 N 個 test crop，local_spot）。
輸出檔格式與重訓權重相同：{"state_dict": fp16, "meta": {...含原 fp32 檔 sha256 與路徑}}。
用法（PKG 根目錄）：python <本檔>（原始 fp32 權重位置見 verify_original_weights.py 檔頭的環境變數） <輸出 json> [N=800]
"""
import hashlib, json, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_original_weights as V

OUT = os.environ.get("OUT_WEIGHTS", "weights/hotspot")
NAMES = {"M0_s0": "M0_s0", "M1_s0": "M1_s0", "ctx_i_s0": "ctx_i_s0", "ctx_i_s1": "ctx_i_s1",
         "PU15_s0": "PU15_s0", "PU15_s1": "PU15_s1", "RECT_s0": "RECT_s0", "RECT_s1": "RECT_s1"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main(out_json, n):
    os.makedirs(OUT, exist_ok=True); rng = np.random.RandomState(1); res = {}
    for name, w, sc, arr, kind in V.ITEMS:
        sd = torch.load(w, map_location="cpu"); sd = sd.get("state_dict", sd)
        sd16 = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
        dst = f"{OUT}/{NAMES[name]}.pt"
        torch.save({"state_dict": sd16, "meta": dict(name=name, kind=kind, provenance="original", source_fp32_path=w, source_fp32_sha256=sha(w))}, dst)
        a = np.load(arr, mmap_mode="r"); idx = np.sort(rng.choice(len(a), n, replace=False))
        outs = {}
        for tag, state in (("fp32", sd), ("fp16", {k: v.float() for k, v in sd16.items()})):
            m = V.build(kind); m.load_state_dict(state); m.eval(); o = []
            with torch.no_grad():
                for i in range(0, n, 100):
                    xb = torch.from_numpy(np.ascontiguousarray(a[idx[i:i + 100]]))
                    o.append(torch.sigmoid(m((V.prep_ctx if kind == "ctx" else V.prep_t4)(xb)))[:, 0])
            outs[tag] = torch.cat(o).numpy()
        res[name] = dict(n=n, fp16_bytes=os.path.getsize(dst), fp32_bytes=os.path.getsize(w), source_fp32_sha256=sha(w), fp16_sha256=sha(dst),
                         spearman_fp32_vs_fp16=float(spearmanr(outs["fp32"], outs["fp16"])[0]),
                         max_abs_prob_diff=float(np.abs(outs["fp32"] - outs["fp16"]).max()), mean_abs_prob_diff=float(np.abs(outs["fp32"] - outs["fp16"]).mean()))
        print(name, res[name]["spearman_fp32_vs_fp16"], res[name]["max_abs_prob_diff"], flush=True)
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 800)
