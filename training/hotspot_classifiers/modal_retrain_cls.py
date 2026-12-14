"""重訓 hotspot 分類器 b / c / d / cnx112 / dino / dinob / vits（Modal T4），並存權重。

與原流程的唯一差別（只有這三項，訓練程式 src/ 內的檔案是原檔逐字複本）：
  1. 只跑「最終訓練」（全部資料、seed 0,1、對 test crop 推論）；原流程另外跑的交叉驗證／AUC 檢查不重跑。
  2. 每個模型訓練完把權重存成 fp16（另在容器內驗證 fp16 重載後的 test logits 與 fp32 模型的差異）。
  3. 記錄每個模型的訓練秒數與 GPU 峰值記憶體。
原流程（比賽期間的 Modal 啟動器，不隨包）：b、c、d 與其餘四個成員各有一支，本檔把它們合併成一支。

用法（PKG 根目錄）：
  modal run training/hotspot_classifiers/modal_retrain_cls.py --names b
輸出：Modal Volume solarpanel-final-weights 內的 <name>_s<seed>.pt 與 <name>_result.json，另回傳 test logits 存到 OUT_DIR。
資料（crops112.npz、test_crops112.npz）由 src/build_crops.py、src/build_test_crops.py 產生（指令見 training/hotspot_classifiers/README.md），路徑可用環境變數覆寫。
"""
import io, json, os, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = f"{HERE}/src"
CROPS = os.environ.get("CROPS112", "work/hotspot_classifiers/crops112.npz")
TEST_CROPS = os.environ.get("TEST_CROPS112", "work/hotspot_classifiers/test_crops112.npz")
OUT_DIR = os.environ.get("OUT_DIR", "work/hotspot_classifiers/retrain_out")

app = modal.App("solarpanel-final-weights-cls")
vol = modal.Volume.from_name("solarpanel-final-weights", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "torchvision==0.23.0", "timm==1.0.20", "transformers==4.56.1", "numpy<2.3",
                      "scikit-learn", "scipy", "opencv-python-headless", "huggingface_hub==0.35.3")
         .add_local_dir(SRC, "/root/src", ignore=["*.pyc", "__pycache__"])
         .add_local_file(CROPS, "/root/crops112.npz")
         .add_local_file(TEST_CROPS, "/root/test_crops112.npz"))

GEN = ["cnx112", "dino", "dinob", "vits"]


def _save_fp16(model, path, meta):
    import torch
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "meta": meta}, path)


@app.function(gpu="T4", image=image, timeout=5 * 3600, volumes={"/vol": vol})
def run(name: str, seeds=(0, 1)):
    import sys; sys.path.insert(0, "/root/src")
    import numpy as np, torch
    log = lambda s: print(s, flush=True)
    d = np.load("/root/crops112.npz"); imgs, ds, cls = d["imgs"], d["ds"], d["cls"]
    tst = np.load("/root/test_crops112.npz")["imgs"]
    res = {"name": name, "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "models": []}
    logits, logits16 = [], []
    extra = {}

    if name in ("b", "c"):
        import train_cnx as T
        y = T.labels(ds, cls); src = np.array([T.SRC[x] for x in ds]); ok = y >= 0
        imgs, y, src = imgs[ok], y[ok], src[ok]
        if name == "c":
            from train_cnx_rt import train_rt
            train = train_rt
        else:
            train = T.train
        for sd in seeds:
            torch.cuda.reset_peak_memory_stats(); t = time.time()
            m = train(imgs, y, src, sd, log=log); sec = time.time() - t
            lg = T.predict(m, tst); logits.append(lg)
            peak = torch.cuda.max_memory_allocated() / 2**30
            p = f"/vol/{name}_s{sd}.pt"; _save_fp16(m, p, dict(name=name, seed=sd, arch="convnext_tiny", num_classes=1, pretrained_src="timm convnext_tiny default (in12k_ft_in1k)"))
            m2 = T.make_model(); m2.load_state_dict(torch.load(p, map_location="cpu")["state_dict"]); m2 = m2.float().cuda()
            l16 = T.predict(m2, tst); logits16.append(l16)
            res["models"].append(dict(seed=sd, train_sec=sec, gpu_peak_gib=peak, fp16_max_abs_logit_diff=float(np.abs(l16 - lg).max()), bytes=os.path.getsize(p)))
            del m, m2; torch.cuda.empty_cache()
    elif name in GEN:
        import train_gen as G
        y = G.labels(ds, cls); src = np.array([G.SRC[x] for x in ds]); ok = y >= 0
        imgs, y, src = imgs[ok], y[ok], src[ok]
        size = G.CFG[name][2]
        for sd in seeds:
            torch.cuda.reset_peak_memory_stats(); t = time.time()
            m = G.train(name, imgs, y, src, sd, log=log); sec = time.time() - t
            lg = G.predict(m, tst, size); logits.append(lg)
            peak = torch.cuda.max_memory_allocated() / 2**30
            p = f"/vol/{name}_s{sd}.pt"; _save_fp16(m, p, dict(name=name, seed=sd, arch=G.CFG[name][0], kwargs=G.CFG[name][1], size=size))
            m2 = G.make_model(name); m2.load_state_dict(torch.load(p, map_location="cpu")["state_dict"]); m2 = m2.float().cuda()
            l16 = G.predict(m2, tst, size); logits16.append(l16)
            res["models"].append(dict(seed=sd, train_sec=sec, gpu_peak_gib=peak, fp16_max_abs_logit_diff=float(np.abs(l16 - lg).max()), bytes=os.path.getsize(p)))
            del m, m2; torch.cuda.empty_cache()
    elif name == "d":
        import train_cnx as T
        y = T.labels(ds, cls); src = np.array([T.SRC[x] for x in ds]); ok = y >= 0
        imgs, y, src = imgs[ok], y[ok], src[ok]
        ps = np.load("/root/src/pseudo.npz")
        pi = np.concatenate([ps["pos"], ps["neg"]]); py = np.concatenate([np.ones(len(ps["pos"]), int), np.zeros(len(ps["neg"]), int)])
        pimg = tst[pi]; psrc = np.full(len(pi), 3)
        orig_make = T.make_model; base_logits = []
        for sd in seeds:
            torch.cuda.reset_peak_memory_stats(); t = time.time()
            T.make_model = orig_make
            m = T.train(imgs, y, src, sd, log=log)
            base_logits.append(T.predict(m, tst)); sdict = {k: v.clone() for k, v in m.state_dict().items()}; del m
            def mk():
                mm = orig_make(); mm.load_state_dict(sdict); return mm
            T.make_model = mk
            m = T.train(np.concatenate([imgs, pimg]), np.concatenate([y, py]), np.concatenate([src, psrc]), sd + 100, epochs=2, lr=5e-5, log=log)
            sec = time.time() - t
            lg = T.predict(m, tst); logits.append(lg)
            peak = torch.cuda.max_memory_allocated() / 2**30
            T.make_model = orig_make
            p = f"/vol/d_s{sd}.pt"; _save_fp16(m, p, dict(name="d", seed=sd, arch="convnext_tiny", num_classes=1, note="base(8ep)+pseudo-label fine-tune(2ep, lr 5e-5)"))
            m2 = T.make_model(); m2.load_state_dict(torch.load(p, map_location="cpu")["state_dict"]); m2 = m2.float().cuda()
            l16 = T.predict(m2, tst); logits16.append(l16)
            res["models"].append(dict(seed=sd, train_sec=sec, gpu_peak_gib=peak, fp16_max_abs_logit_diff=float(np.abs(l16 - lg).max()), bytes=os.path.getsize(p)))
            del m, m2; torch.cuda.empty_cache()
        extra["base_retrain_logits"] = np.stack(base_logits)
    else:
        raise ValueError(name)

    L = np.stack(logits); L16 = np.stack(logits16)
    b = io.BytesIO(); np.save(b, L); res["test_logits"] = b.getvalue()
    b = io.BytesIO(); np.save(b, L16); res["test_logits_fp16reload"] = b.getvalue()
    for k, v in extra.items():
        b = io.BytesIO(); np.save(b, v); res[k] = b.getvalue()
    json.dump({k: v for k, v in res.items() if not isinstance(v, bytes)}, open(f"/vol/{name}_result.json", "w"), indent=1)
    np.save(f"/vol/{name}_test_logits.npy", L)
    vol.commit()
    return res


@app.local_entrypoint()
def main(names: str = "b"):
    os.makedirs(OUT_DIR, exist_ok=True)
    nm = names.split(",")
    for r in run.starmap([(n,) for n in nm]):
        n = r["name"]
        for k in list(r):
            if isinstance(r[k], bytes):
                open(f"{OUT_DIR}/{n}_{k}.npy", "wb").write(r.pop(k))
        json.dump(r, open(f"{OUT_DIR}/{n}_result.json", "w"), indent=1)
        print("done", n, json.dumps(r["models"]))
