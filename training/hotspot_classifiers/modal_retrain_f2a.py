"""重訓 F2A_full_s0–s4（T4 流程 + ext_keep；灰階 hotspot 來源之一）並存 fp16 權重（Modal T4）。
原流程（比賽期間的 shell 腳本，不隨包；學校機器 RTX8000-12Q，torch 2.6.0+cu126，每個約 525 s）：
  python train_r63.py --run F2A_full_s$sd --norm crop --seed $sd --epochs 20 --per_epoch 40960 --ext_keep assets/ranking/ext_keep_F2_full.npy
學校機器上只剩分數（runs_r63/F2A_full_s*/test_scores.parquet），權重已不存在。本檔用 f2a/train_r63.py（原檔複本，md5 相同）原參數重訓。
唯一改動：訓練完把 last.pt（fp32 state_dict）轉 fp16 並驗證重載後 test local_spot 與 fp32 的差。
用法：modal run <本檔> --seeds 0,1,2,3,4
輸入（本機唯讀；位置可用環境變數覆寫）：PACK（預設 work/ranking/crop_pack：{train_crop,ext_crop,test_crop}.npy、pack_meta.parquet）；
  R63_META（預設 work/ranking/crop_pack/r63_meta.parquet，由 ranking/cnn/prep_f2a_meta.py 產生）；EXT_KEEP（預設 assets/ranking/ext_keep_F2_full.npy）
"""
import json, os, shutil, subprocess, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)) + "/f2a"
T4 = os.environ.get("PACK", "work/ranking/crop_pack")
R63_META = os.environ.get("R63_META", "work/ranking/crop_pack/r63_meta.parquet")
EXT_KEEP = os.environ.get("EXT_KEEP", "assets/ranking/ext_keep_F2_full.npy")
OUT_DIR = os.environ.get("OUT_DIR", "work/hotspot_classifiers/retrain_out")
app = modal.App("solarpanel-final-weights-f2a")
vol = modal.Volume.from_name("solarpanel-final-weights", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.6.0", "torchvision==0.21.0", "timm==1.0.30", "numpy<2.3", "pandas", "pyarrow", "scikit-learn", "scipy",
                      "opencv-python-headless", "huggingface_hub")
         .add_local_dir(HERE, "/root/code", ignore=["*.pyc", "__pycache__"])
         .add_local_file(f"{T4}/train_crop.npy", "/root/pack/train_crop.npy")
         .add_local_file(f"{T4}/ext_crop.npy", "/root/pack/ext_crop.npy")
         .add_local_file(f"{T4}/test_crop.npy", "/root/pack/test_crop.npy")
         .add_local_file(f"{T4}/pack_meta.parquet", "/root/pack/pack_meta.parquet")
         .add_local_file(R63_META, "/root/r63_meta.parquet")
         .add_local_file(EXT_KEEP, "/root/ext_keep_F2_full.npy"))


@app.function(gpu="T4", cpu=8, memory=32768, image=image, timeout=6 * 3600, volumes={"/vol": vol})
def run(seed: int):
    import numpy as np, pandas as pd, torch, timm
    from scipy.stats import spearmanr
    n = f"F2A_full_s{seed}"; od = "/root/out"
    t0 = time.time()
    cmd = [sys.executable, "/root/code/train_r63.py", "--run", n, "--norm", "crop", "--seed", str(seed), "--epochs", "20", "--per_epoch", "40960",
           "--ext_keep", "/root/ext_keep_F2_full.npy", "--pack", "/root/pack", "--out", od, "--r63meta", "/root/r63_meta.parquet"]
    subprocess.run(cmd, check=True, cwd="/root/code", env={**os.environ, "HF_HOME": "/root/hf", "OMP_NUM_THREADS": "2"})
    sec = time.time() - t0
    sd = torch.load(f"{od}/{n}/last.pt", map_location="cpu")
    sd16 = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
    torch.save({"state_dict": sd16, "meta": dict(name=n, arch="convnext_tiny", num_classes=9, norm="crop", seed=seed)}, f"/vol/{n}.pt")
    m = timm.create_model("convnext_tiny", pretrained=False, num_classes=9).cuda().eval()
    m.load_state_dict({k: v.float() for k, v in sd16.items()})
    sys.path.insert(0, "/root/code"); import train_r63 as T
    arr = np.load("/root/pack/test_crop.npy", mmap_mode="r")
    S16 = T.predict(m, arr)[:, 0]
    S32 = pd.read_parquet(f"{od}/{n}/test_scores.parquet").local_spot.values
    rj = json.load(open(f"{od}/{n}/result.json"))
    res = dict(name=n, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), train_sec=rj["train_time_s"], wall_sec=sec,
               fp16_max_abs_prob_diff=float(np.abs(S16 - S32).max()), fp16_spearman=float(spearmanr(S16, S32)[0]), bytes=os.path.getsize(f"/vol/{n}.pt"))
    os.makedirs("/vol/f2a", exist_ok=True)
    pd.read_parquet(f"{od}/{n}/test_scores.parquet").to_parquet(f"/vol/f2a/{n}_test_scores.parquet")
    shutil.copy(f"{od}/{n}/train.log", f"/vol/f2a/{n}_train.log")
    json.dump(res, open(f"/vol/f2a/{n}_result.json", "w"), indent=1); vol.commit()
    return res


@app.local_entrypoint()
def main(seeds: str = "0,1,2,3,4"):
    os.makedirs(OUT_DIR, exist_ok=True)
    for r in run.starmap([(int(s),) for s in seeds.split(",")]):
        print("done", json.dumps(r)); json.dump(r, open(f"{OUT_DIR}/{r['name']}_result.json", "w"), indent=1)
