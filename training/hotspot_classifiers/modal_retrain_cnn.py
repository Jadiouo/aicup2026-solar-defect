"""重訓 cnn_em 系列（最終檔用到的 80 個小模型）並存 fp16 權重（Modal T4）。

最終檔實際需要的三組（最終檔的 postprocess/steps/s27 讀 nodes_cnn.parquet 的 cnn_em、nodes_cnn_s3.parquet、nodes_cnn_softclean.parquet；base 另供 LLP 特徵）：
  base      ConvNeXt-T，crop_m0 + img_m1 各 seed 0,1 × 5 折 = 20 個（硬偽標籤，M0_s0／M1_s0 初始化）
  softclean ConvNeXt-T，crop_m0 + img_m1 各 seed 0,1,2 × 5 折 = 30 個（LLP 軟標籤 p_clean48.npy）
  S3        ConvNeXt-S（ImageNet in12k_ft_in1k 初始化），small_crop_in + small_img_in 各 seed 0,1,2 × 5 折 = 30 個（硬偽標籤）
訓練程式 cnn_em/selftrain_cnn2.py 是比賽期間用的自訓程式的複本（hard 與 soft 兩種模式的迴圈、seed 規則相同；包內另有 ranking/cnn/selftrain.py 的整理版），
只多存 fp16 權重與驗證的程式（RETRAIN-ADD）。

用法（專案根目錄）：
  modal run <本檔> --groups base,softclean,S3            # 三組各用一個 T4 容器並行
  modal run <本檔> --groups base --folds 0 --seeds 0 --variants crop_m0   # 冒煙測試
輸入（本機，唯讀；位置可用環境變數覆寫）：PACK（預設 work/ranking/crop_pack，內含 test_crop.npy、test_img.npy、pack_meta.parquet）、
  NODES（預設 work/ranking/nodes/nodes.parquet）、P_CLEAN48（預設 work/ranking/llp/p_clean48.npy）、
  T4_RUNS（預設 work/ranking/runs，內含 M0_s0/last.pt、M1_s0/last.pt；也可用 weights/hotspot/orig_*M0_s0／M1_s0 的 fp16 權重轉回）。
  這些檔案由誰產生見 training/hotspot_classifiers/README.md。
"""
import json, os, subprocess, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)) + "/cnn_em"
T4 = os.environ.get("PACK", "work/ranking/crop_pack")
NODES = os.environ.get("NODES", "work/ranking/nodes/nodes.parquet")
P_CLEAN48 = os.environ.get("P_CLEAN48", "work/ranking/llp/p_clean48.npy")
T4_RUNS = os.environ.get("T4_RUNS", "work/ranking/runs")
OUT_DIR = os.environ.get("OUT_DIR", "work/hotspot_classifiers/retrain_out")

app = modal.App("solarpanel-final-weights-cnn")
vol = modal.Volume.from_name("solarpanel-final-weights", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.6.0", "torchvision==0.21.0", "timm==1.0.30", "numpy<2.3", "pandas", "pyarrow", "scikit-learn", "scipy",
                      "opencv-python-headless", "huggingface_hub")
         .add_local_dir(HERE, "/root/code", ignore=["*.pyc", "__pycache__"])
         .add_local_file(f"{T4}/test_crop.npy", "/root/pack/test_crop.npy")
         .add_local_file(f"{T4}/test_img.npy", "/root/pack/test_img.npy")
         .add_local_file(f"{T4}/pack_meta.parquet", "/root/pack/pack_meta.parquet")
         .add_local_file(NODES, "/root/nodes_aligned.parquet")
         .add_local_file(P_CLEAN48, "/root/p_clean48.npy")
         .add_local_file(f"{T4_RUNS}/M0_s0/last.pt", "/root/runs/M0_s0/last.pt")
         .add_local_file(f"{T4_RUNS}/M1_s0/last.pt", "/root/runs/M1_s0/last.pt"))

GROUPS = {
    "base": dict(extra=["--labels", "hard"], tag="hard", variants="crop_m0,img_m1", seeds="0,1"),
    "softclean": dict(extra=["--labels", "soft", "--label_file", "/root/p_clean48.npy", "--label_tag", "softclean"], tag="softclean",
                      variants="crop_m0,img_m1", seeds="0,1,2"),
    "S3": dict(extra=["--labels", "hard"], tag="hard", variants="small_crop_in,small_img_in", seeds="0,1,2"),
    # S3 的分片（與 S3 完全相同的設定，只是為了縮短牆鐘時間把 small_img_in 的 seed 1,2 交給另一個容器；輸出到 /vol/cnn/S3b）
    "S3b": dict(extra=["--labels", "hard"], tag="hard", variants="small_img_in", seeds="1,2"),
    "S3c": dict(extra=["--labels", "hard"], tag="hard", variants="small_img_in", seeds="2"),   # 實際執行時 S3b 只跑到 seed 1（見 WEIGHTS.md）
}


@app.function(gpu="T4", cpu=8, memory=24576, image=image, timeout=20 * 3600, volumes={"/vol": vol})
def run(group: str, variants: str = "", seeds: str = "", folds: str = "0,1,2,3,4"):
    import hashlib, glob
    import torch, timm
    g = GROUPS[group]
    variants = variants or g["variants"]; seeds = seeds or g["seeds"]
    out = f"/vol/cnn/{group}"; os.makedirs(out, exist_ok=True)
    small_w = ""
    info = dict(group=group, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), timm=str(timm.__version__), started=time.time())
    if "small" in variants:
        from huggingface_hub import hf_hub_download
        small_w = hf_hub_download("timm/convnext_small.in12k_ft_in1k", "model.safetensors")
        info["small_init_sha256"] = hashlib.sha256(open(small_w, "rb").read()).hexdigest()
        print("small init sha256", info["small_init_sha256"], flush=True)
    for v in variants.split(","):
        for s in seeds.split(","):
            cmd = [sys.executable, "/root/code/selftrain_cnn2.py", "--pack", "/root/pack", "--nodes", "/root/nodes_aligned.parquet", "--out", out,
                   "--root_dir", "/root", "--variants", v, "--seeds", s, "--folds", folds, "--workers", "4"] + g["extra"]
            if small_w: cmd += ["--small_w", small_w]
            print("RUN", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd="/root/code", env={**os.environ, "HF_HOME": "/root/hf", "OMP_NUM_THREADS": "2"})
            vol.commit()
    info["sec"] = time.time() - info["started"]
    json.dump(info, open(f"{out}/_info.json", "w")); vol.commit()
    return info


@app.local_entrypoint()
def main(groups: str = "base", variants: str = "", seeds: str = "", folds: str = "0,1,2,3,4"):
    os.makedirs(OUT_DIR, exist_ok=True)
    for r in run.starmap([(gname, variants, seeds, folds) for gname in groups.split(",")]):
        print("done", json.dumps(r))
        json.dump(r, open(f"{OUT_DIR}/cnn_{r['group']}_info.json", "w"), indent=1)
