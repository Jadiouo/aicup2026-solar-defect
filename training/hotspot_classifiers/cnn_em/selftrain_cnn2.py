"""【重訓版：本檔是比賽期間用的自訓程式的複本；訓練迴圈一字未改，只多三處標有「RETRAIN-ADD」的程式：
  存 fp16 權重、驗證 fp16 重載後 test 分數差異、記錄 GPU 峰值記憶體。】
自訓 CNN 第二輪（第一輪只有 hard 模式的擴充版；訓練迴圈邏輯不變）。
新增：
  --labels hard   pl 硬偽標籤（pl>=0 的偽色節點），與第一輪完全同設定，只是多 seed
  --labels soft   LLP 軟標籤：所有偽色節點、目標 y = p（--label_file 的 npy，列序同 nodes_aligned.parquet）；
                  每 epoch 25% 樣本取自 p>=--pos_thr 的節點（類別不平衡），其餘取自其餘節點
  --variants      crop_m0／img_m1（ConvNeXt-T，M0/M1 初始化）、crop_in（T，ImageNet）、
                  small_crop_in／small_img_in（ConvNeXt-S in12k_ft_in1k，ImageNet 初始化；權重由 --small_w 指定的 safetensors）
  輸出檔名 s_<labtag>_<variant>_s<seed>_f<fold>.npy（全 27,536 crop 的 local_spot 機率）與 metrics.jsonl。
交叉擬合：fold 為 entity 分折；fold=f 的模型不訓練 fold=f 的節點，這些節點的分數取自該模型（聚合在 agg2.py）。
例：python selftrain_cnn2.py --pack work/ranking/crop_pack --nodes work/ranking/nodes/nodes.parquet --out work/ranking/cnn_raw ...
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

VARIANTS = {"crop_m0": ("crop", "runs/M0_s0/last.pt", "tiny"), "img_m1": ("img", "runs/M1_s0/last.pt", "tiny"), "crop_in": ("crop", None, "tiny"),
            "small_crop_in": ("crop", None, "small"), "small_img_in": ("img", None, "small")}
FT = dict(lr=5e-5, epochs=8, per_epoch=4096, bs=128, pos_frac=0.25)


def main(a):
    import torch, torch.nn.functional as F, timm
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import train_t4 as T
    from sklearn.metrics import roc_auc_score, average_precision_score
    from scipy.stats import spearmanr
    nodes = pd.read_parquet(a.nodes)
    pm = pd.read_parquet(os.path.join(a.pack, "pack_meta.parquet"))
    pm = pm[pm.split == "test"].sort_values("offset").reset_index(drop=True)
    assert (pm.image_key.values == nodes.image_key.values).all() and (pm.obj_idx.values == nodes.obj_idx.values).all(), "crop 列序與 nodes 對不上"
    pl, fold, col = nodes.pl.values, nodes.fold.values, nodes.is_color.values == 1
    if a.labels == "hard":
        y_all = pl.astype(np.float32); lab = pl >= 0; posmask = pl == 1; labtag = "hard"
    else:
        pr = np.load(a.label_file).astype(np.float32); assert len(pr) == len(nodes)
        y_all = pr; lab = col.copy(); posmask = pr >= a.pos_thr; labtag = a.label_tag
    print("labels", a.labels, labtag, "n_lab", int(lab.sum()), "n_pos_pool", int((posmask & lab).sum()), flush=True)
    os.makedirs(a.out, exist_ok=True)
    mf = open(os.path.join(a.out, "metrics.jsonl"), "a")
    dev = "cuda"
    for vname in a.variants.split(","):
        norm, init, arch = VARIANTS[vname]
        arr = np.load(os.path.join(a.pack, f"test_{norm}.npy"))
        for seed in [int(s) for s in a.seeds.split(",")]:
            for f in [int(x) for x in a.folds.split(",")]:
                fn = os.path.join(a.out, f"s_{labtag}_{vname}_s{seed}_f{f}.npy")
                if os.path.exists(fn):
                    print("skip", fn); continue
                t0 = time.time()
                torch.manual_seed(seed * 100 + f); rng = np.random.RandomState(seed * 100 + f)
                tr = np.where((fold != f) & lab)[0]; ho = np.where((fold == f) & lab)[0]
                pos, neg = tr[posmask[tr]], tr[~posmask[tr]]
                if arch == "tiny":
                    model = T.make_model()
                else:
                    model = timm.create_model("convnext_small.in12k_ft_in1k", pretrained=True, num_classes=len(T.HEADS), drop_path_rate=T.CFG["drop_path"],
                                              pretrained_cfg_overlay=dict(file=a.small_w))
                if init:
                    model.load_state_dict(torch.load(os.path.join(a.root_dir, init), map_location="cpu"))
                model = model.to(dev).to(memory_format=torch.channels_last)
                opt = torch.optim.AdamW(model.parameters(), lr=FT["lr"], weight_decay=T.CFG["wd"], fused=True)
                spe = FT["per_epoch"] // FT["bs"]; total = FT["epochs"] * spe; wu = max(1, int(0.05 * total))
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + np.cos(np.pi * (s - wu) / max(1, total - wu))))
                scaler = torch.amp.GradScaler(); gen = torch.Generator(device=dev); gen.manual_seed(seed * 100 + f)

                class DS(torch.utils.data.Dataset):
                    def __init__(s, idx, sd): s.idx, s.sd = idx, sd
                    def __len__(s): return len(s.idx)
                    def __getitem__(s, k):
                        g = arr[s.idx[k]]
                        if np.random.RandomState(s.sd[k]).rand() < T.CFG["p_rt"]:
                            g = T.roundtrip(g, np.random.RandomState(s.sd[k] + 1))
                        return torch.from_numpy(np.ascontiguousarray(g)), torch.tensor(float(y_all[s.idx[k]]))

                n_ep = FT["per_epoch"]; npos = int(round(n_ep * FT["pos_frac"]))
                for ep in range(FT["epochs"]):
                    idx = np.concatenate([rng.choice(pos, npos), rng.choice(neg, n_ep - npos)]); rng.shuffle(idx)
                    dl = torch.utils.data.DataLoader(DS(idx, rng.randint(0, 2**30, n_ep)), batch_size=FT["bs"], shuffle=False, num_workers=a.workers, drop_last=True)
                    model.train(); ls = []
                    for xb, yb in dl:
                        x = T.prep(xb.to(dev, non_blocking=True), True, gen); yb = yb.to(dev)
                        with torch.autocast("cuda", dtype=torch.float16):
                            lo = model(x)[:, 0]
                        l = F.binary_cross_entropy_with_logits(lo.float(), yb)
                        opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), T.CFG["clip"]); scaler.step(opt); scaler.update(); sched.step(); ls.append(l.item())
                    print(f"{labtag} {vname} s{seed} f{f} ep{ep} loss {np.mean(ls):.4f} t={time.time()-t0:.0f}s", flush=True)
                t_train = time.time() - t0  # RETRAIN-ADD: 訓練＋第一次推論秒數（不含 fp16 驗證）
                S = T.predict(model, arr)[:, 0]
                np.save(fn, S.astype(np.float32))
                # RETRAIN-ADD: 存 fp16 權重，並驗證 fp16 重載後的 test 分數
                peak = torch.cuda.max_memory_allocated() / 2**30
                wp = os.path.join(a.out, f"w_{labtag}_{vname}_s{seed}_f{f}.pt")
                sd16 = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
                torch.save({"state_dict": sd16, "meta": dict(labtag=labtag, variant=vname, arch=arch, seed=seed, fold=f, norm=norm, init=init)}, wp)
                if arch == "tiny":
                    m2 = T.make_model()
                else:
                    m2 = timm.create_model("convnext_small.in12k_ft_in1k", pretrained=False, num_classes=len(T.HEADS), drop_path_rate=T.CFG["drop_path"])
                m2.load_state_dict(torch.load(wp, map_location="cpu")["state_dict"]); m2 = m2.float().to(dev).to(memory_format=torch.channels_last)
                S16 = T.predict(m2, arr)[:, 0]; fp16_diff = float(np.abs(S16 - S).max()); del m2
                torch.cuda.reset_peak_memory_stats()
                hh = ho[pl[ho] >= 0]  # 評估一律對硬偽標籤 held-out（與第一輪同尺）
                r = dict(labtag=labtag, variant=vname, seed=seed, fold=f, n_train_pos=int(len(pos)), n_train_neg=int(len(neg)), n_ho=int(len(ho)),
                         ho_pos=int(pl[hh].sum()), auc=float(roc_auc_score(pl[hh], S[hh])), ap=float(average_precision_score(pl[hh], S[hh])),
                         spearman_p=float(spearmanr(S[ho], y_all[ho])[0]), sec=t_train, gpu_peak_gib=peak, fp16_max_abs_prob_diff=fp16_diff, w_bytes=os.path.getsize(wp))
                mf.write(json.dumps(r) + "\n"); mf.flush(); print("RESULT", json.dumps(r), flush=True)
                del model, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True); ap.add_argument("--nodes", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--root_dir", default="work/ranking"); ap.add_argument("--variants", default="crop_m0,img_m1")
    ap.add_argument("--seeds", default="2,3,4"); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--labels", default="hard", choices=["hard", "soft"]); ap.add_argument("--label_file", default=None); ap.add_argument("--label_tag", default="soft")
    ap.add_argument("--pos_thr", type=float, default=0.3)
    ap.add_argument("--small_w", default="work/ranking/weights/convnext_small.in12k_ft_in1k.safetensors")
    main(ap.parse_args())
