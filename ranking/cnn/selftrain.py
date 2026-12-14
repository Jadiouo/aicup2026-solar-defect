"""偽標籤自訓 CNN：在 test 偽色 IR crop 上用「高票實體」偽標籤微調單幀分類器，依實體 5 折交叉擬合（cnn_em 的來源）。

用途
  對每個 (variant, seed, fold)：以 T4 權重（或 ImageNet 權重）初始化，在 nodes.parquet 的偽標籤（pl>=0，
  或 LLP 軟標籤）上微調，產生對全部 27,536 個 test IR crop 的 local_spot 機率 s_<labtag>_<variant>_s<seed>_f<fold>.npy。
  交叉擬合：fold=f 的模型不訓練 fold=f 的節點，這些節點的分數取自該模型（聚合在 aggregate_selftrain.py／aggregate_variants.py）。
  variant：crop_m0＝norm=crop、由 M0_s0 的 last.pt 初始化；img_m1＝norm=img、由 M1_s0 初始化；crop_in＝norm=crop、ImageNet 初始化；
  small_crop_in／small_img_in＝ConvNeXt-S（timm convnext_small.in12k_ft_in1k，ImageNet 初始化）。
  --labels hard：nodes 的 pl 硬偽標籤（偽色節點）；--labels soft：LLP 每框機率 p 當目標，每 epoch 25% 樣本取自 p>=--pos_thr 的節點。
  微調設定：lr 5e-5、8 epoch x 4,096 樣本、bs 128、25% 正例、只算 local_spot 頭，其餘沿用 train_t4.py（AdamW wd0.05、drop_path0.1、cosine、fp16、clip1.0）。
輸入
  --pack crop 包；--nodes nodes.parquet（列序必須與 crop 包 test 列序相同，程式會 assert）；
  --root_dir 內含 runs/M0_s0/last.pt、runs/M1_s0/last.pt（train_t4.py 的輸出；預設 work/ranking）；
  --label_file（soft 模式）llp_soft_labels.py 的輸出 npy（列序同 nodes）
輸出（--out）  s_<labtag>_<variant>_s<seed>_f<fold>.npy、metrics.jsonl
指令範例（最終鏈用到的三組）
  python ranking/cnn/selftrain.py --pack work/ranking/crop_pack --nodes work/ranking/nodes/nodes.parquet --out work/ranking/cnn_raw --labels hard --variants crop_m0,img_m1 --seeds 0,1
  python ranking/cnn/selftrain.py ... --labels hard --variants small_crop_in,small_img_in --seeds 0,1,2          # 聚合後的 S3
  python ranking/cnn/selftrain.py ... --labels soft --label_file work/ranking/llp/p_clean48.npy --label_tag softclean --variants crop_m0,img_m1 --seeds 0,1,2   # softclean
超參數出處：比賽期間的實驗紀錄（偽標籤自訓 CNN 的設定），不隨包；數值寫在本檔的 CFG 與參數預設值。
硬體與時間（比賽期間記錄）：GPU 伺服器 RTX8000-12Q，約 105–136 秒／模型；r97 的 120 個新模型訓練秒數合計 4.78 小時；
  r92 的 3 變體 x 2 seed x 5 折約 25 分鐘。
已知不確定性
  - 不保證逐位元重現；換 seed 會換掉約 1/5 的框（框級別、邊界附近），實體平均（cnn_em）已吸收大部分差異。
  - 偽標籤的正例來自底檔（含跨幀傳播），軟標籤來自 LLP（用了 Public 排行榜成績）；評估有循環性（比賽期間的實驗紀錄（不隨包））。
  - 部分增益可能來自打破 nhs 同分（比賽期間的實驗紀錄（不隨包））。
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
                    kw = dict(pretrained_cfg_overlay=dict(file=a.small_w)) if a.small_w else {}
                    model = timm.create_model("convnext_small.in12k_ft_in1k", pretrained=True, num_classes=len(T.HEADS), drop_path_rate=T.CFG["drop_path"], **kw)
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
                S = T.predict(model, arr)[:, 0]
                np.save(fn, S.astype(np.float32))
                hh = ho[pl[ho] >= 0]  # 評估一律對 r92 的硬偽標籤 held-out（與 r92 同尺）
                r = dict(labtag=labtag, variant=vname, seed=seed, fold=f, n_train_pos=int(len(pos)), n_train_neg=int(len(neg)), n_ho=int(len(ho)),
                         ho_pos=int(pl[hh].sum()), auc=float(roc_auc_score(pl[hh], S[hh])), ap=float(average_precision_score(pl[hh], S[hh])),
                         spearman_p=float(spearmanr(S[ho], y_all[ho])[0]), sec=time.time() - t0)
                mf.write(json.dumps(r) + "\n"); mf.flush(); print("RESULT", json.dumps(r), flush=True)
                del model, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="work/ranking/crop_pack"); ap.add_argument("--nodes", default="work/ranking/nodes/nodes.parquet"); ap.add_argument("--out", default="work/ranking/cnn_raw")
    ap.add_argument("--root_dir", default="work/ranking"); ap.add_argument("--variants", default="crop_m0,img_m1")
    ap.add_argument("--seeds", default="2,3,4"); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--labels", default="hard", choices=["hard", "soft"]); ap.add_argument("--label_file", default=None); ap.add_argument("--label_tag", default="soft")
    ap.add_argument("--pos_thr", type=float, default=0.3)
    ap.add_argument("--small_w", default=None, help="convnext_small.in12k_ft_in1k 的 safetensors 路徑；不給則由 timm 自動下載")
    main(ap.parse_args())
