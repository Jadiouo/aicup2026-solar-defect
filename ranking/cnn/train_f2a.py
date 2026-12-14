"""F2A：T4 配方加「外部熱斑正例篩選」的分類器（可選留出拍攝組）。

用途
  訓練配方（模型、增強、超參數、取樣權重）與 train_t4.py 完全相同，只新增遮罩選項：
  --holdout_group Gxx 留出一個官方拍攝組；--excl_g0512 排除 G05–G12；
  --ext_keep file.npy 外部 local_spot 正例中 keep=False 者對所有頭 ignore（mask=0，不當負例，仍留在取樣池）；
  --ignore_hc／--ignore_g0512 為另一條線（高對比未標當 ignore），最終提交鏈不用。
  最終提交鏈用的是「F2A_full」：全部官方 train、不留出、不排 G05–G12、--ext_keep ext_keep_F2_full.npy，seed 0 與 1，
  兩個 seed 的 local_spot 百分位 rank 平均用於灰階 +300（sub63／sub86a 的灰階來源）。
輸入
  --pack crop 包（含 pack_meta.parquet）；--r63meta prep_f2a_meta.py 的輸出；
  --ext_keep assets/ranking/ext_keep_F2_full.npy（115,602 列 bool，True 105,562；由「凍結的 ImageNet 預訓練 ConvNeXt-T 特徵（768 維）＋羅吉斯迴歸
  篩選器（依域排名切點，比賽期間稱 F2）」產生；篩選器程式不在本包，本包只收結果陣列）
輸出（--out/<run>/）  last.pt、test_scores.parquet、train.log、result.json
指令範例
  python ranking/cnn/train_f2a.py --run F2A_full_s0 --norm crop --seed 0 --epochs 20 --per_epoch 40960 --ext_keep assets/ranking/ext_keep_F2_full.npy
  python ranking/cnn/train_f2a.py --run F2A_full_s1 --norm crop --seed 1 --epochs 20 --per_epoch 40960 --ext_keep assets/ranking/ext_keep_F2_full.npy
超參數出處：同 train_t4.py；比賽期間的實驗紀錄（F2A_full 設定），不隨包。
硬體與時間（比賽期間記錄）：GPU 伺服器 RTX8000，seed 0 525 s、seed 1 535 s。
已知不確定性
  - 無留出尺（F2A_full 沒有未見組驗證）；不保證逐位元重現。
  - 與 T4 M0 的灰階選集重疊只比換 seed 的雜訊略低，不保證與原提交的 300 個相同。
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
HEADS = ["local_spot", "cell", "diode", "whole_hot", "vegetation", "shadow", "crack_break", "soiling", "other_anomaly"]
HI = {h: i for i, h in enumerate(HEADS)}
SRC_HEADS = {  # 該來源有定義的頭（依 PACK.md 的 source x def_group 表）
    "kaggle_pvthermo": ["other_anomaly"], "pvhsd": ["local_spot"],
    "raptor": ["cell", "crack_break", "diode", "local_spot", "shadow", "soiling", "vegetation", "whole_hot"],
    "suas": ["cell", "diode", "whole_hot"], "thermosolar": ["diode", "local_spot"]}
# ---- 固定超參（所有 run 相同；log 會記） ----
CFG = dict(size=128, lr=2e-4, wd=0.05, drop_path=0.1, warmup_frac=0.05, clip=1.0, p_rt=0.5,
           off_mass=0.5, off_hot_frac=0.2, bright=(0.85, 1.15), shift=(-0.08, 0.08))

# ---------- 偽色往返（CPU；灰階->調色盤->JPEG->最近鄰還原；不做隨機拉伸，避免破壞 norm=img 的圖內相對亮度）----------
PALETTE_DIR = os.environ.get("RANKING_PALETTE_DIR", "assets/ranking/palette")  # 內含 ir_palette_lut.npy、decode_table.npy
_LUT = np.load(os.path.join(PALETTE_DIR, "ir_palette_lut.npy")).astype(np.float64)
_LUT_BGR = np.clip(np.rint(_LUT[:, ::-1]), 0, 255).astype(np.uint8)
_TAB = np.load(os.path.join(PALETTE_DIR, "decode_table.npy"))
def roundtrip(g, rng):
    bgr = _LUT_BGR[g]
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.randint(70, 96))])
    bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return _TAB[bgr[..., 2] >> 2, bgr[..., 1] >> 2, bgr[..., 0] >> 2]

class DS(torch.utils.data.Dataset):
    def __init__(self, arr, y, m, pool, train): self.arr, self.y, self.m, self.pool, self.train = arr, y, m, pool, train
    def __getitem__(self, k):
        i, s = k
        i = int(self.pool[i]); g = self.arr[i]
        if self.train and np.random.RandomState(s).rand() < CFG["p_rt"]:
            g = roundtrip(g, np.random.RandomState(s + 1))
        return torch.from_numpy(np.ascontiguousarray(g)), torch.from_numpy(self.y[i]), torch.from_numpy(self.m[i])
    def __len__(self): return len(self.pool)

class BatchSampler:
    """每個 epoch 預先抽好 index（由 seed、epoch 決定），同 seed 的不同 norm run 抽到完全相同的樣本。"""
    def __init__(self, p, seed, bs, per_epoch): self.p, self.seed, self.bs, self.n = p, seed, bs, per_epoch; self.epoch = 0
    def __iter__(self):
        r = np.random.RandomState(self.seed * 100003 + self.epoch)
        idx = r.choice(len(self.p), self.n, p=self.p); sd = r.randint(0, 2**30, self.n)
        for j in range(0, self.n - self.bs + 1, self.bs): yield [(int(idx[k]), int(sd[k])) for k in range(j, j + self.bs)]
    def __len__(self): return self.n // self.bs

def build_labels(meta):
    N = len(meta); y = np.zeros((N, len(HEADS)), np.float32); m = np.zeros((N, len(HEADS)), np.float32)
    tr = (meta.split == "train").values
    hot = tr & (meta.is_hotspot.values == 1); nonhot = tr & (meta.is_hotspot.values == 0)
    y[hot, HI["local_spot"]] = 1; m[hot, HI["local_spot"]] = 1; m[nonhot, :] = 1
    for s, hs in SRC_HEADS.items():
        r = (meta.split == "ext").values & (meta.source.values == s)
        for h in hs: m[r, HI[h]] = 1
        for g in set(HEADS) & set(meta.def_group[r].unique()): y[r & (meta.def_group.values == g), HI[g]] = 1
    return y, m

def weights(meta, keep):
    """官方 train：(is_hotspot, entity_id) 內每個 entity 總權重相同；熱斑群占官方質量 off_hot_frac。
    ext：每個 dup_cluster 總權重相同。官方:ext = off_mass:(1-off_mass)。"""
    w = np.zeros(len(meta))
    def eq(sel, key):
        sub = meta[sel]; cnt = sub.groupby(key).size(); ncl = len(cnt)
        w[sel.values] = 1.0 / (ncl * sub[key].map(cnt).values)
    tr = (meta.split == "train") & keep
    for hv, fr in [(1, CFG["off_hot_frac"]), (0, 1 - CFG["off_hot_frac"])]:
        sel = tr & (meta.is_hotspot == hv); eq(sel, "entity_id"); w[sel.values] *= CFG["off_mass"] * fr
    ex = (meta.split == "ext"); eq(ex, "dup_cluster"); w[ex.values] *= (1 - CFG["off_mass"])
    return w / w.sum()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def prep(xb, train, gen=None):
    x = xb.float().unsqueeze(1) / 255.0
    if train:
        B = x.shape[0]; d = x.device
        r = lambda lo, hi: torch.rand(B, 1, 1, 1, device=d, generator=gen) * (hi - lo) + lo
        for dim in (3, 2):
            f = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(f, x.flip(dim), x)
        t_ = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(t_, x.transpose(2, 3), x)  # 翻轉 x 轉置 = 8 種二面體
        x = (x * r(*CFG["bright"]) + r(*CFG["shift"])).clamp(0, 1)
    x = F.interpolate(x, size=(CFG["size"], CFG["size"]), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    return x.contiguous(memory_format=torch.channels_last)

def make_model():
    import timm
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=len(HEADS), drop_path_rate=CFG["drop_path"])

@torch.no_grad()
def predict(model, arr, bs=512, dev="cuda"):
    model.eval(); out = []
    for i in range(0, len(arr), bs):
        xb = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.float16): out.append(torch.sigmoid(model(prep(xb, False)).float()).cpu())
    return torch.cat(out).numpy()

def eval_holdout(meta_h, S):
    from sklearn.metrics import roc_auc_score, average_precision_score
    s = S[:, HI["local_spot"]]; y = meta_h.is_hotspot.values; aucs = []
    for k, ix in meta_h.groupby("image_key").indices.items():
        yy = y[ix]
        if 0 < yy.sum() < len(yy): aucs.append(roc_auc_score(yy, s[ix]))
    return dict(n=int(len(y)), n_hot=int(y.sum()), n_img_auc=len(aucs), auc_in_image=float(np.mean(aucs)) if aucs else None,
                ap=float(average_precision_score(y, s)) if y.sum() else None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--norm", choices=["crop", "img"], required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--per_epoch", type=int, default=40960)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--pack", default="work/ranking/crop_pack")
    ap.add_argument("--out", default="work/ranking/runs"); ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--r63meta", default="work/ranking/crop_pack/r63_meta.parquet")
    ap.add_argument("--holdout_group", default=""); ap.add_argument("--excl_g0512", action="store_true"); ap.add_argument("--ext_keep", default="")
    ap.add_argument("--ignore_hc", action="store_true"); ap.add_argument("--ignore_g0512", action="store_true")
    a = ap.parse_args()
    od = os.path.join(a.out, a.run); os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, "train.log"), "a")
    def log(*s):
        t = " ".join(str(x) for x in s); print(t, flush=True); logf.write(t + "\n"); logf.flush()
    log("ARGS", json.dumps(vars(a)), "CFG", json.dumps(CFG), "torch", torch.__version__)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    meta = pd.read_parquet(os.path.join(a.pack, "pack_meta.parquet"))
    base = {}; arrs = []; o = 0
    for sp in ["train", "ext", "test"]:
        x = np.load(os.path.join(a.pack, f"{sp}_{a.norm}.npy")); base[sp] = o; o += len(x); arrs.append(x)
    arr = np.concatenate(arrs); del arrs
    meta["g"] = meta["split"].map(base).values + meta["offset"].values
    meta = meta.sort_values("g").reset_index(drop=True); assert (meta.g.values == np.arange(len(meta))).all()
    y, m = build_labels(meta)
    r3 = pd.read_parquet(a.r63meta).set_index(["split", "offset"]).loc[list(zip(meta.split.values, meta.offset.values))].reset_index()
    assert len(r3) == len(meta)
    grp_ = r3.group.values; istr = (meta.split == "train").values; g0512 = istr & np.isin(grp_, [f"G{i:02d}" for i in range(5, 13)])
    keep = np.ones(len(meta), bool)
    if a.holdout_fold >= 0: keep = ~((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
    if a.holdout_group: keep &= ~(istr & (grp_ == a.holdout_group))
    if a.excl_g0512: keep &= ~g0512
    ign = np.zeros(len(meta), bool); n_ign = {}
    if a.ext_keep:
        ek = np.load(a.ext_keep); ex_ix = np.where((meta.split == "ext").values)[0]; assert len(ek) == len(ex_ix)
        drop = np.zeros(len(meta), bool); drop[ex_ix] = (r3.ext_lsp.values[ex_ix] == 1) & (~ek[meta.offset.values[ex_ix]])
        n_ign["A_ext_dropped"] = int(drop.sum()); ign |= drop
    if a.ignore_hc:
        hc = (r3.hc_unl.values == 1) & keep; n_ign["B_hc_unl_in_train"] = int(hc.sum()); ign |= hc
    if a.ignore_g0512:
        gg = g0512 & keep; n_ign["B_g0512_in_train"] = int(gg.sum()); ign |= gg
    m[ign, :] = 0
    w = weights(meta, pd.Series(keep, index=meta.index)); w[~keep] = 0; w /= w.sum()
    pool = np.where(w > 0)[0]; p = w[pool]
    log("IGNORE rows (mask=0)", json.dumps(n_ign), "total", int(ign.sum()), "in_pool", int((ign & (w > 0)).sum()), f"sampling_mass_ignored={w[ign].sum():.4f}",
        f"pool_mass: train_hot={w[(istr & (meta.is_hotspot==1)).values].sum():.3f} train_norm={w[(istr & (meta.is_hotspot==0)).values].sum():.3f} ext={w[(meta.split=='ext').values].sum():.3f}",
        "holdout_group", a.holdout_group, "rows_holdout", int((istr & (grp_ == a.holdout_group)).sum()) if a.holdout_group else 0, "excluded g05-12 rows", int((g0512 & ~keep).sum()))
    log(f"rows={len(meta)} pool={len(pool)} mass official={w[(meta.split=='train').values].sum():.3f} ext={w[(meta.split=='ext').values].sum():.3f} "
        f"official_hot_mass={w[((meta.split=='train')&(meta.is_hotspot==1)).values].sum():.3f}")
    ds = DS(arr, y, m, pool, True)
    bsamp = BatchSampler(p, a.seed, a.bs, a.per_epoch)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=bsamp, num_workers=a.workers, pin_memory=True, prefetch_factor=4)
    dev = "cuda"; model = make_model().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], fused=True)
    spe = len(bsamp); total = a.epochs * spe; wu = max(1, int(CFG["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + np.cos(np.pi * (s - wu) / max(1, total - wu))))
    scaler = torch.amp.GradScaler(); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    log(f"steps/epoch={spe} total={total} epochs={a.epochs} per_epoch={a.per_epoch} bs={a.bs}")
    t0 = time.time(); st = 0; stop = False
    for ep in range(a.epochs):
        bsamp.epoch = ep; model.train(); nb = 0; tw = time.time(); n_zero = 0; n_seen = 0
        for xb, yb, mb in dl:
            xb = xb.to(dev, non_blocking=True); yb = yb.to(dev, non_blocking=True); mb = mb.to(dev, non_blocking=True)
            zs = (mb.sum(1) == 0); n_zero += int(zs.sum()); n_seen += len(mb)
            x = prep(xb, True, gen)
            with torch.autocast("cuda", dtype=torch.float16): lo = model(x)
            l = (F.binary_cross_entropy_with_logits(lo.float(), yb, reduction="none") * mb).sum() / mb.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"]); scaler.step(opt); scaler.update(); sched.step()
            st += 1; nb += 1
            if st % 100 == 0 or (a.max_steps and st % 10 == 0):
                log(f"  step {st}/{total} loss {l.item():.4f} {(time.time()-tw)/nb:.3f}s/step lr {sched.get_last_lr()[0]:.2e} vram {torch.cuda.max_memory_allocated()/2**30:.2f}GB")
            if a.max_steps and st >= a.max_steps: stop = True; break
        log(f"ep{ep} done {st} steps t={time.time()-t0:.0f}s zero_mask_samples={n_zero}/{n_seen} ({n_zero/max(n_seen,1):.4f})")
        if stop: break
    log(f"train_time_s {time.time()-t0:.0f}")
    torch.save(model.state_dict(), os.path.join(od, "last.pt"))
    if stop: log("max_steps reached (smoke); skipping inference"); return
    res = dict(run=a.run, norm=a.norm, seed=a.seed, holdout_fold=a.holdout_fold, train_time_s=time.time() - t0, epochs=a.epochs, per_epoch=a.per_epoch)
    if a.holdout_group:
        sm = istr & ((grp_ == a.holdout_group) | g0512); S = predict(model, arr[sm])
        d = meta.loc[sm, ["split", "offset", "image_key", "obj_idx", "is_hotspot"]].reset_index(drop=True); d["group"] = grp_[sm]; d["cn"] = r3.cn.values[sm]; d["hc_unl"] = r3.hc_unl.values[sm]
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "holdout_scores.parquet")); log("holdout scores", d.shape)
    if a.holdout_fold >= 0:
        hm = ((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
        S = predict(model, arr[hm]); r = eval_holdout(meta[hm], S); res.update(r); log("HOLDOUT", json.dumps(r))
        d = meta.loc[hm, ["image_key", "obj_idx", "is_hotspot"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "holdout_scores.parquet"))
    if not a.no_test:
        tm = (meta.split == "test").values; S = predict(model, arr[tm])
        d = meta.loc[tm, ["image_key", "obj_idx"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "test_scores.parquet")); log("test scores", d.shape)
    json.dump(res, open(os.path.join(od, "result.json"), "w")); log("DONE", json.dumps(res))

if __name__ == "__main__": main()
