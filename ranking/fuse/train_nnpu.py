"""nnPU 與 T4 變體訓練（FUSE 成員之一）：T4 配方加上 nnPU 損失（正例＋未標記學習）。

用途
  以 train_t4.py 為底（直接匯入它的函式，不改原檔），選項全關時與 train_t4.py 的資料取樣、增強、損失、優化器完全相同。
  FUSE 用的是 --pu：官方 train 樣本的 local_spot 項改用 nnPU 損失（Kiryo 2017，logistic loss，β=0、γ=1），
  正例＝官方標了 hotspot 的模組，其餘視為未標記（因為官方漏標）；類先驗 π＝π0×倍率，π0＝(已標熱斑數+142)/官方 crop 數
  ＝(444+142)/26,701＝.02195；--pu_prior_mult 1.5 時 π＝.03292（run 名 PU15）。外部資料的損失照舊。
  其他選項（--mixstyle、--randconv、--dual、--supcon）是同一批探索的對照，最終提交鏈沒有用到。
  輸出同 train_t4.py：test_scores.parquet（image_key, obj_idx, 9 頭）、last.pt、train.log、result.json，
  另存 test_emb.npy（float16，N x 768，分類頭之前的特徵）。
輸入  --pack crop 包（含 pack_meta.parquet 與 {train,ext,test}_{crop,img}.npy；由 ranking/cnn/build_crop_pack.py 產生）
輸出  --out/<run>/…
指令範例（最終鏈用的兩個 PU 成員；PU15_s0 與 PU15_s1）
  python ranking/fuse/train_nnpu.py --run PU15_s0 --norm crop --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pu --pu_prior_mult 1.5 --pack work/ranking/crop_pack --out work/ranking/runs
  python ranking/fuse/train_nnpu.py --run PU15_s1 --norm crop --seed 1 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pu --pu_prior_mult 1.5 --pack work/ranking/crop_pack --out work/ranking/runs
超參數出處：以上 ARGS 與 CFG 來自比賽期間 PU15_s0 的 train.log 第一行（lr 2e-4、wd .05、drop_path .1、warmup 5%、clip 1.0、p_rt .5、
  off_mass .5、off_hot_frac .2）；時間：train_time_s 299.2（PU15_s0），本機 RTX 5070 Ti、torch 2.10.0+cu128。
已知不確定性
  - 不保證逐位元重現；換 seed 會改變排序（FUSE 用兩個 seed 平均來降低這個雜訊）。
  - --epochs 預設是 8，正式 run 用 20。
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cnn"))   # train_t4.py 在 ranking/cnn/
import train_t4 as T
from train_t4 import HEADS, HI, CFG, MEAN, STD, roundtrip, BatchSampler, build_labels, weights, make_model, eval_holdout

EMB_DIM = 768
GRAY_M, GRAY_S = float(MEAN.mean()), float(STD.mean())  # 雙通道輸入共用的灰階正規化（ImageNet 三通道平均）

# ---------------------------------------------------------------- 資料集
class DS2(torch.utils.data.Dataset):
    """同 train_t4.DS，多回傳一個 is_off（官方 train 樣本旗標，給 nnPU 用）；dual 時 x 為 (2,H,W)＝[crop, img]。
    偽色往返的決定與 JPEG 品質對兩個通道使用同一組 RandomState 種子（同一次往返）。"""
    def __init__(self, arrs, y, m, pool, off, train): self.arrs, self.y, self.m, self.pool, self.off, self.train = arrs, y, m, pool, off, train
    def __getitem__(self, k):
        i, s = k; i = int(self.pool[i]); do_rt = self.train and np.random.RandomState(s).rand() < CFG["p_rt"]
        chans = []
        for a in self.arrs:
            g = a[i]
            if do_rt: g = roundtrip(g, np.random.RandomState(s + 1))
            chans.append(np.ascontiguousarray(g))
        x = chans[0] if len(chans) == 1 else np.stack(chans, 0)
        return torch.from_numpy(x), torch.from_numpy(self.y[i]), torch.from_numpy(self.m[i]), torch.tensor(bool(self.off[i]))
    def __len__(self): return len(self.pool)

# ---------------------------------------------------------------- 增強
def rand_conv(x, rng_np, gen, p=0.5):
    """RandConv（Xu 2021）：每個 batch 抽一個 k∈{1,3,5,7} 與一組 He 常態核（std=sqrt(2/(k*k))，單通道輸入、輸出）；
    每個樣本以 p 決定是否套用；套用者輸出與原圖以 λ~U(0,1) 混合（out=λ·x+(1-λ)·conv(x)），再把每樣本的值域線性拉回原輸入的 [min,max]。
    k 與核用 numpy RandomState、p 與 λ 用獨立 CUDA generator，不動主 generator。"""
    B, C = x.shape[:2]; k = int(rng_np.choice([1, 3, 5, 7]))
    w = torch.from_numpy((rng_np.randn(1, 1, k, k) * np.sqrt(2.0 / (k * k))).astype(np.float32)).to(x.device)
    y = F.conv2d(x.reshape(B * C, 1, *x.shape[2:]), w, padding=k // 2).reshape(x.shape)
    lam = torch.rand(B, 1, 1, 1, device=x.device, generator=gen)
    use = torch.rand(B, 1, 1, 1, device=x.device, generator=gen) < p
    z = lam * x + (1 - lam) * y
    lo0, hi0 = x.amin((1, 2, 3), keepdim=True), x.amax((1, 2, 3), keepdim=True)
    lo1, hi1 = z.amin((1, 2, 3), keepdim=True), z.amax((1, 2, 3), keepdim=True)
    z = (z - lo1) / (hi1 - lo1).clamp(min=1e-6) * (hi0 - lo0) + lo0
    return torch.where(use, z, x)

def prep2(xb, train, gen=None, rc=None):
    """同 train_t4.prep（單通道時數值與隨機序完全相同），多：雙通道輸入、RandConv。rc=(rng_np, rc_gen) 或 None。"""
    x = xb.float() / 255.0
    if x.dim() == 3: x = x.unsqueeze(1)
    if train:
        B = x.shape[0]; d = x.device
        r = lambda lo, hi: torch.rand(B, 1, 1, 1, device=d, generator=gen) * (hi - lo) + lo
        for dim in (3, 2):
            f = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(f, x.flip(dim), x)
        t_ = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(t_, x.transpose(2, 3), x)
        x = (x * r(*CFG["bright"]) + r(*CFG["shift"])).clamp(0, 1)
        if rc is not None: x = rand_conv(x, rc[0], rc[1]).clamp(0, 1)
    x = F.interpolate(x, size=(CFG["size"], CFG["size"]), mode="bilinear", align_corners=False)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1); x = (x - MEAN.to(x.device)) / STD.to(x.device)
    else:
        x = (x - GRAY_M) / GRAY_S
    return x.contiguous(memory_format=torch.channels_last)

class MixStyle:
    """MixStyle（Zhou 2021）：forward hook，掛在 ConvNeXt stage 0、1 輸出（NCHW 特徵）；只在 model.training 時作用。
    每次呼叫以 p 決定整個 batch 是否混合；混合＝批內隨機配對（permutation）、λ~Beta(α,α) 每樣本一個、
    在 (H,W) 上算每通道平均與標準差（fp32）。隨機來源：numpy RandomState（不碰全域 torch／numpy 序列）。"""
    def __init__(self, seed, p=0.5, alpha=0.1, eps=1e-6): self.rng = np.random.RandomState(seed); self.p, self.alpha, self.eps = p, alpha, eps; self.on = True
    def __call__(self, module, inp, out):
        if not (module.training and self.on) or self.rng.rand() > self.p: return out
        B = out.shape[0]; x = out.float()
        mu = x.mean((2, 3), keepdim=True); sig = (x.var((2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        perm = torch.from_numpy(self.rng.permutation(B)).to(out.device)
        lam = torch.from_numpy(self.rng.beta(self.alpha, self.alpha, (B, 1, 1, 1)).astype(np.float32)).to(out.device)
        mu2, sig2 = mu[perm], sig[perm]
        y = (x - mu) / sig * (lam * sig + (1 - lam) * sig2) + (lam * mu + (1 - lam) * mu2)
        return y.to(out.dtype)

# ---------------------------------------------------------------- 模型改造
def make_model2(a):
    model = make_model()
    if a.dual:
        # 3 通道預訓練 stem（Conv 4x4 stride 4、無 padding）→ 2 通道，且「兩通道相同時」函數與原輸入路徑一致（只用 GRAY 正規化）：
        # 原路徑對灰階 g 的輸出 = Σ_c W_c * (g - m_c)/s_c + b。令 g' = (g - GM)/GS，則 (g - m_c)/s_c = (GS/s_c)·g' + (GM - m_c)/s_c。
        # 故新權重 W'_k = 0.5·Σ_c W_c·GS/s_c（k=0,1；兩通道相同時加總回原值），偏置 b' = b + Σ_c ΣW_c·(GM - m_c)/s_c。
        conv = model.stem[0]; W = conv.weight.data.clone()  # (96,3,4,4)
        s = STD.view(3).to(W); m = MEAN.view(3).to(W)
        Weff = (W * (GRAY_S / s).view(1, 3, 1, 1)).sum(1, keepdim=True)  # (96,1,4,4)
        bias_add = (W.sum((2, 3)) * ((GRAY_M - m) / s).view(1, 3)).sum(1)
        new = nn.Conv2d(2, W.shape[0], 4, 4, bias=True)
        new.weight.data = torch.cat([0.5 * Weff, 0.5 * Weff], 1); new.bias.data = conv.bias.data + bias_add
        model.stem[0] = new
    proj = None
    if a.supcon > 0:
        with torch.random.fork_rng(devices=[]):  # 不影響主 CPU 隨機序
            torch.manual_seed(a.seed + 4242)
            proj = nn.Sequential(nn.Linear(EMB_DIM, EMB_DIM), nn.ReLU(inplace=True), nn.Linear(EMB_DIM, 128))
    ms = None
    if a.mixstyle:
        ms = MixStyle(a.seed + 777)
        model.stages[0].register_forward_hook(ms); model.stages[1].register_forward_hook(ms)
    return model, proj, ms

def fwd(model, x, need_emb):
    if not need_emb: return model(x), None
    feat = model.forward_features(x)
    emb = model.forward_head(feat, pre_logits=True)
    return model.forward_head(feat), emb

@torch.no_grad()
def predict2(model, arrs, bs=512, dev="cuda"):
    model.eval(); S, E = [], []
    for i in range(0, len(arrs[0]), bs):
        xs = [torch.from_numpy(np.ascontiguousarray(a[i:i + bs])) for a in arrs]
        xb = (xs[0] if len(xs) == 1 else torch.stack(xs, 1)).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lo, emb = fwd(model, prep2(xb, False), True)
        S.append(torch.sigmoid(lo.float()).cpu()); E.append(emb.float().cpu())
    return torch.cat(S).numpy(), torch.cat(E).numpy().astype(np.float16)

# ---------------------------------------------------------------- 損失
def nnpu_loss(z, pos, unl, pi):
    """nnPU（Kiryo 2017，β=0、γ=1，logistic 損失 ℓ(z,+1)=softplus(-z)、ℓ(z,-1)=softplus(z)）。
    z: (n,) 官方樣本的 local_spot logit；pos/unl: 互斥的 bool 遮罩（已標正例／未標註）。
    正例風險與未標註風險在批內各自平均（不依批內比例）；π 為類別先驗。
    Algorithm 1：r_neg = R_u^- − π R_p^-；若 r_neg ≥ 0（β=0）損失 = π R_p^+ + r_neg；否則損失 = −γ·r_neg（只往上推負風險）。回傳 (loss, r_neg)。"""
    zero = z.sum() * 0
    rp_pos = F.softplus(-z[pos]).mean() if pos.any() else zero
    rp_neg = F.softplus(z[pos]).mean() if pos.any() else zero
    ru_neg = F.softplus(z[unl]).mean() if unl.any() else zero
    r_neg = ru_neg - pi * rp_neg
    return torch.where(r_neg >= 0, pi * rp_pos + r_neg, -1.0 * r_neg), r_neg

def supcon_loss(emb_proj, labels, valid, temp=0.1):
    """SupCon（Khosla 2020）單視角版：只對 valid（local_spot 有定義）樣本；錨點需至少有 1 個同類其他樣本。"""
    z = F.normalize(emb_proj[valid].float(), dim=1); y = labels[valid]; n = z.shape[0]
    if n < 2: return emb_proj.sum() * 0
    sim = z @ z.t() / temp; eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    pm = (y[:, None] == y[None, :]) & ~eye; cnt = pm.sum(1); ok = cnt > 0
    if not ok.any(): return emb_proj.sum() * 0
    return (-(logp * pm).sum(1)[ok] / cnt[ok]).mean()

# ---------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--norm", choices=["crop", "img"], required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--per_epoch", type=int, default=40960)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--pack", default="work/ranking/crop_pack")
    ap.add_argument("--out", default="work/ranking/runs"); ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--test_limit", type=int, default=0, help="只推論前 N 個 test 列（冒煙用，驗證嵌入輸出；同時允許 max_steps 後仍做推論）")
    ap.add_argument("--mixstyle", action="store_true"); ap.add_argument("--randconv", action="store_true")
    ap.add_argument("--pu", action="store_true"); ap.add_argument("--dual", action="store_true")
    ap.add_argument("--supcon", type=float, default=0.0)
    ap.add_argument("--pu_prior_mult", type=float, default=1.0, help="π = π0 × 此倍率（π0=(官方 hotspot 數+142)/官方 crop 數）")
    ap.add_argument("--pu_extra_pos", type=float, default=142, help="估計漏標的 hotspot 數（先驗分子加項）")
    a = ap.parse_args()
    od = os.path.join(a.out, a.run); os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, "train.log"), "a")
    def log(*s):
        t = " ".join(str(x) for x in s); print(t, flush=True); logf.write(t + "\n"); logf.flush()
    log("ARGS", json.dumps(vars(a)), "CFG", json.dumps(CFG), "torch", torch.__version__)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    meta = pd.read_parquet(os.path.join(a.pack, "pack_meta.parquet"))
    norms = ["crop", "img"] if a.dual else [a.norm]
    base = {}; o = 0
    for sp in ["train", "ext", "test"]:
        base[sp] = o; o += len(np.load(os.path.join(a.pack, f"{sp}_{norms[0]}.npy"), mmap_mode="r"))
    arrs = []
    for nm in norms:  # 預先配置後逐檔填入（避免 concatenate 的暫時雙倍記憶體）
        arr = np.empty((o, CFG["size"] - 16, CFG["size"] - 16), np.uint8)
        for sp in ["train", "ext", "test"]:
            x = np.load(os.path.join(a.pack, f"{sp}_{nm}.npy"), mmap_mode="r"); arr[base[sp]:base[sp] + len(x)] = x
        arrs.append(arr)
    meta["g"] = meta["split"].map(base).values + meta["offset"].values
    meta = meta.sort_values("g").reset_index(drop=True); assert (meta.g.values == np.arange(len(meta))).all()
    y, m = build_labels(meta)
    keep = np.ones(len(meta), bool)
    if a.holdout_fold >= 0: keep = ~((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
    w = weights(meta, pd.Series(keep, index=meta.index)); w[~keep] = 0; w /= w.sum()
    pool = np.where(w > 0)[0]; p = w[pool]
    log(f"rows={len(meta)} pool={len(pool)} mass official={w[(meta.split=='train').values].sum():.3f} ext={w[(meta.split=='ext').values].sum():.3f} "
        f"official_hot_mass={w[((meta.split=='train')&(meta.is_hotspot==1)).values].sum():.3f}")
    off = (meta.split == "train").values
    pi = None
    if a.pu:
        offk = off & keep; n_lab = int((meta.is_hotspot.values[offk] == 1).sum()); n_off = int(offk.sum())
        pi0 = (n_lab + a.pu_extra_pos) / n_off; pi = pi0 * a.pu_prior_mult
        log(f"nnPU prior pi0=({n_lab}+{a.pu_extra_pos:g})/{n_off}={pi0:.5f} labeled_frac={n_lab/n_off:.5f} mult={a.pu_prior_mult:g} -> pi={pi:.5f}")
    ds = DS2(arrs, y, m, pool, off, True)
    bsamp = BatchSampler(p, a.seed, a.bs, a.per_epoch)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=bsamp, num_workers=a.workers, pin_memory=True, prefetch_factor=4)
    dev = "cuda"; model, proj, ms = make_model2(a)
    model = model.to(dev).to(memory_format=torch.channels_last)
    params = list(model.parameters())
    if proj is not None: proj = proj.to(dev); params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["wd"], fused=True)
    spe = len(bsamp); total = a.epochs * spe; wu = max(1, int(CFG["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + np.cos(np.pi * (s - wu) / max(1, total - wu))))
    scaler = torch.amp.GradScaler(); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    rc = None
    if a.randconv:
        rc_gen = torch.Generator(device=dev); rc_gen.manual_seed(a.seed + 555); rc = (np.random.RandomState(a.seed + 556), rc_gen)
    need_emb = a.supcon > 0
    log(f"steps/epoch={spe} total={total} epochs={a.epochs} per_epoch={a.per_epoch} bs={a.bs} options: ms={a.mixstyle} rc={a.randconv} pu={a.pu} dual={a.dual} supcon={a.supcon}")
    t0 = time.time(); st = 0; stop = False; nonfinite = 0
    for ep in range(a.epochs):
        bsamp.epoch = ep; model.train(); nb = 0; tw = time.time()
        for xb, yb, mb, ob in dl:
            xb = xb.to(dev, non_blocking=True); yb = yb.to(dev, non_blocking=True); mb = mb.to(dev, non_blocking=True); ob = ob.to(dev, non_blocking=True)
            x = prep2(xb, True, gen, rc)
            with torch.autocast("cuda", dtype=torch.float16):
                lo, emb = fwd(model, x, need_emb)
                if need_emb: ep_ = proj(emb)
            denom = mb.sum().clamp(min=1); extra = {}
            mb_bce = mb
            if a.pu:  # 官方樣本的 local_spot 項改由 nnPU 負責；ext 樣本照舊
                mb_bce = mb.clone(); mb_bce[ob, HI["local_spot"]] = 0
            l = (F.binary_cross_entropy_with_logits(lo.float(), yb, reduction="none") * mb_bce).sum() / denom
            if a.pu and ob.any():
                z = lo.float()[ob, HI["local_spot"]]; yo = yb[ob, HI["local_spot"]]
                lpu, rneg = nnpu_loss(z, yo > 0.5, yo <= 0.5, pi)
                # 乘上官方樣本數／denom：與被取代的 BCE 項（官方樣本 local_spot 的總和／denom）同權重
                l = l + lpu * ob.sum() / denom; extra["pu"] = float(lpu); extra["rneg"] = float(rneg)
            if a.supcon > 0:
                lsc = supcon_loss(ep_, (yb[:, HI["local_spot"]] > 0.5).long(), mb[:, HI["local_spot"]] > 0.5)
                l = l + a.supcon * lsc; extra["sc"] = float(lsc)
            if not torch.isfinite(l): nonfinite += 1
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, CFG["clip"]); scaler.step(opt); scaler.update(); sched.step()
            st += 1; nb += 1
            if st % 100 == 0 or (a.max_steps and st % 10 == 0):
                ex = " ".join(f"{k} {v:.4f}" for k, v in extra.items())
                log(f"  step {st}/{total} loss {l.item():.4f} {ex} {(time.time()-tw)/nb:.3f}s/step lr {sched.get_last_lr()[0]:.2e} vram {torch.cuda.max_memory_allocated()/2**30:.2f}GB")
            if a.max_steps and st >= a.max_steps: stop = True; break
        log(f"ep{ep} done {st} steps t={time.time()-t0:.0f}s")
        if stop: break
    log(f"train_time_s {time.time()-t0:.0f} nonfinite_loss_steps {nonfinite} peak_vram_GB {torch.cuda.max_memory_allocated()/2**30:.2f}")
    torch.save(model.state_dict(), os.path.join(od, "last.pt"))
    if stop and not a.test_limit: log("max_steps reached (smoke); skipping inference"); return
    res = dict(run=a.run, norm=a.norm, seed=a.seed, holdout_fold=a.holdout_fold, train_time_s=time.time() - t0, epochs=a.epochs, per_epoch=a.per_epoch,
               mixstyle=a.mixstyle, randconv=a.randconv, pu=a.pu, dual=a.dual, supcon=a.supcon, pi=pi, pu_prior_mult=a.pu_prior_mult)
    if a.holdout_fold >= 0:
        hm = ((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
        S, _ = predict2(model, [x[hm] for x in arrs]); r = eval_holdout(meta[hm], S); res.update(r); log("HOLDOUT", json.dumps(r))
        d = meta.loc[hm, ["image_key", "obj_idx", "is_hotspot"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "holdout_scores.parquet"))
    if not a.no_test:
        tm = (meta.split == "test").values
        if a.test_limit: tm = tm & (np.cumsum(tm) <= a.test_limit)
        S, E = predict2(model, [x[tm] for x in arrs])
        d = meta.loc[tm, ["image_key", "obj_idx"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "test_scores.parquet")); np.save(os.path.join(od, "test_emb.npy"), E)
        log("test scores", d.shape, "test_emb", E.shape, E.dtype, "finite", bool(np.isfinite(E.astype(np.float32)).all()))
    json.dump(res, open(os.path.join(od, "result.json"), "w")); log("DONE", json.dumps(res))

if __name__ == "__main__": main()
