"""上下文分類器（ctx CNN）：模組＋鄰居視窗的 4 通道 ConvNeXt-T。

用途
  由 train_t4.py 派生，差異：輸入 (N,2,112,112)——ch0＝以模組為中心、3 倍邊長視窗的影像（含鄰居，保留相對亮度），
  ch1＝本模組遮罩；ConvNeXt-T stem 擴成 4 通道（第 4 通道權重零初始化，起點等同 T4）；沒有 --norm（拉伸已在 pack 內）。
  最終提交鏈用「ctx_i」：官方＋外部，sim_ratio=0（不含合成場景），seed 0 與 1，--ext_val；
  其 test 分數用於灰階 +300（sub84b）與後續灰階實體選取。sim 相關選項（--sim_ratio、--smoke_sim）保留但最終鏈沒用。
輸入  --pack ctx 包資料夾（build_ctx_pack.py 的輸出：{train,ext,test}_ctx.npy 與 ctx_meta.parquet）
輸出（--out/<run>/）  last.pt、test_scores.parquet、train.log、result.json
指令範例
  python ranking/cnn/train_ctx.py --run ctx_i_s0 --seed 0 --ext_val --pack work/ranking/ctx_pack
  python ranking/cnn/train_ctx.py --run ctx_i_s1 --seed 1 --ext_val --pack work/ranking/ctx_pack
超參數出處：同 train_t4.py（20 epoch x 40,960，預設即是）；比賽期間的實驗紀錄（上下文 CNN 的設計說明），不隨包。
硬體與時間：GPU 伺服器 RTX8000，12 run、約 9–10 分／run（當時的實驗計畫 的預估，非實測；推論）。
已知不確定性
  - ctx_meta.parquet 需由 merge_pack_meta 後的 pack_meta 與 ctx 包的 *_ctx_meta.parquet 合併（見 ranking/README.md）。
  - --ext_val 依 crc32(image_key)%10==0 把 pvhsd／thermosolar 的整張圖留作外部驗證；不保證逐位元重現。
"""
import argparse, json, os, sys, time, zlib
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
        i = int(self.pool[i]); g = np.array(self.arr[i])   # (2,S,S)
        if self.train and np.random.RandomState(s).rand() < CFG["p_rt"]:
            g[0] = roundtrip(g[0], np.random.RandomState(s + 1))   # 只對影像通道做偽色往返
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
    sm = (meta.split == "sim").values
    y[sm & (meta.is_hotspot.values == 1), HI["local_spot"]] = 1; m[sm, :] = 1   # sim：熱斑只當 local_spot 正例，其餘全頭負例（同官方 train）
    for s, hs in SRC_HEADS.items():
        r = (meta.split == "ext").values & (meta.source.values == s)
        for h in hs: m[r, HI[h]] = 1
        for g in set(HEADS) & set(meta.def_group[r].unique()): y[r & (meta.def_group.values == g), HI[g]] = 1
    return y, m

def weights(meta, keep, sim_ratio=0.0):
    """官方 train：(is_hotspot, entity_id) 內每個 entity 總權重相同；熱斑群占官方質量 off_hot_frac。
    ext：每個 dup_cluster 總權重相同。官方:ext = off_mass:(1-off_mass)。"""
    w = np.zeros(len(meta))
    def eq(sel, key):
        sub = meta[sel]; cnt = sub.groupby(key).size(); ncl = len(cnt)
        w[sel.values] = 1.0 / (ncl * sub[key].map(cnt).values)
    tr = (meta.split == "train") & keep
    for hv, fr in [(1, CFG["off_hot_frac"]), (0, 1 - CFG["off_hot_frac"])]:
        sel = tr & (meta.is_hotspot == hv); eq(sel, "entity_id"); w[sel.values] *= CFG["off_mass"] * fr
    ex = (meta.split == "ext") & keep; eq(ex, "dup_cluster"); w[ex.values] *= (1 - CFG["off_mass"])
    w = w / w.sum()
    if sim_ratio > 0:
        sm = ((meta.split == "sim") & keep).values; w *= (1 - sim_ratio)
        for hv, fr in [(1, CFG["off_hot_frac"]), (0, 1 - CFG["off_hot_frac"])]:
            sel = sm & (meta.is_hotspot.values == hv); w[sel] = sim_ratio * fr / max(sel.sum(), 1)
    return w / w.sum()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def prep(xb, train, gen=None):
    x = xb.float() / 255.0   # (B,2,S,S)：ch0 影像、ch1 遮罩
    if train:
        B = x.shape[0]; d = x.device
        r = lambda lo, hi: torch.rand(B, 1, 1, 1, device=d, generator=gen) * (hi - lo) + lo
        for dim in (3, 2):
            f = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(f, x.flip(dim), x)
        t_ = torch.rand(B, 1, 1, 1, device=d, generator=gen) < 0.5; x = torch.where(t_, x.transpose(2, 3), x)  # 翻轉 x 轉置 = 8 種二面體
        img = (x[:, :1] * r(*CFG["bright"]) + r(*CFG["shift"])).clamp(0, 1); x = torch.cat([img, x[:, 1:]], 1)   # 亮度只動影像通道
    x = F.interpolate(x, size=(CFG["size"], CFG["size"]), mode="bilinear", align_corners=False)
    img = x[:, :1].repeat(1, 3, 1, 1); img = (img - MEAN.to(x.device)) / STD.to(x.device)
    msk = (x[:, 1:] > 0.5).float()
    return torch.cat([img, msk], 1).contiguous(memory_format=torch.channels_last)

def make_model():
    import timm
    m = timm.create_model("convnext_tiny", pretrained=True, num_classes=len(HEADS), drop_path_rate=CFG["drop_path"])
    old = m.stem[0]; new = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_(); new.weight[:, :3] = old.weight
        if old.bias is not None: new.bias.copy_(old.bias)
    m.stem[0] = new
    return m

@torch.no_grad()
def predict(model, arr, bs=512, dev="cuda"):
    model.eval(); out = []
    for i in range(0, len(arr), bs):
        xb = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.float16): out.append(torch.sigmoid(model(prep(xb, False)).float()).cpu())
    return torch.cat(out).numpy()

def ext_val_mask(meta):
    """同 r80a common.ext_val_mask：pvhsd／thermosolar 依 crc32(image_key)%10==0 整張排除。"""
    m = ((meta.split == "ext") & meta.source.isin(["pvhsd", "thermosolar"])).values
    h = np.array([zlib.crc32(str(k).encode()) % 10 == 0 for k in meta.image_key.values])
    return m & h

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
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--per_epoch", type=int, default=40960)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--pack", default="work/ranking/ctx_pack")
    ap.add_argument("--out", default="work/ranking/runs"); ap.add_argument("--no_test", action="store_true"); ap.add_argument("--sim_ratio", type=float, default=0.0); ap.add_argument("--smoke_sim", action="store_true"); ap.add_argument("--ext_val", action="store_true")
    a = ap.parse_args()
    od = os.path.join(a.out, a.run); os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, "train.log"), "a")
    def log(*s):
        t = " ".join(str(x) for x in s); print(t, flush=True); logf.write(t + "\n"); logf.flush()
    log("ARGS", json.dumps(vars(a)), "CFG", json.dumps(CFG), "torch", torch.__version__)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    meta = pd.read_parquet(os.path.join(a.pack, "ctx_meta.parquet"))
    sps = ["train", "ext", "test"] + (["sim"] if a.sim_ratio > 0 or a.smoke_sim else [])
    meta = meta[meta.split.isin(sps)].reset_index(drop=True)
    base = {}; o = 0; xs = {}
    for sp in sps:
        xs[sp] = np.load(os.path.join(a.pack, f"{sp}_ctx.npy"), mmap_mode="r"); base[sp] = o; o += len(xs[sp])
    arr = np.empty((o, 2, 112, 112), np.uint8)   # 預先配置，避免 concatenate 時記憶體加倍
    for sp in sps: arr[base[sp]:base[sp] + len(xs[sp])] = xs[sp]
    del xs
    meta["g"] = meta["split"].map(base).values + meta["offset"].values
    meta = meta.sort_values("g").reset_index(drop=True); assert (meta.g.values == np.arange(len(meta))).all()
    y, m = build_labels(meta)
    keep = np.ones(len(meta), bool)
    if a.holdout_fold >= 0: keep = ~((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
    if a.ext_val: keep = keep & ~ext_val_mask(meta)
    w = weights(meta, pd.Series(keep, index=meta.index), a.sim_ratio); w[~keep] = 0; w /= w.sum()
    pool = np.where(w > 0)[0]; p = w[pool]
    log(f"rows={len(meta)} pool={len(pool)} mass official={w[(meta.split=='train').values].sum():.3f} ext={w[(meta.split=='ext').values].sum():.3f} "
        f"official_hot_mass={w[((meta.split=='train')&(meta.is_hotspot==1)).values].sum():.3f} sim={w[(meta.split=='sim').values].sum():.3f}")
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
        bsamp.epoch = ep; model.train(); nb = 0; tw = time.time()
        for xb, yb, mb in dl:
            xb = xb.to(dev, non_blocking=True); yb = yb.to(dev, non_blocking=True); mb = mb.to(dev, non_blocking=True)
            x = prep(xb, True, gen)
            with torch.autocast("cuda", dtype=torch.float16): lo = model(x)
            l = (F.binary_cross_entropy_with_logits(lo.float(), yb, reduction="none") * mb).sum() / mb.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"]); scaler.step(opt); scaler.update(); sched.step()
            st += 1; nb += 1
            if st % 100 == 0 or (a.max_steps and st % 10 == 0):
                log(f"  step {st}/{total} loss {l.item():.4f} {(time.time()-tw)/nb:.3f}s/step lr {sched.get_last_lr()[0]:.2e} vram {torch.cuda.max_memory_allocated()/2**30:.2f}GB")
            if a.max_steps and st >= a.max_steps: stop = True; break
        log(f"ep{ep} done {st} steps t={time.time()-t0:.0f}s")
        if stop: break
    log(f"train_time_s {time.time()-t0:.0f}")
    torch.save(model.state_dict(), os.path.join(od, "last.pt"))
    if stop:   # smoke：仍走一遍推論路徑（少量），確認形狀與輸出可用
        tm = np.where((meta.split == "test").values)[0][:256]; S = predict(model, arr[tm]); log("smoke predict", S.shape, float(S.mean()))
        assert np.isfinite(S).all(); log("SMOKE_OK"); return
    res = dict(run=a.run, sim_ratio=a.sim_ratio, seed=a.seed, holdout_fold=a.holdout_fold, train_time_s=time.time() - t0, epochs=a.epochs, per_epoch=a.per_epoch)
    if a.holdout_fold >= 0:
        hm = ((meta.split == "train") & (meta.fold_hs == a.holdout_fold)).values
        S = predict(model, arr[hm]); r = eval_holdout(meta[hm], S); res.update(r); log("HOLDOUT", json.dumps(r))
        d = meta.loc[hm, ["image_key", "obj_idx", "is_hotspot"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "holdout_scores.parquet"))
    if a.ext_val:
        from sklearn.metrics import roc_auc_score, average_precision_score
        em = ext_val_mask(meta) & ((meta.def_group == "local_spot") | (meta.def_group == "normal")).values
        S = predict(model, arr[em]); yy = (meta.def_group.values[em] == "local_spot").astype(int); s_ = S[:, HI["local_spot"]]
        r = dict(ext_val_n=int(len(yy)), ext_val_pos=int(yy.sum()), ext_val_auc=float(roc_auc_score(yy, s_)), ext_val_ap=float(average_precision_score(yy, s_)))
        res.update(r); log("EXTVAL", json.dumps(r))
        d = meta.loc[em, ["source", "image_key", "obj_idx", "def_group"]].reset_index(drop=True); d["local_spot"] = s_; d.to_parquet(os.path.join(od, "extval_scores.parquet"))
    if not a.no_test:
        tm = (meta.split == "test").values; S = predict(model, arr[tm])
        d = meta.loc[tm, ["image_key", "obj_idx"]].reset_index(drop=True)
        for h, j in HI.items(): d[h] = S[:, j]
        d.to_parquet(os.path.join(od, "test_scores.parquet")); log("test scores", d.shape)
    json.dump(res, open(os.path.join(od, "result.json"), "w")); log("DONE", json.dumps(res))

if __name__ == "__main__": main()
