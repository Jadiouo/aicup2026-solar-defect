"""M-b: ConvNeXt-T fine-tune on 112x112 gray crops with per-crop p1-p99 stretch. GPU-side augmentation."""
import numpy as np, torch, torch.nn.functional as F, time
POS1 = {"raptor": {"Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi"}, "suas": {"Cell", "Multi-Cell"}, "comp": {"hotspot"}}
NEG = {"raptor": {"No-Anomaly"}, "suas": {"Normal"}, "comp": {"solar_panel"}}
SRC = {"comp": 0, "raptor": 1, "suas": 2}

def labels(ds, cls):
    y = np.full(len(ds), -1)
    for n in POS1:
        m = ds == n
        y[m & np.isin(cls, list(POS1[n]))] = 1
        y[m & np.isin(cls, list(NEG[n]))] = 0
    return y

def stretch(x):  # x (B,1,H,W) float in [0,1]; per-crop p1-p99
    f = x.flatten(1)
    lo = torch.quantile(f, 0.01, dim=1).view(-1, 1, 1, 1); hi = torch.quantile(f, 0.99, dim=1).view(-1, 1, 1, 1)
    return ((x - lo) / (hi - lo + 1e-3)).clamp(0, 1)

def augment(x, g):
    B = x.shape[0]
    r = lambda lo, hi: (torch.rand(B, 1, 1, 1, device=x.device, generator=g) * (hi - lo) + lo)
    flip = torch.rand(B, device=x.device, generator=g) < 0.5; x = torch.where(flip.view(-1,1,1,1), x.flip(3), x)
    flip = torch.rand(B, device=x.device, generator=g) < 0.5; x = torch.where(flip.view(-1,1,1,1), x.flip(2), x)
    x = x.clamp(0, 1) ** r(0.6, 1.7)                                   # gamma
    x = x * r(0.7, 1.3) + r(-0.15, 0.15)                              # contrast/brightness
    hot = (torch.rand(B,1,1,1, device=x.device, generator=g) < 0.4).float()
    x = x + hot * r(0.0, 0.35)                                        # global heating offset
    sat = (torch.rand(B,1,1,1, device=x.device, generator=g) < 0.4).float()
    x = x * (1 + sat * r(0.0, 1.0))                                   # white-end saturation
    x = x.clamp(0, 1)
    # blur + low-res simulation on chunks
    out = []
    for ch in x.chunk(4):
        if torch.rand(1, generator=g, device=x.device).item() < 0.6:
            s = int(torch.randint(24, 112, (1,), generator=g, device=x.device).item())
            ch = F.interpolate(F.interpolate(ch, size=(s, max(16, int(s * 0.6))), mode="area"), size=ch.shape[-2:], mode="bilinear", align_corners=False)
        out.append(ch)
    x = torch.cat(out)
    x = x + torch.randn(x.shape, device=x.device, generator=g) * 0.01
    return x.clamp(0, 1)

def make_model():
    import timm
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=1, drop_path_rate=0.1)

def prep(xb, train, g=None):
    x = xb.float().unsqueeze(1) / 255.0
    if train: x = augment(x, g)
    x = stretch(x)
    x = x.repeat(1, 3, 1, 1)
    m = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1); s = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
    return (x - m) / s

@torch.no_grad()
def predict(model, imgs_u8, bs=512, dev="cuda"):
    model.eval(); out = []
    for i in range(0, len(imgs_u8), bs):
        xb = torch.from_numpy(imgs_u8[i:i+bs]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(prep(xb, False)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()

def train(imgs, y, src, seed, epochs=8, per_epoch=12000, bs=128, lr=2e-4, pos_frac=0.35, dev="cuda", log=print):
    """imgs uint8 (N,112,112); y 0/1; src 0/1/2. Each present source ~1/3, within-source pos_frac positives."""
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    w = np.zeros(len(y))
    srcs = [s for s in np.unique(src)]
    for s in srcs:
        for c, fr in [(1, pos_frac), (0, 1 - pos_frac)]:
            m = (src == s) & (y == c)
            if m.sum(): w[m] = (1 / len(srcs)) * fr / m.sum()
    w /= w.sum()
    X = torch.from_numpy(imgs).to(dev); Y = torch.from_numpy(y).float().to(dev)
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (per_epoch // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(); t0 = time.time(); st = 0
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        model.train(); tot = 0
        for _ in range(per_epoch // bs):
            idx = torch.from_numpy(rng.choice(len(y), bs, p=w)).to(dev)
            x = prep(X[idx], True, g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model(x).float().squeeze(1), Y[idx])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); st += 1
        log(f"   ep{ep} loss {tot/(per_epoch//bs):.4f} t={time.time()-t0:.0f}s")
    return model
