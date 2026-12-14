"""多架構成員訓練。沿用 step3 增強 + per-crop p1-p99 + step3b 偽色往返；差別：輸入縮放到 size、可換架構、可改 epoch。"""
import numpy as np, torch, torch.nn.functional as F, time
from train_cnx import prep as _prep, labels, SRC  # noqa  (step3)
from rt_aug import batch_aug

CFG = {
    # name: (timm name, kwargs, size, epochs, lr_body, lr_head)
    "cnx160": ("convnext_tiny", dict(drop_path_rate=0.1), 160, 16, 2e-4, 2e-4),
    "effb2": ("efficientnet_b2", dict(drop_path_rate=0.1), 160, 16, 6e-4, 6e-4),
    "effb2b": ("efficientnet_b2", dict(drop_path_rate=0.1), 160, 12, 2e-4, 2e-4),
    "res50": ("resnet50.a1_in1k", dict(), 160, 12, 3e-4, 3e-4),
    "cnx112": ("convnext_tiny", dict(drop_path_rate=0.1), 112, 16, 2e-4, 2e-4),
    "dinob": ("vit_base_patch14_dinov2.lvd142m", dict(img_size=154), 154, 12, 4e-5, 1e-3),
    "vits": ("vit_small_patch16_224.augreg_in21k_ft_in1k", dict(img_size=160), 160, 12, 6e-5, 1e-3),
    "dino":  ("vit_small_patch14_dinov2.lvd142m", dict(img_size=154), 154, 12, 6e-5, 1e-3),
}

def make_model(name):
    import timm
    tn, kw, *_ = CFG[name]
    m = timm.create_model(tn, pretrained=True, num_classes=1, **kw)
    if name.startswith("dino") or name == "vits":
        for p in m.parameters(): p.requires_grad = False
        for b in m.blocks[-4:]:
            for p in b.parameters(): p.requires_grad = True
        for mod in (m.norm, m.head):
            for p in mod.parameters(): p.requires_grad = True
        for p in getattr(m, "fc_norm", torch.nn.Identity()).parameters(): p.requires_grad = True
    return m

def prep(xb, train, g, size):
    x = _prep(xb, train, g)  # (B,3,112,112) normalized
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False) if size != x.shape[-1] else x

@torch.no_grad()
def predict(model, imgs_u8, size, bs=256, dev="cuda"):
    model.eval(); out = []
    for i in range(0, len(imgs_u8), bs):
        xb = torch.from_numpy(imgs_u8[i:i+bs]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(prep(xb, False, None, size)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()

def train(name, imgs, y, src, seed, per_epoch=12000, bs=128, pos_frac=0.35, dev="cuda", log=print, aug_p=0.5):
    _, _, size, epochs, lr, lr_head = CFG[name]
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    w = np.zeros(len(y)); srcs = list(np.unique(src))
    for s in srcs:
        for c, fr in [(1, pos_frac), (0, 1 - pos_frac)]:
            m = (src == s) & (y == c)
            if m.sum(): w[m] = (1 / len(srcs)) * fr / m.sum()
    w /= w.sum()
    Y = torch.from_numpy(y).float().to(dev)
    model = make_model(name).to(dev)
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    opt = torch.optim.AdamW([dict(params=body, lr=lr), dict(params=head, lr=lr_head)], weight_decay=0.05)
    steps = epochs * (per_epoch // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_head], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(); t0 = time.time()
    rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 1000)
    for ep in range(epochs):
        model.train(); tot = 0
        for _ in range(per_epoch // bs):
            idx_np = rng.choice(len(y), bs, p=w)
            xb = torch.from_numpy(batch_aug(imgs[idx_np], arng, aug_p)).to(dev)
            x = prep(xb, True, g, size)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model(x).float().squeeze(1), Y[torch.from_numpy(idx_np).to(dev)])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        log(f"   {name} ep{ep} loss {tot/(per_epoch//bs):.4f} t={time.time()-t0:.0f}s")
    return model
