"""step3 的 M-b 訓練，唯一差別：每個 batch 先對 50% 樣本做『自動拉伸 + 偽色往返』(rt_aug.batch_aug, CPU)，再走 step3 原本的 GPU 增強與 per-crop p1-p99。"""
import numpy as np, torch, torch.nn.functional as F, time
from train_cnx import make_model, prep, predict, labels, SRC, augment, stretch  # noqa
from rt_aug import batch_aug

def train_rt(imgs, y, src, seed, epochs=8, per_epoch=12000, bs=128, lr=2e-4, pos_frac=0.35, dev="cuda", log=print, aug_p=0.5):
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    w = np.zeros(len(y)); srcs = [s for s in np.unique(src)]
    for s in srcs:
        for c, fr in [(1, pos_frac), (0, 1 - pos_frac)]:
            m = (src == s) & (y == c)
            if m.sum(): w[m] = (1 / len(srcs)) * fr / m.sum()
    w /= w.sum()
    Y = torch.from_numpy(y).float().to(dev)
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (per_epoch // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(); t0 = time.time()
    rng = np.random.RandomState(seed); arng = np.random.RandomState(seed + 1000)
    for ep in range(epochs):
        model.train(); tot = 0
        for _ in range(per_epoch // bs):
            idx_np = rng.choice(len(y), bs, p=w)
            xb = torch.from_numpy(batch_aug(imgs[idx_np], arng, aug_p)).to(dev)
            x = prep(xb, True, g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(model(x).float().squeeze(1), Y[torch.from_numpy(idx_np).to(dev)])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        log(f"   ep{ep} loss {tot/(per_epoch//bs):.4f} t={time.time()-t0:.0f}s")
    return model
