"""用存下來的 fp16 權重算逐框 logit（與訓練檔 train20.py／train21.py 的 predict 相同：原圖＋水平翻轉＋垂直翻轉三種視角的 logit 平均）。
  第二分類器（D，tag D{h}s{s}）：python infer.py --kind D --weights retrain_D0s0_full.pt --patch test_patch.npy --fmed test_fmed.npy --out scores.npy
  第三分類器（C，tag C{h}s{s}）：python infer.py --kind C --weights retrain_C0s0_full.pt --patch test_win.npy --mask test_msk.npy --fmed test_fmed.npy --out scores.npy
輸入陣列由 prep22.py（D：data22/test_patch.npy，形狀 (n,96,48)）或 prep21.py（C：data21/test_win.npy 與 test_msk.npy，形狀 (n,112,112)）產生。
有 CUDA 時用 bfloat16 autocast（與訓練時相同），否則用 fp32 CPU。函式本體由 train20.py／train21.py 複製（只取預測用到的部分）。"""
import argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, torchvision
SCALE = 50.
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

def qnt(p, m, qq):
    flat = p.masked_fill(~m, float('inf')).flatten(1); srt = torch.sort(flat, 1).values; cnt = m.flatten(1).sum(1).clamp(min=1)
    return srt.gather(1, ((cnt - 1).float() * qq).long().unsqueeze(1)).squeeze(1)

def make_input_D(p, fm, RH=128):      # train20.make_input(train=False)
    RW = RH // 2; m = p > 0
    lo = qnt(p, m, 0.01); hi = qnt(p, m, 0.995); med = qnt(p, m, 0.5)
    c0 = ((p - lo[:, None, None]) / (hi - lo).clamp(min=3)[:, None, None]).clamp(0, 1)
    c1 = ((p - fm[:, None, None]) / SCALE).clamp(-3, 3); c2 = ((p - med[:, None, None]) / SCALE).clamp(-3, 3)
    x = torch.stack([c0, c1, c2], 1) * m[:, None].float()
    return Fn.interpolate(x, size=(RH, RW), mode='bilinear', align_corners=False)

def make_input_C(p, mk, fm):          # train21.make_input(train=False)
    m = p > 0; mk = mk.float()
    lo = qnt(p, m, 0.01); hi = qnt(p, m, 0.995)
    mm = m & (mk > 0.5); med = qnt(p, mm, 0.5); wmed = qnt(p, m, 0.5); med = torch.where(torch.isfinite(med) & (mm.flatten(1).sum(1) > 0), med, wmed)
    c0 = ((p - lo[:, None, None]) / (hi - lo).clamp(min=3)[:, None, None]).clamp(0, 1)
    c1 = ((p - fm[:, None, None]) / SCALE).clamp(-3, 3); c2 = ((p - med[:, None, None]) / SCALE).clamp(-3, 3)
    x = torch.stack([c0, c1, c2], 1) * m[:, None].float()
    return torch.cat([x, mk[:, None]], 1)

def new_model(kind):
    m = torchvision.models.convnext_tiny(weights=None, stochastic_depth_prob=0.3)
    m.classifier[2] = nn.Linear(768, 1)
    if kind == 'C':
        old = m.features[0][0]; new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None); m.features[0][0] = new
    return m

@torch.no_grad()
def predict(model, kind, P, Fm, Mk=None, bs=512):
    model.eval(); out = []
    for i in range(0, len(P), bs):
        p = torch.from_numpy(np.asarray(P[i:i + bs])).to(dev).float(); fm = torch.from_numpy(np.asarray(Fm[i:i + bs])).to(dev)
        x = make_input_D(p, fm) if kind == 'D' else make_input_C(p, torch.from_numpy(np.asarray(Mk[i:i + bs])).to(dev), fm)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            z = (model(x).float() + model(x.flip(3)).float() + model(x.flip(2)).float()) / 3
        out.append(z.squeeze(1).cpu())
    return torch.cat(out).numpy()

def load(kind, path):
    ck = torch.load(path, map_location='cpu'); m = new_model(kind)
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck['state_dict'].items()})
    return m.to(dev).to(memory_format=torch.channels_last), ck.get('meta', {})

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True, choices=['D', 'C']); ap.add_argument('--weights', required=True)
    ap.add_argument('--patch', required=True); ap.add_argument('--fmed', required=True); ap.add_argument('--mask'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    m, meta = load(a.kind, a.weights); P = np.load(a.patch, mmap_mode='r'); F = np.load(a.fmed); Mk = np.load(a.mask, mmap_mode='r') if a.mask else None
    z = predict(m, a.kind, P, F, Mk); np.save(a.out, z); print('saved', a.out, z.shape, 'tag', meta.get('tag'))
