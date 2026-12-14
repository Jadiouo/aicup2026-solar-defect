"""重訓分數與原分數的差異：逐模型與 6 模型 logit 平均，分偽色／灰階，報 Spearman、Pearson、前 N 名重疊；另算「原模型彼此（只換 seed）」當雜訊基準。
用法: python compare_scores.py --orig ORIG_DIR --new NEW_DIR --test-meta test_meta.csv --kind D|C --out result.json
  ORIG_DIR／NEW_DIR 內各有 out_{tag}_full.npz（鍵 test、hf）；tag = {kind}{h}s{s}，h∈{0,1}、s∈{0,1,2}。
前 N 名重疊：在偽色（或灰階）列內各自取分數最高 N 個，看兩次的交集個數（N 取 100、300、800、2000）。"""
import argparse, json, itertools, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
NS = (100, 300, 800, 2000)
def metrics(a, b, ps):
    out = {}
    for nm, m in (('all', np.ones(len(a), bool)), ('pseudo', ps), ('gray', ~ps)):
        x, y = a[m], b[m]; r = dict(n=int(m.sum()), spearman=float(spearmanr(x, y)[0]), pearson=float(pearsonr(x, y)[0]))
        for N in NS:
            if N < len(x): r[f'top{N}'] = int(len(set(np.argsort(-x)[:N]) & set(np.argsort(-y)[:N])))
        out[nm] = r
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--orig', required=True); ap.add_argument('--new', required=True); ap.add_argument('--test-meta', required=True)
    ap.add_argument('--kind', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    ps = pd.read_csv(a.test_meta).ps.values.astype(bool); K = a.kind; tags = [f'{K}{h}s{s}' for h in (0, 1) for s in (0, 1, 2)]
    ld = lambda d, t, k: np.load(f'{d}/out_{t}_full.npz')[k].astype(np.float64)
    res = dict(per_model={}, ensemble={}, orig_seed_noise={}, orig_half_noise={})
    have = [t for t in tags if __import__('os').path.exists(f'{a.new}/out_{t}_full.npz')]
    for t in have:
        res['per_model'][t] = metrics(ld(a.orig, t, 'test'), ld(a.new, t, 'test'), ps)
        x, y = ld(a.orig, t, 'hf'), ld(a.new, t, 'hf'); res['per_model'][t]['hf'] = dict(spearman=float(spearmanr(x, y)[0]), pearson=float(pearsonr(x, y)[0]))
    if len(have) == len(tags):
        eo = np.mean([ld(a.orig, t, 'test') for t in tags], 0); en = np.mean([ld(a.new, t, 'test') for t in tags], 0); res['ensemble'] = metrics(eo, en, ps)
    # 原模型彼此的差異：同半邊不同 seed（只換 seed）、不同半邊同 seed（換外部資料的半邊）
    for key, pairs in (('orig_seed_noise', [(f'{K}{h}s{s}', f'{K}{h}s{t}') for h in (0, 1) for s, t in itertools.combinations((0, 1, 2), 2)]),
                       ('orig_half_noise', [(f'{K}0s{s}', f'{K}1s{s}') for s in (0, 1, 2)])):
        ms = [metrics(ld(a.orig, p, 'test'), ld(a.orig, q, 'test'), ps) for p, q in pairs]
        res[key] = {nm: {k: float(np.mean([m[nm][k] for m in ms])) for k in ms[0][nm]} for nm in ('all', 'pseudo', 'gray')}
    # 集成層級的雜訊基準：原來的兩個半邊各自的 3 模型平均互比（各自只有 3 個 seed）
    e0 = np.mean([ld(a.orig, f'{K}0s{s}', 'test') for s in (0, 1, 2)], 0); e1 = np.mean([ld(a.orig, f'{K}1s{s}', 'test') for s in (0, 1, 2)], 0); res['orig_ens_half0_vs_half1'] = metrics(e0, e1, ps)
    json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res['ensemble'] or res['per_model'], indent=1)[:1500])
if __name__ == '__main__': main()
