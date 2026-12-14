"""灰階實體表的「循環一致性」修剪（產生最終灰階實體表 v2）。

用途
  對 build_entities.py 的邊表找「A-B、B-C、A-C 三條邊」的三角形，檢查 A→B→C 的模組對應是否與 A→C 一致。
  先在 train 上驗證（點估計 >= 0.97 且「B→C 偏一格」負對照 < 0.3 才通過），通過後才對 test 灰階
  把不一致三角形（>= 20% 被評估模組不一致）中 n_inl 最少的影像對整對剪掉，其餘邊用同一 Kruskal 重串。
輸入（--out 資料夾，即 build_entities.py 的輸出）
  edges_train.parquet；edges_test_gray.parquet、entities_test_gray.parquet
  --polys 偵測基準提交檔（取 test 模組中心）、--data-root 競賽資料夾（取 train 標註中心）
輸出
  cycle_report.txt（--out 內）、--out-csv（預設 work/ranking/entities/test_entity_v2.csv，欄位 image_key,obj_idx,entity_new）
指令範例
  python ranking/entities/cycle_check.py --out work/ranking/entities
已知不確定性
  - 三條邊同方向系統性偏移（整片陣列偏一格）抓不到；三邊來自同一幾何，獨立性有限（比賽期間的實驗紀錄（不隨包））。
  - 比賽期間此步只影響 7 個原實體。
"""
import argparse, json, numpy as np, pandas as pd, itertools
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='work/ranking/entities'); ap.add_argument('--cap', type=int, default=3000)
ap.add_argument('--polys', default='work/chain/sub48_best.json'); ap.add_argument('--data-root', default='data')
ap.add_argument('--out-csv', default='work/ranking/entities/test_entity_v2.csv'); a = ap.parse_args()
def maps(E):
    M = {}; N = {}
    for r in E.itertuples():
        M.setdefault((r.xa, r.xb), {})[r.ia] = r.ib; M.setdefault((r.xb, r.xa), {})[r.ib] = r.ia
        N[(r.xa, r.xb)] = N[(r.xb, r.xa)] = r.n_inl
    return M, N
def triangles(M):
    adj = {}
    for (x, y) in M: adj.setdefault(x, set()).add(y)
    T = set()
    for x in adj:
        for y in adj[x]:
            if y > x:
                for z in adj[x] & adj[y]:
                    if z > y: T.add((x, y, z))
    return sorted(T)
def centers(split, keys):
    if split == 'train':
        return {k: np.array([np.mean(s['points'], 0) for s in json.load(open(f'{a.data_root}/{k.replace("/image/","/label/")[:-4]}.json'))['shapes']]) for k in keys}
    sub = json.load(open(a.polys, encoding='utf-8')); return {k: np.array([np.mean(o['points'], 0) for o in sub[k]]) for k in keys}
def evalT(T, M, cen, shift=False):
    res = []
    for (A, B, C) in T:
        ab, bc, ac = M[(A, B)], M[(B, C)], M[(A, C)]; ok = n = 0
        for m, b in ab.items():
            if b in bc and m in ac:
                c = bc[b]
                if shift:
                    d = np.linalg.norm(cen[C] - cen[C][c], axis=1); d[c] = 1e18; c = int(d.argmin())
                n += 1; ok += (c == ac[m])
        res.append((ok, n))
    return np.array(res)
def boot(R, nb=2000):
    r = np.random.default_rng(0); s = []
    for _ in range(nb):
        ix = r.integers(0, len(R), len(R)); t = R[ix]; s.append(t[:, 0].sum() / max(t[:, 1].sum(), 1))
    return R[:, 0].sum() / R[:, 1].sum(), *np.percentile(s, [2.5, 97.5])
rep = []
E = pd.read_parquet(f'{a.out}/edges_train.parquet'); M, N = maps(E); T = triangles(M)
rng = np.random.default_rng(0); n_all = len(T)
if len(T) > a.cap: T = [T[i] for i in rng.choice(len(T), a.cap, replace=False)]
cen = centers('train', sorted({x for t in T for x in t}))
R = evalT(T, M, cen); keep = R[:, 1] > 0; R0 = R[keep]; r, lo, hi = boot(R0)
Rs = evalT(T, M, cen, shift=True)[keep]; rs, los, his = boot(Rs)
rep.append(f'- train 三角形總數 {n_all}，抽 {len(T)}，有評估模組者 {int(keep.sum())}，評估模組 {int(R0[:,1].sum())}')
rep.append(f'- 一致率 {r:.4f}（95% CI {lo:.4f}–{hi:.4f}）；不一致率 {1-r:.4f}')
rep.append(f'- 負對照（B→C 偏一格）一致率 {rs:.4f}（CI {los:.4f}–{his:.4f}）；偵測力 {1-rs:.3f}')
passed = lo >= 0.97 - 1e-9 or r >= 0.97; passed = r >= 0.97 and rs < 0.3
rep.append(f'- 通過（點估計 ≥0.97 且對照 <0.3）：{"是" if passed else "否"}；CI 下界 {"≥" if lo>=0.97 else "<"}0.97')
if passed:
    Et = pd.read_parquet(f'{a.out}/edges_test_gray.parquet'); et = pd.read_parquet(f'{a.out}/entities_test_gray.parquet'); Mt, Nt = maps(Et); Tt = triangles(Mt)
    cent = centers('test', sorted({x for t in Tt for x in t})); Rt = evalT(Tt, Mt, cent); kt = Rt[:, 1] > 0
    rt = Rt[kt]; rep.append(f'- test 灰階：三角形 {len(Tt)}，有評估 {int(kt.sum())}，一致率 {rt[:,0].sum()/rt[:,1].sum():.4f}')
    Tk = [t for t, k in zip(Tt, kt) if k]; bad = [t for t, (o, n) in zip(Tk, rt) if (n - o) / n >= 0.2]
    cut = set()
    for (A, B, C) in bad: cut.add(min([(Nt[(A, B)], (A, B)), (Nt[(B, C)], (B, C)), (Nt[(A, C)], (A, C))])[1])
    cutn = {tuple(sorted(c)) for c in cut}; rep.append(f'- 不一致三元組 {len(bad)}，剪影像對 {len(cutn)}')
    pk = Et.apply(lambda r: tuple(sorted((r.xa, r.xb))), axis=1); EK = Et[~pk.isin(cutn)]
    idx = {(k, i): n for n, (k, i) in enumerate(zip(et.image_key, et.obj_idx))}; par = list(range(len(idx))); imgs = [{k} for k in et.image_key]
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    def kr(E_):
        for n in range(len(par)): par[n] = n
        for n, k in enumerate(et.image_key): imgs[n] = {k}
        w = E_.iou * E_.n_inl / (E_.n_inl + 50) * (1 - 0.3 * (E_.second > 0.3))
        for r_ in E_.assign(w=w).sort_values('w', ascending=False).itertuples():
            ra, rb = f(idx[(r_.xa, r_.ia)]), f(idx[(r_.xb, r_.ib)])
            if ra == rb or (imgs[ra] & imgs[rb]): continue
            if len(imgs[ra]) < len(imgs[rb]): ra, rb = rb, ra
            par[rb] = ra; imgs[ra] |= imgs[rb]
        return np.unique([f(i) for i in range(len(par))], return_inverse=True)[1]
    same = (pd.factorize(kr(Et))[0] == pd.factorize(et.entity_new)[0]).all(); e1 = kr(EK)
    rep.append(f'- 重串（不剪）與 entity_new 一致：{same}；剪後實體數 {len(set(e1))}（原 {et.entity_new.nunique()}）')
    ct = et.assign(v2=e1).groupby('entity_new').v2.nunique(); rep.append(f'- 原實體被拆成多個的有 {int((ct>1).sum())} 個')
    et[['image_key', 'obj_idx']].assign(entity_new=e1).to_csv(a.out_csv, index=False)
open(f'{a.out}/cycle_report.txt', 'w').write('\n'.join(rep)); print('\n'.join(rep))
