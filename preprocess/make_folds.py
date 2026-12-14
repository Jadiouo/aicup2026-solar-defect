# -*- coding: utf-8 -*-
"""5 折 StratifiedGroupKFold 切分（同場景的 EO／IR 連在一起，避免洩漏）。

用途
    官方訓練集 1046 組 EO／IR 影像有大量近重複場景，隨機或連號切法會嚴重洩漏。這裡先用影像相似度
    把近重複的影像連成群，再以「群」為單位分 5 折。

方法
    - 群組：EO、IR 各自把影像縮成 128 寬縮圖，算 dHash（16x16 = 256 bit）；Hamming 距離 <= 16 的兩張連通。
      同編號的 EO 與 IR 一律連在一起（聯合群）。
    - 切分：sklearn StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)。
    - 分層標籤 y（--strat）：
        combo : 4 類（無 / 只有 crack / 只有 hotspot / 兩者皆有），預設（提交所用）
        any   : 有無 crack 或 hotspot（二元）

輸入
    data/train/{EO,IR}/image/*.jpg 與 data/train/{EO,IR}/label/*.json（labelme 格式；只讀有無 crack／hotspot）

輸出
    <out-dir>/folds.csv        欄位：stem, fold, group_id, has_crack, has_hotspot, eo_version, ir_version
    <out-dir>/fold_report.md   每折統計
    dHash 快取（--cache）

指令範例（以 PKG 根目錄為工作目錄）
    python preprocess/make_folds.py --data-root data --out-dir data/splits

    # 與提交所用切法比對（隨附一份：preprocess/reference/folds_used_for_submission.csv）
    diff data/splits/folds.csv preprocess/reference/folds_used_for_submission.csv

依賴
    numpy、pandas、Pillow、imagehash、scikit-learn

已知的不確定性
    - 切分結果取決於 scikit-learn 版本（StratifiedGroupKFold 的內部實作）與 Pillow 的縮圖（BILINEAR）。
      比賽期間本機環境為 scikit-learn 1.9.1，但產生 folds.csv 當時用的版本未留紀錄（TODO）；
      換版本後 folds.csv 可能與隨附的參考檔不同。
      訓練偵測模型時請直接使用隨附的參考檔（fold 4 為驗證折，其餘四折訓練），以確保與提交所用權重同一切法。
    - 提交用的偵測權重都以 fold != 4 的 866 組為訓練資料，fold == 4 的 180 組只做驗證與挑選 best.pt。
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

MODS = ['EO', 'IR']
THR = 16
SEED = 42
N_FOLDS = 5


def dhash_bits(path, mod):
    """draft 到 <=480x270、RGB、BILINEAR 縮到 128x72(EO)/128x102(IR)，imagehash.dhash(…, 16)。"""
    import imagehash
    im = Image.open(path)
    im.draft('RGB', (480, 270))
    im = im.convert('RGB')
    t = np.asarray(im.resize((128, 72) if mod == 'EO' else (128, 102), Image.BILINEAR))
    return imagehash.dhash(Image.fromarray(t), 16).hash.ravel()


def load_hashes(data, stems, cache):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z['stems']) == stems:
            return {m: z[m] for m in MODS}
    from multiprocessing.pool import ThreadPool
    H = {}
    with ThreadPool(4) as ex:
        for m in MODS:
            ps = [f'{data}/train/{m}/image/{s}.jpg' for s in stems]
            H[m] = np.stack(list(ex.map(lambda p: dhash_bits(p, m), ps)))
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    np.savez(cache, stems=np.array(stems), **H)
    return H


def hamming(H):
    Hf = H.astype(np.float32)
    return (Hf.shape[1] - (np.dot(Hf, Hf.T) + np.dot(1 - Hf, (1 - Hf).T))).astype(np.int32)


def joint_groups(H, thr=THR):
    n = len(H['EO'])
    p = list(range(n))

    def f(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x
    for m in MODS:
        D = hamming(H[m])
        for i, j in zip(*np.where(np.triu(D <= thr, 1))):
            p[f(i)] = f(j)
    # 同編號 EO/IR 本來就是同一個 index i，已在同一個節點上
    roots = np.array([f(i) for i in range(n)])
    first = {}
    for i, r in enumerate(roots):  # 以最小 index 重新編號，結果穩定
        first.setdefault(r, len(first))
    return np.array([first[r] for r in roots])


def load_meta(data, stems):
    rows = []
    for s in stems:
        r = {'stem': s}
        for m, lab in (('EO', 'crack'), ('IR', 'hotspot')):
            d = json.load(open(f'{data}/train/{m}/label/{s}.json', encoding='utf-8'))
            r[f'has_{lab}'] = int(any(x['label'] == lab for x in d['shapes']))
            r[f'{m.lower()}_version'] = d['version']
        rows.append(r)
    return pd.DataFrame(rows)


def make_folds(data, cache, strat='combo'):
    from sklearn.model_selection import StratifiedGroupKFold
    stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{data}/train/EO/image/*.jpg'))
    ir = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{data}/train/IR/image/*.jpg'))
    assert stems == ir, 'EO 與 IR 的影像編號不一致'
    H = load_hashes(data, stems, cache)
    df = load_meta(data, stems)
    df['group_id'] = joint_groups(H)
    y = (df.has_crack + 2 * df.has_hotspot).values if strat == 'combo' else ((df.has_crack + df.has_hotspot) > 0).astype(int).values
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    df['fold'] = -1
    for k, (_, va) in enumerate(sgkf.split(df, y, df.group_id)):
        df.loc[va, 'fold'] = k
    assert (df.fold >= 0).all()
    assert (df.groupby('group_id').fold.nunique() == 1).all(), '同群跨折'
    return df[['stem', 'fold', 'group_id', 'has_crack', 'has_hotspot', 'eo_version', 'ir_version']]


def report(df, strat):
    L = []
    P = L.append
    P('# 5 折切分報告\n')
    P(f'- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={SEED})，分層={strat}，group = EO∪IR 聯合 dHash<={THR} 連通群（同編號 EO/IR 同群）')
    P(f'- 共 {len(df)} 個編號（EO、IR 各 {len(df)} 張），{df.group_id.nunique()} 群')
    sizes = df.group_id.value_counts()
    P(f'- 群大小：單張群 {(sizes == 1).sum()} 個，>=2 張 {(sizes > 1).sum()} 個，最大 {sizes.max()}\n')
    P('## 每折統計（圖數 = 編號數，EO、IR 各一張）\n')
    P('| fold | 圖數 | crack 圖 | hotspot 圖 | 群數 | 最大群 | crack 群數 | hotspot 群數 | EO 版本 | IR 版本 |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    for k, g in df.groupby('fold'):
        gs = g.group_id.value_counts()
        ev = dict(collections.Counter(g.eo_version.str.split('.dev').str[0]))
        iv = dict(collections.Counter(g.ir_version.str.split('.dev').str[0]))
        P(f'| {k} | {len(g)} | {g.has_crack.sum()} | {g.has_hotspot.sum()} | {len(gs)} | {gs.max()} | '
          f'{g[g.has_crack == 1].group_id.nunique()} | {g[g.has_hotspot == 1].group_id.nunique()} | {ev} | {iv} |')
    P('\n## 最大的 5 個群\n')
    P('| group_id | 大小 | crack 圖 | hotspot 圖 | 所在折 |')
    P('|---|---|---|---|---|')
    for gid in sizes.index[:5]:
        g = df[df.group_id == gid]
        P(f'| {gid} | {len(g)} | {g.has_crack.sum()} | {g.has_hotspot.sum()} | {sorted(int(x) for x in g.fold.unique())} |')
    P('\n## 備註\n- 缺陷圖的等效場景很少，折間 crack/hotspot 數可能仍不均；請同時看群數。')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default='data', help='含 train/{EO,IR}/{image,label} 的資料夾')
    ap.add_argument('--out-dir', default='data/splits')
    ap.add_argument('--cache', default='work/splits_dhash.npz', help='dHash 快取檔')
    ap.add_argument('--strat', choices=['any', 'combo'], default='combo')
    a = ap.parse_args()
    df = make_folds(a.data_root, a.cache, a.strat)
    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(f'{a.out_dir}/folds.csv', index=False)
    r = report(df, a.strat)
    open(f'{a.out_dir}/fold_report.md', 'w', encoding='utf-8').write(r)
    print(r)


if __name__ == '__main__':
    main()
