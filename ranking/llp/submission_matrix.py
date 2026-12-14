"""歷史提交矩陣：每個 Public 提交一列的「IR hotspot 指示」H，加上該提交的 Public 分數（LLP 的輸入）。

用途
  LLP（llp_fit.py、llp_model.py）把每個歷史提交當一條方程式：該提交標了哪些 IR 模組是 hotspot（H 的一列），
  對應 Public 排行榜的 TIoU_hotspot／TIoU_solar_panel／TIoU_crack。本程式建出 H 與逐列的 meta。
  兩個子命令：
    build   由頭建：納入「IR 物件的 polygon 與參考提交完全相同」且 --subs-dir 內有檔案的所有提交
            （比賽期間 51 列的版本，參考提交為 sub90a_prop300_crackS）。
    append  在既有 H／meta 上追加指定提交列（比賽期間 逐批追加到 64 列的做法；
            追加的提交必須與參考提交有相同的 IR 物件數，選用 --drop-substr 先丟掉含該字串的舊列，
            比賽期間丟掉了 sub98b 那一列，因為它新增的框都不在 Public 影像內，保留會讓模型擬合矛盾的方程式）。
  meta 欄位：sub,t,hs,pn,cr,n_hs,eo_same_poly,n_eo_crack,n_eo_labdiff
    （hs／pn／cr＝Public 的 TIoU_hotspot／TIoU_solar_panel／TIoU_crack；n_hs＝該提交 IR hotspot 數；其餘為 EO 是否與參考相同的記錄。
     append 的列一律 eo_same_poly=True、n_eo_crack=54、n_eo_labdiff=0，與比賽期間 build_h61／build_h64 相同。）
輸入
  --nodes 節點表（取 image_key、obj_idx 排序，預設 assets/scores/nodes_phys.parquet）
  --reference 參考提交 JSON；--subs-dir 歷史提交 JSON 資料夾（預設 work/chain）
  --scores 排行榜成績 CSV（預設 assets/ranking/public_scores_for_llp.csv；欄位 submission, submitted_at_taipei, TIoU_* 等）
輸出  --out-dir/H.npy（bool，(列數,27536)）、--out-dir/subs.csv
指令範例
  python ranking/llp/submission_matrix.py build --reference work/chain/sub90a_prop300_crackS.json
  python ranking/llp/submission_matrix.py append --base-H work/ranking/llp/H.npy --base-meta work/ranking/llp/subs.csv \
      --reference work/chain/sub96a_94cRestore45.json --add sub99a_98cRmGrayLE64.json sub99b_99aRmColorLow100.json
已知不確定性
  - 發布的 H（assets/public_dependent/submission_history_matrix.npy，64 列）與 meta（assets/ranking/submission_history_meta.csv）
    是比賽期間逐批產生後存下的結果；本程式的 build／append 依相同規則寫成，沒有在包內重跑核對（缺原始提交檔的全部歷史版本）。
  - 本程式讀 Public 排行榜成績，屬於「使用 Public 排行榜成績的部分」（見 ranking/README.md）。
"""
import argparse, json, os
import numpy as np
import pandas as pd


def load_nodes_index(nodes_path):
    d = pd.read_parquet(nodes_path, columns=['image_key', 'obj_idx'])
    return {k: j for j, k in enumerate(zip(d.image_key, d.obj_idx.astype(int)))}, len(d)


def ir_vector(S, ref, idx, n):
    v = np.zeros(n, bool)
    for k in ref:
        if '/IR/' in k:
            for i, o in enumerate(S[k]):
                if o['label'] == 'hotspot':
                    v[idx[(k, i)]] = True
    return v


def cmd_build(a):
    idx, n = load_nodes_index(a.nodes)
    A = json.load(open(a.reference, encoding='utf-8'))
    r = pd.read_csv(a.scores).drop_duplicates('submission')
    rows, H = [], []
    for _, x in r.iterrows():
        p = os.path.join(a.subs_dir, x.submission)
        if not os.path.exists(p):
            continue
        S = json.load(open(p, encoding='utf-8'))
        if not all(len(S.get(k, [])) == len(A[k]) and all(u['points'] == w['points'] for u, w in zip(S[k], A[k])) for k in A if '/IR/' in k):
            continue
        v = ir_vector(S, A, idx, n)
        eo = [(k, i, o['label']) for k in A if '/EO/' in k for i, o in enumerate(S.get(k, []))]
        eoA = [(k, i, o['label']) for k in A if '/EO/' in k for i, o in enumerate(A[k])]
        same_poly = all(len(S.get(k, [])) == len(A[k]) and all(u['points'] == w['points'] for u, w in zip(S[k], A[k])) for k in A if '/EO/' in k)
        n_eo_crack = sum(l == 'crack' for *_, l in eo)
        n_eo_diff = sum(u != w for u, w in zip(eo, eoA)) if same_poly else -1
        H.append(v)
        rows.append(dict(sub=x.submission, t=x.submitted_at_taipei, hs=x.TIoU_hotspot, pn=x.TIoU_solar_panel, cr=x.TIoU_crack,
                         n_hs=int(v.sum()), eo_same_poly=same_poly, n_eo_crack=n_eo_crack, n_eo_labdiff=n_eo_diff))
    os.makedirs(a.out_dir, exist_ok=True)
    m = pd.DataFrame(rows)
    np.save(f'{a.out_dir}/H.npy', np.array(H)); m.to_csv(f'{a.out_dir}/subs.csv', index=False)
    print(m.to_string())


def cmd_append(a):
    idx, n = load_nodes_index(a.nodes)
    A = json.load(open(a.reference, encoding='utf-8'))
    H = np.load(a.base_H); m = pd.read_csv(a.base_meta)
    if a.drop_substr:
        keep = [i for i in range(len(m)) if a.drop_substr not in m['sub'][i]]
        H = H[keep]; m = m.iloc[keep].reset_index(drop=True)
    r = pd.read_csv(a.scores).drop_duplicates('submission').set_index('submission')
    new, rows = [], []
    for nm in a.add:
        S = json.load(open(os.path.join(a.subs_dir, nm), encoding='utf-8'))
        for k in A:
            if '/IR/' in k:
                assert len(S[k]) == len(A[k]), (k, nm)
        v = ir_vector(S, A, idx, n); x = r.loc[nm]; new.append(v)
        rows.append(dict(sub=nm, t=x.submitted_at_taipei, hs=x.TIoU_hotspot, pn=x.TIoU_solar_panel, cr=x.TIoU_crack,
                         n_hs=int(v.sum()), eo_same_poly=True, n_eo_crack=54, n_eo_labdiff=0))
        print(nm, int(v.sum()), x.TIoU_hotspot, x.TIoU_solar_panel)
    H2 = np.vstack([H, np.array(new)]); m2 = pd.concat([m, pd.DataFrame(rows)], ignore_index=True)
    os.makedirs(a.out_dir, exist_ok=True)
    np.save(f'{a.out_dir}/H.npy', H2); m2.to_csv(f'{a.out_dir}/subs.csv', index=False); print(H2.shape)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    for name in ('build', 'append'):
        s = sp.add_parser(name)
        s.add_argument('--nodes', default='assets/scores/nodes_phys.parquet')
        s.add_argument('--reference', required=True)
        s.add_argument('--subs-dir', default='work/chain')
        s.add_argument('--scores', default='assets/ranking/public_scores_for_llp.csv')
        s.add_argument('--out-dir', default='work/ranking/llp')
    sp.choices['append'].add_argument('--base-H', required=True); sp.choices['append'].add_argument('--base-meta', required=True)
    sp.choices['append'].add_argument('--drop-substr', default=None); sp.choices['append'].add_argument('--add', nargs='+', required=True)
    a = ap.parse_args()
    {'build': cmd_build, 'append': cmd_append}[a.cmd](a)
