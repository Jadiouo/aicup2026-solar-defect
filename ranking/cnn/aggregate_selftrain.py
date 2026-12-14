"""聚合自訓 CNN 的交叉擬合分數：raw npy → cnn_scores.parquet（每節點一個 score）。

用途
  對每個 variant、每 fold 取各 seed 平均；有偽標籤的節點（pl>=0）取其 fold 的 held-out 模型分數（該節點沒被該模型訓練），
  其餘節點取 5 折平均；score＝primary 各 variant 的平均（預設 crop_m0 與 img_m1）。同時印出 held-out 的 AUC／AP
  （對照 ens：注意偽標籤部分由 ens 產生，ens 偏有利）與 top300 統計。
輸入  --raw selftrain.py 的輸出資料夾；--nodes nodes.parquet；--labtag 檔名中的標籤型態（selftrain.py 預設為 hard）
輸出  --out cnn_scores.parquet（image_key, obj_idx, score_<variant>…, score）
指令範例  python ranking/cnn/aggregate_selftrain.py --raw work/ranking/cnn_raw --nodes work/ranking/nodes/nodes.parquet --out work/ranking/nodes/cnn_scores.parquet
已知不確定性  held-out AUC（比賽期間記錄 .958）以硬偽標籤為尺，偽標籤本身由 ens 與實體票數產生，有循環性。
"""
import argparse, os
import numpy as np, pandas as pd

def agg_main(a):
    from sklearn.metrics import roc_auc_score, average_precision_score
    nodes = pd.read_parquet(a.nodes); N = len(nodes); fold = nodes.fold.values; pl = nodes.pl.values
    out = nodes[["image_key", "obj_idx"]].copy(); per = {}
    vs = a.variants.split(",")
    for v in vs:
        S = np.zeros((5, N))
        for f in range(5):
            pre = f"s_{a.labtag}_{v}_" if a.labtag else f"s_{v}_"   # 空 labtag＝比賽期間 r92 的檔名（無標籤型態前綴）
            fs = [np.load(os.path.join(a.raw, x)) for x in sorted(os.listdir(a.raw)) if x.startswith(pre) and x.endswith(f"_f{f}.npy")]
            assert fs, (v, f); S[f] = np.mean(fs, 0)
        sc = S.mean(0)  # pl=-1 或非偽色：5 模型平均
        for f in range(5):
            m = (fold == f) & (pl >= 0)
            sc[m] = S[f][m]  # 有偽標籤者：held-out 模型 f（該節點沒被該模型訓練）
        per[v] = sc; out["score_" + v] = sc
    out["score"] = np.mean([per[v] for v in a.primary.split(",")], 0)
    out.to_parquet(a.out)
    ens = nodes.p_score_ens.values
    print("ens 對照（同一批 held-out 偽標籤節點；注意偽標籤部分由 ens 產生，ens 偏有利）")
    erow = []
    for f in range(5):
        m = (fold == f) & (pl >= 0); erow.append((roc_auc_score(pl[m], ens[m]), average_precision_score(pl[m], ens[m])))
        print(f"  fold{f} ens AUC {erow[-1][0]:.4f} AP {erow[-1][1]:.4f}")
    print(f"  ens mean AUC {np.mean([r[0] for r in erow]):.4f} AP {np.mean([r[1] for r in erow]):.4f}")
    for v in vs + ["score"]:
        sc = out["score_" + v].values if v != "score" else out.score.values
        row = []
        for f in range(5):
            m = (fold == f) & (pl >= 0)
            row.append((int(pl[m].sum()), int(m.sum()), roc_auc_score(pl[m], sc[m]), average_precision_score(pl[m], sc[m])))
        print(v)
        for f, (p, n, au, ap) in enumerate(row):
            print(f"  fold{f} pos {p}/{n} AUC {au:.4f} AP {ap:.4f}")
        print(f"  mean AUC {np.mean([r[2] for r in row]):.4f} AP {np.mean([r[3] for r in row]):.4f}")
    cand = np.where((pl < 0) & (nodes.is_color.values == 1))[0]
    hs = nodes.hs.values
    print("pl=-1 偽色節點數", len(cand), "其中 sub90a hs=1", int(hs[cand].sum()))
    for v in vs + ["score", "ens"]:
        sc = ens if v == "ens" else (out["score_" + v].values if v != "score" else out.score.values)
        top = cand[np.argsort(-sc[cand])[:300]]
        print(f"top300 pl=-1 偽色 [{v}] hs=1: {int(hs[top].sum())} hs=0: {300 - int(hs[top].sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="work/ranking/cnn_raw"); ap.add_argument("--nodes", default="work/ranking/nodes/nodes.parquet")
    ap.add_argument("--out", default="work/ranking/nodes/cnn_scores.parquet"); ap.add_argument("--variants", default="crop_m0,img_m1,crop_in")
    ap.add_argument("--primary", default="crop_m0,img_m1"); ap.add_argument("--labtag", default="hard")
    agg_main(ap.parse_args())
