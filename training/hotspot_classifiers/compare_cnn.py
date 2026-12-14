"""重訓 cnn_em 系列（base / softclean / S3）vs 原分數。
逐模型：重訓 vs 原 npy（27,536 個 test crop 的 local_spot 機率）的 Spearman、最大絕對差。
聚合：用 cnn_em/agg2.py 的規則（交叉擬合＋entity 平均）分別從「原 npy」與「重訓 npy」算 cnn_em，比 Spearman 與 top-N 重疊。
sub102b 的選取規則（postprocess/steps/s27：never & cnn_em>=.9 & S3>=.9，扣掉 a）：用重訓分數重做，報重疊。
用法（PKG 根目錄）：python <本檔> <重訓 npy 根目錄（內含 base/ softclean/ S3/）> <輸出 json>
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ORIG = os.environ.get("HSC_ORIG", "work/hotspot_classifiers/original")   # 原 npy 與原表（比賽期間的輸出，不隨包）
R1 = f"{ORIG}/cnn"; R2 = f"{ORIG}/cnn2_raw"
NODES_PHYS = os.environ.get("NODES_PHYS", "assets/scores/nodes_phys.parquet")
GROUPS = {  # group -> (模式, 標籤, [(labtag, variant, seeds)])
    "base": ("hard", [("hard", "crop_m0", [0, 1]), ("hard", "img_m1", [0, 1])]),
    "softclean": ("soft", [("softclean", "crop_m0", [0, 1, 2]), ("softclean", "img_m1", [0, 1, 2])]),
    "S3": ("hard", [("hard", "small_crop_in", [0, 1, 2]), ("hard", "small_img_in", [0, 1, 2])]),
}


def orig_path(lt, v, s, f):
    p2 = f"{R2}/s_{lt}_{v}_s{s}_f{f}.npy"
    return p2 if os.path.exists(p2) else f"{R1}/s_{v}_s{s}_f{f}.npy"


def new_path(root, g, lt, v, s, f):
    return f"{root}/{g}/s_{lt}_{v}_s{s}_f{f}.npy"


def build(d, mode, parts, pth):
    fold = d.fold.values; pl = d.pl.values; N = len(d)
    lab = (pl >= 0) if mode == "hard" else (d.is_color.values == 1)
    per = []
    for lt, v, seeds in parts:
        S = np.zeros((5, N))
        for f in range(5): S[f] = np.mean([np.load(pth(lt, v, s, f)) for s in seeds], 0)
        sc = S.mean(0)
        for f in range(5):
            m = (fold == f) & lab; sc[m] = S[f][m]
        per.append(sc)
    sc = np.mean(per, 0)
    d = d.copy(); d["score"] = sc
    return sc, d.groupby("entity_new").score.transform("mean").values


def topk(x, k): return set(np.argsort(-x, kind="stable")[:k].tolist())


def main(root, out):
    d = pd.read_parquet(NODES_PHYS)
    res = {"per_model": {}, "agg": {}}
    em_o, em_n, sc_o, sc_n = {}, {}, {}, {}
    for g, (mode, parts) in GROUPS.items():
        if not os.path.isdir(f"{root}/{g}"): continue
        sp, mx, miss = [], [], 0
        for lt, v, seeds in parts:
            for s in seeds:
                for f in range(5):
                    pn = new_path(root, g, lt, v, s, f)
                    if not os.path.exists(pn): miss += 1; continue
                    a, b = np.load(orig_path(lt, v, s, f)), np.load(pn)
                    sp.append(float(spearmanr(a, b)[0])); mx.append(float(np.abs(a - b).max()))
        res["per_model"][g] = dict(n=len(sp), missing=miss, spearman_min=min(sp) if sp else None, spearman_median=float(np.median(sp)) if sp else None,
                                   spearman_mean=float(np.mean(sp)) if sp else None, max_abs_prob_diff_max=max(mx) if mx else None, max_abs_prob_diff_median=float(np.median(mx)) if mx else None)
        if miss: continue
        so, eo = build(d, mode, parts, orig_path)
        sn, en = build(d, mode, parts, lambda lt, v, s, f: new_path(root, g, lt, v, s, f))
        em_o[g], em_n[g], sc_o[g], sc_n[g] = eo, en, so, sn
        res["agg"][g] = dict(cnn_em_spearman=float(spearmanr(eo, en)[0]), score_spearman=float(spearmanr(so, sn)[0]),
                             cnn_em_max_abs_diff=float(np.abs(eo - en).max()), cnn_em_mean_abs_diff=float(np.abs(eo - en).mean()),
                             top1000_overlap=len(topk(eo, 1000) & topk(en, 1000)), top2000_overlap=len(topk(eo, 2000) & topk(en, 2000)))
    if all(g in em_o for g in GROUPS):  # sub102b 規則重做
        col = d.is_color.values == 1
        H = np.load(f"{ORIG}/H64.npy"); b = 58
        hist = H[[i for i in range(14, 64) if i not in (1, 2, 3, 19, 21)]].sum(0)
        U = col & ~H[b] & (hist == 0)

        def sets(em, s3, sc):
            a = U & (em >= .5) & (sc >= .2)
            bb = U & ~a & (em >= .9) & (s3 >= .9)
            return a, bb
        ao, bo = sets(em_o["base"], em_o["S3"], em_o["softclean"]); an, bn = sets(em_n["base"], em_n["S3"], em_n["softclean"])
        res["sub102b_rule"] = dict(pool=int(U.sum()), a_orig=int(ao.sum()), a_retrain=int(an.sum()), a_overlap=int((ao & an).sum()),
                                   b_orig=int(bo.sum()), b_retrain=int(bn.sum()), b_overlap=int((bo & bn).sum()))
        # 原規則選到的集合應等於 <HSC_ORIG>/set_sub102b_cnnOnly.csv（sub102b 的 69 個新增；最終檔留下其中 50 個）
        keys = list(zip(d.image_key, d.obj_idx.astype(int)))
        ref = set(map(tuple, pd.read_csv(f"{ORIG}/set_sub102b_cnnOnly.csv")[["image_key", "obj_idx"]].values.tolist()))
        sel_o = {keys[j] for j in np.where(bo)[0]}; sel_n = {keys[j] for j in np.where(bn)[0]}
        res["sub102b_rule"].update(ref_set_size=len(ref), orig_rule_equals_ref=(sel_o == ref), retrain_vs_ref_overlap=len(sel_n & ref))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
