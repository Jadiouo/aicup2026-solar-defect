"""重訓 hotspot 分類器 vs 原分數：Spearman、選取重疊、七成員集成差異。
用法（PKG 根目錄）：python <本檔> [重訓 logits 資料夾，預設 work/hotspot_classifiers/retrain_out] [輸出 json]
原 logits（比賽期間的輸出，不隨包）放在環境變數 HSC_ORIG 指的資料夾（預設 work/hotspot_classifiers/original），結構見 training/hotspot_classifiers/README.md；比較結果已存於 results/cls/compare_cls.json。
重訓 logits 檔名：<name>_test_logits.npy（形狀 (2, 27536)，2 個 seed）。原 logits 來源見 ORIG。
選取規則（與原流程相同）：
  top909  = 全域依分數排序、每張圖最多 4 個、取 909 個（與原流程相同的逐圖上限選取）
  groupA  = 偽色圖、集成全域排名 <= 2000、圖內排名 >= 5（與原流程相同的群 A 定義）
  sel     = top909 ∪ groupA（probe01 的 hotspot 選集，之後 sub23 起的基底）
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import rankdata, spearmanr

E = os.environ.get("HSC_ORIG", "work/hotspot_classifiers/original").rstrip("/") + "/"
ORIG = {"b": E + "test_logits_b.npy", "c": E + "test_logits_c.npy",
        "d": E + "test_logits_d.npy"}
for n in ["cnx112", "dino", "dinob", "vits"]:
    ORIG[n] = E + f"test_logits_{n}.npy"
MEMBERS = ["b", "c", "d", "cnx112", "dino", "dinob", "vits"]
ORIG_ENS = E + "scores_ens.csv"

crops = np.load(os.environ.get("TEST_CROPS112", "work/hotspot_classifiers/test_crops112.npz"))
pan = np.where(crops["label"] == "solar_panel")[0]
keys = [(str(crops["key"][i]), int(crops["idx"][i])) for i in pan]
col = None
rows = list(csv.DictReader(open(ORIG_ENS, encoding="utf-8")))
assert [(r["image_key"], int(r["obj_idx"])) for r in rows] == keys
col = np.array([r["is_color"] == "True" for r in rows]); ens_file = np.array([float(r["score_ens"]) for r in rows])
img = np.array([k[0] for k in keys])


def per_img_sel(s, n=909, cap=4):
    from collections import Counter
    kept, cnt = [], Counter()
    for i in np.argsort(-s, kind="stable"):
        if cnt[img[i]] >= cap: continue
        cnt[img[i]] += 1; kept.append(int(i))
        if len(kept) >= n: break
    return set(kept)


def group_a(s):
    gr = rankdata(-s, method="ordinal")
    ri = np.zeros(len(s), int)
    for k in np.unique(img):
        ix = np.where(img == k)[0]; ri[ix[np.argsort(-s[ix], kind="stable")]] = np.arange(1, len(ix) + 1)
    return set(np.where(col & (gr <= 2000) & (ri >= 5))[0].tolist())


def ens_score(S):
    return -np.mean([rankdata(-S[m]) for m in MEMBERS], axis=0)


def sel_sets(s):
    t = per_img_sel(s); a = group_a(s)
    return t, a, t | a


def main(ret_dir, out_json):
    O = {n: np.load(ORIG[n]) for n in MEMBERS}                   # (2,N)
    So = {n: O[n].mean(0)[pan] for n in MEMBERS}
    eo = ens_score(So)
    res = {"orig_ens_recompute_vs_file_spearman": float(spearmanr(eo, ens_file)[0]), "members": {}, "n_panel": len(pan)}
    to, ao, so_ = sel_sets(ens_file)
    res["orig_sizes"] = dict(top909=len(to), groupA=len(ao), sel=len(so_))
    R = {}
    for n in MEMBERS:
        p = os.path.join(ret_dir, f"{n}_test_logits.npy")
        if not os.path.exists(p): continue
        R[n] = np.load(p)
    for n in R:
        o, r = O[n][:, pan], R[n][:, pan]
        so, sr = o.mean(0), r.mean(0)
        t_o, t_r = per_img_sel(so), per_img_sel(sr)
        t_o0, t_o1 = per_img_sel(o[0]), per_img_sel(o[1])
        res["members"][n] = dict(
            spearman_mean_logit=float(spearmanr(so, sr)[0]),
            spearman_seed=[float(spearmanr(o[i], r[i])[0]) for i in range(2)],
            orig_seed0_vs_seed1_spearman=float(spearmanr(o[0], o[1])[0]),
            retrain_seed0_vs_seed1_spearman=float(spearmanr(r[0], r[1])[0]),
            top909_overlap=len(t_o & t_r), top909_overlap_orig_seed0_vs_seed1=len(t_o0 & t_o1),
            max_abs_logit_diff_mean=float(np.abs(so - sr).max()), mean_abs_logit_diff=float(np.abs(so - sr).mean()))
    full = len(R) == len(MEMBERS)
    S = {m: (R[m].mean(0)[pan] if m in R else So[m]) for m in MEMBERS}   # 缺的成員用原分數補（部分集成）
    es = ens_score(S)
    tr, ar, sr_ = sel_sets(es)
    res["ensemble"] = dict(retrained_members=sorted(R), full_retrain=full,
                           spearman_vs_orig_ens=float(spearmanr(es, ens_file)[0]),
                           top909_overlap=len(to & tr), groupA_overlap=len(ao & ar), groupA_sizes=[len(ao), len(ar)],
                           sel_overlap=len(so_ & sr_), sel_sizes=[len(so_), len(sr_)],
                           sel_jaccard=len(so_ & sr_) / len(so_ | sr_))
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "work/hotspot_classifiers/retrain_out",
         sys.argv[2] if len(sys.argv) > 2 else "work/hotspot_classifiers/retrain_out/compare_cls.json")
