"""RECT 訓練入口（FUSE 成員之二）：以「透視攤平後的模組 crop」為輸入的 T4 配方。

用途
  與 train_nnpu.py 的唯一差別是輸入：--norm rect 讀 build_rect_pack.py 產生的 {split}_rect.npy（模組四邊形經透視變換攤平成
  112x112、長邊水平），其餘（取樣、增強、損失、優化器、輸出格式）全部沿用 train_nnpu.main，不用 --pu。
  做法：在 --rect_dir 旁建「檢視資料夾」，裡面 pack_meta.parquet 與 {split}_crop.npy 是 symlink（meta 指向原 crop 包，
  crop 指向 rect.npy），再把 argv 改成 --norm crop --pack <檢視資料夾> 交給 train_nnpu.main；結束後把 result.json 的 norm 改記 rect。
  （需要作業系統支援 symlink。）
輸入  --pack 原 crop 包（取 pack_meta.parquet）；--rect_dir build_rect_pack.py 的輸出（預設 work/ranking/rect_pack）
輸出  --out/<run>/…（同 train_t4.py）
指令範例（最終鏈用的兩個 RECT 成員；RECT_s0 與 RECT_s1）
  python ranking/fuse/train_rect.py --run RECT_s0 --norm rect --seed 0 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pack work/ranking/crop_pack --out work/ranking/runs
  python ranking/fuse/train_rect.py --run RECT_s1 --norm rect --seed 1 --holdout_fold -1 --epochs 20 --per_epoch 40960 --workers 4 --pack work/ranking/crop_pack --out work/ranking/runs
超參數出處：比賽期間 RECT_s0 的 train.log／result.json（同 PU15 的 CFG；train_time_s 292.9，本機 RTX 5070 Ti、torch 2.10.0+cu128）。
已知不確定性  不保證逐位元重現；RECT 的影像包來自四邊形透視攤平，polygon 若不同版本（IR 角點平均前後）會得到不同 crop。
"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def pop_arg(argv, name, default=None):
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default


def main():
    argv = sys.argv[1:]
    norm = pop_arg(argv, "--norm"); assert norm == "rect", "本入口只接受 --norm rect"
    pack = os.path.abspath(pop_arg(argv, "--pack", "work/ranking/crop_pack"))
    rect = os.path.abspath(pop_arg(argv, "--rect_dir", "work/ranking/rect_pack"))
    out = os.path.abspath(argv[argv.index("--out") + 1]); run = argv[argv.index("--run") + 1]
    view = os.path.join(os.path.dirname(rect), "pack_rect_view")
    os.makedirs(view, exist_ok=True)
    links = {"pack_meta.parquet": os.path.join(pack, "pack_meta.parquet")}
    for sp in ("train", "ext", "test"):
        assert os.path.exists(os.path.join(rect, f"{sp}_rect.npy")), f"缺 {sp}_rect.npy"
        links[f"{sp}_crop.npy"] = os.path.join(rect, f"{sp}_rect.npy")
    for name, tgt in links.items():
        p = os.path.join(view, name)
        if os.path.islink(p) and os.readlink(p) == tgt: continue
        if os.path.lexists(p): os.remove(p)
        os.symlink(tgt, p)
    sys.argv = [os.path.join(HERE, "train_nnpu.py")] + argv + ["--norm", "crop", "--pack", view]
    import train_nnpu
    train_nnpu.main()
    rj = os.path.join(out, run, "result.json")
    if os.path.exists(rj):
        r = json.load(open(rj)); r["norm"] = "rect"; r["rect_dir"] = rect; json.dump(r, open(rj, "w"))


if __name__ == "__main__": main()
