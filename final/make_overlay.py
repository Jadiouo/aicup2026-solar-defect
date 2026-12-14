# -*- coding: utf-8 -*-
"""建立「疊加檢視」資料夾：把整個套件用符號連結鏡射一份，只把指定的 assets 項目換成重新推論的輸出，
再在這個資料夾裡跑 final/build_submission.py。原本的 assets/ 與 work/ 完全不動。

用法：python final/make_overlay.py --out work/infer/pkg_view --override assets/raw_detections/baseline=work/infer/raw/baseline [--override 目標=來源 ...]
  --override 的左邊是套件內相對路徑（檔案或資料夾），右邊是要取代它的檔案或資料夾（相對於套件根目錄或絕對路徑）。
  用符號連結取代，不複製檔案。work/ 與 outputs/ 不鏡射（疊加資料夾自己有一份乾淨的）。
"""
import argparse, os, shutil, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SKIP_TOP = {'work', 'outputs', '.git', '__pycache__'}


def mirror(src, dst, overrides, rel=''):
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        r = f'{rel}/{name}' if rel else name
        if not rel and name in SKIP_TOP:
            continue
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if r in overrides:
            os.symlink(overrides[r], d)
        elif any(o.startswith(r + '/') for o in overrides) and os.path.isdir(s):
            mirror(s, d, overrides, r)
        else:
            os.symlink(os.path.realpath(s), d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--override', action='append', default=[])
    a = ap.parse_args()
    ov = {}
    for item in a.override:
        k, v = item.split('=', 1)
        v = v if os.path.isabs(v) else os.path.join(ROOT, v)
        if not os.path.exists(v):
            sys.exit(f'找不到取代來源：{v}')
        ov[k.strip('/')] = os.path.abspath(v)
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if os.path.lexists(out):
        shutil.rmtree(out)
    mirror(ROOT, out, ov)
    os.makedirs(os.path.join(out, 'work'), exist_ok=True)
    print(f'疊加檢視已建立：{out}（取代 {len(ov)} 項）')


if __name__ == '__main__':
    main()
