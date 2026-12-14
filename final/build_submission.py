# -*- coding: utf-8 -*-
"""從保存的原始偵測輸出與分數表，一次串接重跑整條後處理鏈，產生最終提交檔。不需要 GPU。

做法：依 configs/chain_steps.json 的順序逐步執行 postprocess/steps/ 的腳本。每一步的輸入是上一步「自己產生」的檔案
（work/chain/ 下），不讀任何現成的中間提交檔；每一步結束後比對輸出的 sha256 與 configs/chain_steps.json 的預期值。
最後一步的輸出會複製到 outputs/final_submission.json，並印出它的 sha256。預期值：
  sub123_dcaColor12.json  sha256 前 16 碼 b6cd8eb039aec301

用法（在 release 根目錄）：
  python final/build_submission.py                 # 全部 39 個動作（s01 … s35，含 s13b、s13c）
  python final/build_submission.py --from s28      # 從某一步開始（需要 work/chain/ 已有前面的輸出）
  python final/build_submission.py --only s35      # 只跑某一步
  python final/build_submission.py --force         # 已存在且 sha 相符的步驟也重跑
  python final/build_submission.py --list          # 只列出步驟
  python final/build_submission.py --no-verify     # 重新推論後使用：sha 不符只提示，不中止
需要的資料位置：data/test/{EO,IR}/image/（讀像素的步驟：s08、s30a、s32、s33、s35）與 data/train/IR/label/（s01、s02 的 L1 句子擬合）。
"""
import argparse, hashlib, json, os, resource, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(ROOT)
CFG = json.load(open('configs/chain_steps.json', encoding='utf-8'))
FINAL_NAME = CFG['final']
EXPECT_FINAL16 = 'b6cd8eb039aec301'


SPECIAL = {'@labels_probe_a': 'work/intermediate/labels_probe_a.json', '@eo_modules_v2': 'work/geometry/eo_modules_v2.json',
           '@eo_modules_v3': 'work/geometry/eo_modules_v3.json', '@crack54': 'work/intermediate/crack54.json'}


def out_path(name):
    return SPECIAL.get(name, f'work/chain/{name}.json')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def check_data():
    bad = []
    for d in ('data/test/EO/image', 'data/test/IR/image', 'data/train/IR/label'):
        if not os.path.isdir(d) or not os.listdir(d):
            bad.append(d)
    if bad:
        sys.exit('找不到資料夾：' + '、'.join(bad) + '\n請把競賽資料集解壓到 data/（見 README 的「資料放法」）。')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='first'); ap.add_argument('--to', dest='last'); ap.add_argument('--only')
    ap.add_argument('--force', action='store_true'); ap.add_argument('--list', action='store_true')
    ap.add_argument('--skip-asserts', action='store_true', help='各步驟用 python -O 執行（略過 assert 的框數與一致性檢查）。重新推論後框數會不同，原本寫死的框數檢查會中止；加上這個選項只讓流程跑完，輸出僅供差異統計，不保證每個依 Public 名單的修改仍對到同一個物件（README 第 6 節）')
    ap.add_argument('--keep-going', action='store_true', help='某步 sha 不符時繼續往下跑（預設停止）')
    ap.add_argument('--no-verify', action='store_true', help='sha 不符只印出、不當成錯誤（重新推論後的輸入本來就不會逐位元相同）；腳本本身出錯仍會停止')
    a = ap.parse_args()
    steps = CFG['steps']
    ids = [s['id'] for s in steps]
    if a.list:
        for s in steps:
            print(f"{s['id']:5s} {s['script'].split('/')[-1]:48s} {s['description']}")
        return
    if a.only:
        steps = [s for s in steps if s['id'] in a.only.split(',')]
    else:
        i0 = ids.index(a.first) if a.first else 0
        i1 = ids.index(a.last) if a.last else len(ids) - 1
        steps = steps[i0:i1 + 1]
    check_data()
    for d in ('work/chain/manifests', 'work/intermediate', 'work/logs', 'outputs'):
        os.makedirs(d, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    t_all = time.time(); bad = []; rows = []
    for s in steps:
        names = s['outputs']
        exp = CFG['expected']
        ok_before = (not a.force) and (not a.no_verify) and all(os.path.exists(out_path(n)) and exp[n] and sha_file(out_path(n)) == exp[n]['sha256'] for n in names)
        t0 = time.time()
        if ok_before:
            print(f"[{s['id']}] 已存在且 sha 相符，略過：{', '.join(names)}"); rows.append((s['id'], 0.0, 'skip')); continue
        for n in names:   # 清掉舊輸出，避免腳本因「檔案已存在」而停止
            for p in (out_path(n), out_path(n) + '.manifest.json', f'work/chain/manifests/{n}.json.manifest.json'):
                if os.path.exists(p):
                    os.remove(p)
        cmd = [sys.executable] + (['-O'] if a.skip_asserts else []) + [s['script']] + s['args']
        log = f"work/logs/{s['id']}.log"
        print(f"[{s['id']}] {s['description']}", flush=True)
        with open(log, 'w', encoding='utf-8') as lf:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"    失敗（exit {r.returncode}），日誌 {log} 最後幾行：")
            print(''.join(open(log, encoding='utf-8', errors='replace').readlines()[-12:]))
            sys.exit(1)
        status = []
        for n in names:
            p = out_path(n)
            if not os.path.exists(p):
                status.append(f'{n}: 沒有產生'); bad.append(n); continue
            got = sha_file(p)
            e = exp.get(n)
            if e is None:
                status.append(f'{n}: 無參考值 {got[:16]}')
            elif got == e['sha256']:
                status.append(f'{n}: OK {got[:16]}')
            else:
                status.append(f'{n}: 不符 {got[:16]}（預期 {e["sha256"][:16]}）'); bad.append(n)
        print(f"    {dt:6.1f}s  " + '；'.join(status), flush=True)
        rows.append((s['id'], dt, 'OK' if not any('不符' in x or '沒有產生' in x for x in status) else 'FAIL'))
        if bad and not a.keep_going and not a.no_verify:
            sys.exit(f'sha256 不符或缺檔：{bad}；停止。完整日誌在 work/logs/。')
    fp = out_path(FINAL_NAME)
    if os.path.exists(fp) and (not a.only or FINAL_NAME in [n for s in steps for n in s['outputs']]):
        shutil.copyfile(fp, 'outputs/final_submission.json')
        sha = sha_file('outputs/final_submission.json')
        print('=' * 72)
        print(f'最終檔 outputs/final_submission.json  sha256 {sha}')
        print('與正式提交檔相同' if sha[:16] == EXPECT_FINAL16 else '與正式提交檔「不同」（預期前 16 碼 ' + EXPECT_FINAL16 + '）；差異統計請跑 final/compare_with_official.py')
        from common import submission_format as sf
        errs = sf.check('outputs/final_submission.json', sf.load_test_list('assets/reference/test_images.csv'))
        print('格式檢查：' + ('通過' if not errs else str(errs[:3])))
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f'總時間 {time.time() - t_all:.0f}s；子行程峰值記憶體（單一子行程最大值）約 {ru.ru_maxrss / 1024:.0f} MB')
    if bad and not a.no_verify:
        sys.exit(1)


if __name__ == '__main__':
    sys.path.insert(0, ROOT)
    main()
