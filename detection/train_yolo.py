# -*- coding: utf-8 -*-
"""訓練 EO／IR 模組偵測器：Ultralytics YOLO11m-seg 或 YOLO11m-obb（EO、IR 共用同一支腳本）。

用途
    偵測每一片太陽能模組（solar_panel）以及瑕疵（EO 的 crack、IR 的 hotspot）。
    EO 與 IR 各訓練一個模型；seg 與 obb 兩種各一個。提交所用的權重都是 fold 4 當驗證折、其餘四折
    （866 組）訓練出來的（見 detection/README.md 的模型表）。

輸入（資料放法，--data-root 預設 data/）
    <data-root>/train/{EO,IR}/image/<stem>.jpg                           官方訓練影像
    <data-root>/yolo/{EO,IR}_{seg,obb}/labels/<stem>.txt                 preprocess/make_yolo_dataset.py 的輸出
    <data-root>/yolo/{EO,IR}_{seg,obb}/fold{k}_{train,val}.txt           同上
  預訓練權重 yolo11m-seg.pt／yolo11m-obb.pt 由 Ultralytics 自動下載，不放進本套件（或用 --weights 指定本機檔）。
  本腳本會在 --work-dir 重建 Ultralytics 要的資料夾（images 用 symlink 指回 data-root，labels 複製），
  並即時產生 yaml。

輸出
    <out-dir>/<modality>_<task>/weights/{best,last}.pt、results.csv、args.yaml、batch.json、dataset_manifest.json
    提交所用的是 best.pt（以驗證折的 fitness 挑出）。

指令範例（以 PKG 根目錄為工作目錄；提交所用的四個基礎模型）
    python detection/train_yolo.py --modality EO --task obb            # imgsz 預設 1280
    python detection/train_yolo.py --modality EO --task seg            # imgsz 預設 1280
    python detection/train_yolo.py --modality IR --task obb            # imgsz 預設 960
    python detection/train_yolo.py --modality IR --task seg            # imgsz 預設 960
    # IR 多解析度成員（640／1280）：
    python detection/train_yolo.py --modality IR --task seg --imgsz 640 --out-dir runs/ir_640
    python detection/train_yolo.py --modality IR --task obb --imgsz 1280 --out-dir runs/ir_1280

超參數（出處：訓練時各模型的 args.yaml，與本腳本 hyp() 一致；args.yaml 不隨包）
    epochs 80、patience 20、close_mosaic 10、seed 0、AMP、fliplr 0.5、flipud 0.5、degrees 0、
    cache=ram、workers 2、batch -1（Ultralytics AutoBatch，取約 60% 顯存的最大 batch）；
    HSV：IR 為 (0, 0, 0.2)，EO 為 (0.0075, 0.35, 0.2)（Ultralytics 預設 0.015/0.7/0.4 的一半）；
    其餘為 Ultralytics 8.4.175 預設（optimizer=auto、mosaic 1.0、scale 0.5、translate 0.1 …）。

斷點續跑
    <out-dir>/<name>/weights/last.pt 存在就 resume；會先比對 dataset_manifest.json（影像與標註的指紋），
    不符就拒絕續跑。

已知的不確定性
    - 重訓不保證逐位元重現：GPU 非決定性運算、AutoBatch 取決於顯存（提交所用權重的實際 batch：
      EO 1280 為 2、IR 960 為 4、IR 640 為 16／18、IR 1280 為 3／4，見 detection/README.md），
      不同顯卡會得到不同 batch，結果會略有差異。
    - Ultralytics 版本以 8.4.175 為準（提交所用權重由此版本訓練）。
    - 提交所用的是單一折訓練（fold != 4），沒有用全部 1046 組重訓；本腳本沒有「全部資料」選項，
      要用全部資料需自行改 fold 清單（未驗證）。
"""
import argparse
import hashlib
import json
import os
import shutil
import time

CLS = {'EO': ['solar_panel', 'crack'], 'IR': ['solar_panel', 'hotspot']}
IMGSZ = {'EO': 1280, 'IR': 960}


def prepare(data_root, work_dir, mod, kind, fold):
    tag = f'{mod}_{kind}'
    src = f'{data_root}/yolo/{tag}'
    dst = f'{work_dir}/{tag}'
    labels_src = f'{src}/labels'
    label_files = sorted(f for f in os.listdir(labels_src) if f.endswith('.txt'))
    if not label_files:
        raise ValueError(f'No label files in {labels_src}')
    for f in label_files:
        image = os.path.abspath(f'{data_root}/train/{mod}/image/{os.path.splitext(f)[0]}.jpg')
        if not os.path.isfile(image):
            raise FileNotFoundError(image)
    for part in ('train', 'val'):
        path = f'{src}/fold{fold}_{part}.txt'
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    # 同一個 work-dir 可能被重用（標註或資料根目錄改變）：重建產生物，並丟掉 Ultralytics 的標註快取。
    os.makedirs(dst, exist_ok=True)
    images_dst = f'{dst}/images'
    os.makedirs(images_dst, exist_ok=True)
    old_images = [f'{images_dst}/{f}' for f in os.listdir(images_dst) if f.endswith('.jpg')]
    for path in old_images:
        if not os.path.islink(path):
            raise ValueError(f'Refusing to replace non-symlink image: {path}')
    for path in old_images:
        os.remove(path)
    labels_dst = f'{dst}/labels'
    if os.path.exists(labels_dst):
        shutil.rmtree(labels_dst)
    os.makedirs(labels_dst)
    for f in label_files:
        shutil.copy2(f'{labels_src}/{f}', f'{labels_dst}/{f}')
        s = os.path.splitext(f)[0]
        os.symlink(os.path.abspath(f'{data_root}/train/{mod}/image/{s}.jpg'), f'{images_dst}/{s}.jpg')
    cache_path = f'{dst}/labels.cache'
    if os.path.exists(cache_path):
        os.remove(cache_path)
    for part in ('train', 'val'):
        shutil.copy(f'{src}/fold{fold}_{part}.txt', f'{dst}/fold{fold}_{part}.txt')
    names = CLS[mod]
    yaml_path = f'{dst}/data_fold{fold}.yaml'
    with open(yaml_path, 'w') as fh:
        fh.write(f'path: {os.path.abspath(dst)}\ntrain: fold{fold}_train.txt\nval: fold{fold}_val.txt\nnames:\n')
        for i, n in enumerate(names):
            fh.write(f'  {i}: {n}\n')
    return yaml_path


def dataset_manifest(data_root, work_dir, mod, kind, fold):
    """目前資料的指紋；續跑時用來確認 checkpoint 是同一份資料訓練的。"""
    tag = f'{mod}_{kind}'
    labels = f'{data_root}/yolo/{tag}/labels'
    files = [f'{data_root}/yolo/{tag}/fold{fold}_{part}.txt' for part in ('train', 'val')]
    names = sorted(f for f in os.listdir(labels) if f.endswith('.txt'))
    if not names:
        raise ValueError(f'No label files in {labels}')
    files += [f'{labels}/{name}' for name in names]
    files += [f'{data_root}/train/{mod}/image/{os.path.splitext(name)[0]}.jpg' for name in names]
    identity = dict(mod=mod, kind=kind, fold=fold,
                    data_root=os.path.realpath(data_root), work_dir=os.path.realpath(work_dir))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for path in files:
        digest.update(os.path.relpath(path, data_root).encode())
        digest.update(b'\0')
        with open(path, 'rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(block)
        digest.update(b'\0')
    return dict(schema=1, **identity, sha256=digest.hexdigest())


def check_resume_manifest(run_dir, expected):
    path = f'{run_dir}/dataset_manifest.json'
    if not os.path.isfile(path):
        raise RuntimeError(f'Checkpoint has no dataset manifest: {path}; use a new --out-dir')
    with open(path, encoding='utf-8') as source:
        saved = json.load(source)
    if saved != expected:
        raise RuntimeError(f'Checkpoint dataset differs from current source: {path}; use a new --out-dir')


def hyp(mod):
    h = dict(fliplr=0.5, flipud=0.5, degrees=0.0, close_mosaic=10, amp=True)
    if mod == 'IR':
        h.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.2)
    else:  # EO：Ultralytics 預設 (0.015, 0.7, 0.4) 的一半
        h.update(hsv_h=0.0075, hsv_s=0.35, hsv_v=0.2)
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--modality', required=True, choices=['EO', 'IR'])
    ap.add_argument('--task', required=True, choices=['seg', 'obb'])
    ap.add_argument('--fold', type=int, default=4, help='驗證折；其餘四折訓練。提交所用權重皆為 4')
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--work-dir', default='work/yolo_work')
    ap.add_argument('--out-dir', default='runs/detection')
    ap.add_argument('--device', default='0', help="'0'、'1'、'0,1' 或 'cpu'")
    ap.add_argument('--imgsz', type=int, default=None, help='預設 EO 1280、IR 960')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--batch', type=int, default=-1, help='-1 = Ultralytics AutoBatch')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache', default='ram', help="'ram'、'disk' 或 'false'")
    ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--weights', default=None, help='預設 yolo11m-{seg,obb}.pt（Ultralytics 官方預訓練，自動下載）')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    mod, kind = a.modality, a.task
    name = f'{mod}_{kind}'
    imgsz = a.imgsz or IMGSZ[mod]
    run_dir = f'{a.out_dir}/{name}'
    last = f'{run_dir}/weights/last.pt'
    resume = os.path.exists(last)
    manifest = dataset_manifest(a.data_root, a.work_dir, mod, kind, a.fold)
    if resume:
        check_resume_manifest(run_dir, manifest)
    data = prepare(a.data_root, a.work_dir, mod, kind, a.fold)
    if not resume:
        os.makedirs(run_dir, exist_ok=True)
        with open(f'{run_dir}/dataset_manifest.json', 'w', encoding='utf-8') as target:
            json.dump(manifest, target, indent=2)
    from ultralytics import YOLO
    t0 = time.time()
    cache = {'false': False}.get(a.cache.lower(), a.cache)

    def on_start(trainer):
        info = dict(name=name, batch=trainer.batch_size, imgsz=imgsz, device=str(trainer.device), resumed=resume)
        print(f'[train_yolo] {info}', flush=True)
        json.dump(info, open(f'{run_dir}/batch.json', 'w'))

    if resume:
        print(f'[train_yolo] resume from {last}', flush=True)
        model = YOLO(last)
        model.add_callback('on_pretrain_routine_end', on_start)
        model.train(resume=True)
    else:
        model = YOLO(a.weights or f'yolo11m-{kind}.pt')
        model.add_callback('on_pretrain_routine_end', on_start)
        model.train(data=data, imgsz=imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch,
                    device=a.device, workers=a.workers, cache=cache, fraction=a.fraction, seed=a.seed,
                    project=a.out_dir, name=name, exist_ok=True, plots=True, **hyp(mod))
    print(f'[train_yolo] {name} done, {(time.time() - t0) / 60:.1f} min this invocation', flush=True)


if __name__ == '__main__':
    main()
