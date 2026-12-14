# -*- coding: utf-8 -*-
"""r33 共用：載入 sub23、orig108 定義、寫檔 + 核對 + manifest。"""
import json, hashlib, subprocess, copy, sys
import pandas as pd
BASE = 'work/chain/sub23_probe01_clip.json'
B_SENT = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
def load(): return json.load(open(BASE, encoding='utf-8'))
def scores():
    d = pd.read_csv('assets/scores/hotspot_ensemble_scores.csv'); return d
def orig108(sub, d):
    """orig108 = sub23 中 hotspot 但不在集成候選表（scores_ens.csv 只含原本是 solar_panel 的框）的 IR 物件。"""
    cand = set(zip(d.image_key, d.obj_idx)); out = set()
    for k, v in sub.items():
        if '/IR/' not in k: continue
        for i, o in enumerate(v):
            if o['label'] == 'hotspot' and (k, i) not in cand: out.add((k, i))
    return out
def write(new, name, extra):
    base = load(); out = f'work/chain/{name}.json'
    json.dump(new, open(out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    pd_ = eo_d = lab = 0; nh = nonB = empty = 0
    for k in base:
        a, b = base[k], new[k]; assert len(a) == len(b), k
        for x, y in zip(a, b):
            if x['points'] != y['points']: pd_ += 1
            if '/EO/' in k and x != y: eo_d += 1
            if x['label'] != y['label']: lab += 1
        for y in b:
            if y['label'] == 'hotspot':
                nh += 1; r = y.get('reason', '')
                if not r.strip(): empty += 1
                elif r != B_SENT: nonB += 1
    chk = subprocess.run([sys.executable, 'common/submission_format.py', '--check', out, '--test-images', 'assets/reference/test_images.csv'], capture_output=True, text=True)
    ok = '格式正確' in chk.stdout
    m = dict(name=name, status='local_candidate_not_uploaded', base=BASE, points_diff=pd_, eo_diff=eo_d, label_changes=lab,
             n_hotspot=nh, nonB_sentences=nonB, empty_reason=empty, check_ok=ok,
             sha256=hashlib.sha256(open(out, 'rb').read()).hexdigest(), **extra)
    json.dump(m, open(f'work/chain/manifests/{name}.json.manifest.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(m, ensure_ascii=False)); assert pd_ == 0 and eo_d == 0 and ok
    return m
