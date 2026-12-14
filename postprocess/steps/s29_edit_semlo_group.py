"""sub112s：以 sub111s 為底，把 SemLo_b1 的 29 框（另 1 框底檔已是 panel） hotspot 改回 solar_panel（只改 label、去掉 reason）。
分組檔 obj_idx 以 sub104e 為準，用 image_key＋points 完全相同對回 sub111s。對不到／多個／非 B 句／同影像已有同 points 的 panel 一律停止。
sub112t 由 apply_snap.py 另行產生（見 manifest）。從專案根目錄執行。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, hashlib, os, sys
import pandas as pd
NAME = 'sub112s_111sRmEmLoB1'
BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
bp = 'work/chain/sub111s_102bRm7unitAddCellzLo.json'; raw = open(bp, 'rb').read()
sha_b = hashlib.sha256(raw).hexdigest()[:16]; assert sha_b == 'c554f1fd8e9aaa75', sha_b
B = json.loads(raw); assert json.dumps(B, ensure_ascii=False).encode('utf-8') == raw
S = json.load(open('work/chain/sub102b_cnnOnly.json', encoding='utf-8'))  # 與分組表對應的物件順序（points 與正式的診斷底檔相同）
g = pd.read_csv('assets/public_dependent/groups/SemLo_b1.csv'); assert len(g) == 30
sel = []; skipped = []
for r in g.itertuples():
    pts = S[r.image_key][int(r.obj_idx)]['points']
    m = [i for i, o in enumerate(B[r.image_key]) if o['label'] == 'hotspot' and o['points'] == pts]
    if not m and (r.image_key, int(r.obj_idx), int(r.ent)) == ('test/IR/image/test_644.jpg', 29, 5612) and \
       sum(1 for o in B[r.image_key] if o['label'] == 'solar_panel' and o['points'] == pts) == 1:
        skipped.append((r.image_key, int(r.obj_idx))); print('略過（底檔已是 panel）：', skipped[-1]); continue
    if len(m) != 1: raise SystemExit(f'停止：{r.image_key} {r.obj_idx} 對到 {len(m)} 個 hotspot')
    i = m[0]
    if B[r.image_key][i].get('reason') != BS: raise SystemExit(f'停止：非 B 句 {r.image_key} {i}')
    dup = [j for j, o in enumerate(B[r.image_key]) if o['label'] == 'solar_panel' and o['points'] == pts]
    if dup: raise SystemExit(f'停止：{r.image_key} {i} 同影像已有相同 points 的 solar_panel {dup}')
    sel.append((r.image_key, i))
assert len(set(sel)) == 29 and len(skipped) == 1
import copy
out = copy.deepcopy(B)
for k, i in sel: out[k][i] = {'label': 'solar_panel', 'points': B[k][i]['points']}
data = json.dumps(out, ensure_ascii=False).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]
p = f'work/chain/{NAME}.json'
if os.path.exists(p):
    if open(p, 'rb').read() != data: raise SystemExit(f'停止：{p} 已存在且內容不同')
else: open(p, 'wb').write(data)
nonB = sum(1 for v in out.values() for o in v if o['label'] == 'hotspot' and o.get('reason') != BS)
cnt = lambda d: {l: sum(1 for v in d.values() for o in v if o['label'] == l) for l in ('solar_panel', 'crack', 'hotspot')}
man = dict(name=NAME, sha256_16=sha, size_bytes=os.path.getsize(p), base=dict(file='sub111s_102bRm7unitAddCellzLo.json', sha256_16=sha_b),
  changes=dict(SemLo_b1_hotspot_to_panel=dict(n=29, note='SemLo_b1 30 框中 1 框（test_644 obj_idx 29，實體 5612）在底檔已是 panel，實際改 29 框', skipped=[dict(image_key=k, obj_idx_sub104e=i) for k, i in skipped], rule='assets/public_dependent/groups/SemLo_b1.csv 的 30 框（實改 29），以 sub104e obj_idx 取 points 後在 sub111s 同影像對 points 相同的 hotspot；改 label 為 solar_panel、移除 reason',
     objects=[dict(image_key=k, obj_idx_in_base=i) for k, i in sel])),
  counts_base=cnt(B), counts=cnt(out), nonB_hotspot=nonB, code='postprocess/steps/s29_edit_semlo_group.py', read='', status='scoring_file_candidate_1125')
mp = f'work/chain/manifests/{NAME}.json.manifest.json'
open(mp, 'wb').write(json.dumps(man, ensure_ascii=False, indent=2).encode('utf-8'))
print(NAME, sha, os.path.getsize(p), cnt(B), cnt(out), 'nonB', nonB)
