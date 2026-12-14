"""sub111s：從 sub102b 把九個判假實體的 hotspot 改回 panel（R），並對 cell_z 低的 panel 加 hotspot 分身（H）。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json, copy, hashlib, os, sys
import pandas as pd
from common import submission_format as make_submission
NAME = 'sub111s_102bRm7unitAddCellzLo'
ENTS = {4388, 6179, 6197, 2167, 5612, 5600, 5333, 5347, 5348}
BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
bp = 'work/chain/sub102b_cnnOnly.json'; raw = open(bp, 'rb').read()
sha_b = hashlib.sha256(raw).hexdigest()[:16]; assert sha_b == 'aaff5312ad4290f7'
B = json.loads(raw)
assert json.dumps(B, ensure_ascii=False).encode('utf-8') == raw, '底檔序列化方式不同'
he = pd.read_csv('assets/public_dependent/hot_boxes_edge.csv')
for r in he[he.sel_102b == 1].itertuples():
    o = B[r.image_key][r.obj_idx]; assert o['label'] == 'hotspot', (r.image_key, r.obj_idx)
R = he[he.ent.isin(ENTS) & (he.sel_102b == 1)]
Rk = sorted(zip(R.image_key, R.obj_idx.astype(int)), key=lambda t: (t[0], t[1]))
assert len(Rk) == 99, len(Rk)
for k, i in Rk: assert B[k][i]['label'] == 'hotspot' and B[k][i]['reason'] == BS
h2 = pd.read_csv('assets/public_dependent/groups/H2p_all.csv'); lo = h2[h2.cell_z < 1.2967113]
assert len(lo) == 90, len(lo)
H = lo[~lo.ent.isin(ENTS)]; assert len(H) == 86, len(H)
Hk = sorted(zip(H.image_key, H.obj_idx.astype(int)), key=lambda t: (t[0], t[1]))
assert not set(Hk) & set(Rk)
out = copy.deepcopy(B)
for k, i in Rk:
    out[k][i] = {'label': 'solar_panel', 'points': B[k][i]['points']}
for k, i in Hk:
    src = B[k][i]; assert src['label'] == 'solar_panel'
    assert all(not (o['label'] == 'hotspot' and o['points'] == src['points']) for o in out[k])
    out[k].append({'label': 'hotspot', 'points': src['points'], 'reason': BS})
nonB = [(k, i) for k, v in B.items() for i, o in enumerate(v) if o['label'] == 'hotspot' and o.get('reason') != BS]
assert all(out[k][i] == B[k][i] for k, i in nonB)
mx = max(len(v) for v in out.values()); assert mx <= 480
data = json.dumps(out, ensure_ascii=False).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]
p = f'work/chain/{NAME}.json'
def wif(path, d):
    if os.path.exists(path):
        if open(path, 'rb').read() == d: print('已存在且內容相同，略過', path); return
        raise SystemExit(f'停止：{path} 已存在且內容不同')
    open(path, 'wb').write(d)
# 先檢查再寫：暫存檢查
tmp = 'work/tmp/_check.json'; open(tmp, 'wb').write(data)
tl = make_submission.load_test_list('assets/reference/test_images.csv'); r = make_submission.check(tmp, tl); print('check ->', repr(r)); assert not r
wif(p, data)
entmap = dict(zip(zip(he.image_key, he.obj_idx), he.ent)); entH = dict(zip(zip(h2.image_key, h2.obj_idx), h2.ent))
man = dict(name=NAME, sha256_16=sha, size_bytes=os.path.getsize(p), base=dict(file='sub102b_cnnOnly.json', sha256_16=sha_b),
  changes=dict(R_hotspot_to_panel=dict(n=len(Rk), objects=[dict(image_key=k, obj_idx_in_base=i, entity=int(entmap[(k, i)])) for k, i in Rk], entities=sorted(ENTS)),
               H_hotspot_twin=dict(n=len(Hk), rule='H2p_all cell_z<1.2967113 扣九個實體 4 框', objects=[dict(image_key=k, obj_idx_in_base=i, entity=int(entH[(k, i)])) for k, i in Hk], reason=BS),
               counts=dict(R=len(Rk), H=len(Hk))),
  diff_vs_base=dict(hotspot_to_panel=len(Rk), hotspot_twins_added=len(Hk), others=0, protected_nonB_hotspot_unchanged=len(nonB)),
  code='postprocess/steps/s28_edit_judged_entities_and_twins.py', read='', status='scoring_file_candidate_1124')
wif(f'work/chain/manifests/{NAME}.json.manifest.json', json.dumps(man, ensure_ascii=False, indent=2).encode('utf-8'))
print(NAME, sha, os.path.getsize(p), 'R', len(Rk), 'H', len(Hk), 'max/img', mx, 'nonB', len(nonB))
