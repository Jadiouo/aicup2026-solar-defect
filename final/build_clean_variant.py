# -*- coding: utf-8 -*-
"""r144（12/04）乾淨線 sub123_clean：以 sub118gc 為起點，逐物件還原所有「依排行榜讀值逐框／逐單位修改 Public 影像」的改動，
再把 r142／r143 的三條通用幾何規則（dedupe → buf+0.15（偽色 IR）→ overlap）原樣套在還原後的檔上（直接重用 make_sub122.build）。
還原對象（都從 sub102b 起算；obj_idx 是 sub102b 的索引，後續各步都是原位改 label、新增物件只附加在列表尾端）：
  (R)  sub111s 九個判假實體 hotspot→panel 99 個；(S) sub112s SemLo_b1 29 個；(T) sub113s E399／TailB2Lo／SemLoRest 32 個 → 改回 hotspot＋B 句（reason 取自 sub102b）
  (H)  sub111s b1 cell_z 低側分身 86 個、sub118gc FUSE D 池分身 30 個 → 刪除（列表尾端附加的 hotspot 分身）
points 用 sub118gc 當下的（IR／EO 貼邊等通用步驟都是對「唯一 points」逐一計算、與 label 無關，所以和從 sub102b 重跑一遍等價；verify.py 會檢查）。
先做自測：對未還原的 sub118gc 跑同一條規則鏈，必須逐位元重現 sub122_dca。
用法：env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python final/build_clean_variant.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import sys, os, json, hashlib, collections
from postprocess.lib import geometry_pipeline as M
from postprocess.steps import s35_geometry_rules as M2
from common import local_eval as L

BS = M.BS
def sha16(b): return hashlib.sha256(b).hexdigest()[:16]
def load(p, sha):
    raw = open(p, 'rb').read(); assert sha16(raw) == sha, (p, sha16(raw)); return json.loads(raw)

B102 = load('work/chain/sub102b_cnnOnly.json', 'aaff5312ad4290f7')
D118 = load('work/chain/sub118gc_FUSEpoolD30.json', '7a7f6367402b9286')
MF = lambda n: json.load(open(f'work/chain/manifests/{n}.json.manifest.json', encoding='utf-8'))
m111, m112, m113 = MF('sub111s_102bRm7unitAddCellzLo'), MF('sub112s_111sRmEmLoB1'), MF('sub113s_112uRm32')
R = [(o['image_key'], o['obj_idx_in_base']) for o in m111['changes']['R_hotspot_to_panel']['objects']]
S = [(o['image_key'], o['obj_idx_in_base']) for o in m112['changes']['SemLo_b1_hotspot_to_panel']['objects']]
T = [(o['image_key'], o['obj_idx_in_base']) for g in m113['changes']['hotspot_to_panel']['groups'].values() for o in g['objects']]
assert (len(R), len(S), len(T)) == (99, 29, 32)
FLIP = {}
for tag, lst in (('R', R), ('S', S), ('T', T)):
    for k, i in lst:
        assert (k, i) not in FLIP, ('重複', k, i); FLIP[(k, i)] = tag
assert len(FLIP) == 160

def revert(D118):
    """回傳 (clean118, 統計, 清單)。"""
    out = {}; st = collections.Counter(); twins = []; flips = []
    assert D118.keys() == B102.keys()
    for k in D118:
        b, d = B102[k], D118[k]; n0 = len(b)
        assert len(d) >= n0
        new = []
        for i in range(n0):
            ob, od = b[i], d[i]
            if (k, i) in FLIP:
                assert ob['label'] == 'hotspot' and ob.get('reason') == BS, (k, i)
                assert od['label'] == 'solar_panel' and set(od) == {'label', 'points'}, (k, i, od['label'])
                no = {'label': 'hotspot', 'points': od['points'], 'reason': ob['reason']}
                assert list(ob.keys()) == ['label', 'points', 'reason'], ob.keys()
                new.append(no); st['flip_' + FLIP[(k, i)]] += 1; flips.append((k, i, FLIP[(k, i)]))
            else:
                assert od['label'] == ob['label'] and od.get('reason') == ob.get('reason'), ('非預期的 label/reason 改動', k, i, ob['label'], od['label'])
                new.append(od)
        panel_pts = {json.dumps(o['points']) for o in new if o['label'] == 'solar_panel'}
        for j in range(n0, len(d)):
            o = d[j]
            assert o['label'] == 'hotspot' and o.get('reason') == BS, ('尾端物件不是 B 句 hotspot 分身', k, j)
            assert json.dumps(o['points']) in panel_pts, ('分身 points 對不到任何 panel', k, j)
            twins.append((k, j)); st['twin_removed'] += 1
        out[k] = new
    return out, st, flips, twins

if __name__ == '__main__':
    ck = M.color_keys(D118)
    # 自測：未還原 → 重現 sub122_dca
    t, _ = M2.build(D118, ['dedupe', 'buf+0.15', 'overlap'], ck)
    me = json.dumps(t, ensure_ascii=False).encode('utf-8')
    assert sha16(me) == '99190ae7134ce6b7', '自測失敗：無法重現 sub122_dca'
    print('自測：未還原的 sub118gc 套規則鏈，逐位元等於 sub122_dca', sha16(me))
    C118, st, flips, twins = revert(D118)
    print('還原統計', dict(st))
    assert st['flip_R'] == 99 and st['flip_S'] == 29 and st['flip_T'] == 32 and st['twin_removed'] == 116, dict(st)
    nonB = [(k, i) for k, v in B102.items() for i, o in enumerate(v) if o['label'] == 'hotspot' and o.get('reason') != BS]
    assert len(nonB) == 237 and not any((k, i) in FLIP for k, i in nonB), '還原碰到 237 個文字保險物件'
    out, st2 = M2.build(C118, ['dedupe', 'buf+0.15', 'overlap'], ck)
    data = json.dumps(out, ensure_ascii=False).encode('utf-8'); sha = sha16(data)
    name = 'sub123_clean'; p = f'work/chain/{name}.json'
    if os.path.exists(p) and open(p, 'rb').read() != data: raise SystemExit('停止：已存在且內容不同')
    open(p, 'wb').write(data)
    cnt = collections.Counter(o['label'] for v in out.values() for o in v)
    man = dict(status='local_candidate_not_uploaded', name=name, sha256_16=sha, size_bytes=len(data),
               base=dict(file='sub118gc_FUSEpoolD30.json', sha256_16='7a7f6367402b9286', note='先逐物件還原 Public 專屬修改（見 （內部紀錄，未收錄）），再套 r143 的 dedupe→buf+0.15→overlap'),
               reverted=dict(hotspot_restored={'R_sub111s_9entities': 99, 'S_sub112s_SemLo_b1': 29, 'T_sub113s_E399_TailB2Lo_SemLoRest': 32}, twins_removed={'sub111s_cellzLo_b1': 86, 'sub118gc_FUSE_D30': 30}),
               rules_in_order=['dedupe', 'buf+0.15', 'overlap'], stats=dict(st2), counts={k: int(v) for k, v in cnt.items()}, nonB_hotspot_unchanged=237,
               code='final/build_clean_variant.py', verify='final/build_clean_variant.py', results='（內部紀錄，未收錄）')
    json.dump(man, open(f'work/chain/manifests/{name}.json.manifest.json', 'w'), ensure_ascii=False, indent=2)
    json.dump(dict(flips=flips, twins=twins), open('work/meta/clean_variant_edits.json', 'w'))
    print(name, sha, len(data), dict(st2), dict(cnt))
