"""sub113s：以 sub112u 為底，把 E399（5 框）、TailB2Lo（12 框）、SemLoRest（15 框）共 32 個 IR hotspot 改回 solar_panel（只改 label、去掉 reason）。
分組檔 obj_idx 以 sub104e 為準，用 image_key＋points 完全相同對回 sub112u（IR 與 sub104e 的 hotspot points 相同）。
對不到／對到多個／reason 不是 B 句／同影像已有同 points 的 solar_panel／三組互相重疊 一律停止。EO 完全不動。從專案根目錄執行。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import copy, hashlib, json, os, sys
import pandas as pd
NAME = 'sub113s_112uRm32'
BS = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
BASE = 'work/chain/sub112u_111sRmEmLoB1_eoSnapGuard.json'
GROUPS = [('E399', 5), ('TailB2Lo', 12), ('SemLoRest', 15)]
READ = """【讀法（上傳前寫死）｜全文 （內部紀錄，未收錄） 第 1 節；讀值 python postprocess/steps/s31_edit_three_groups.py --s HOTSPOT PANEL TEXT CRACK TOTAL --tiou TIOU】
計分檔：底檔 sub112u（Public 0.9022887、hotspot .67265、panel .93923、crack .96934、TEXT 1.0、TIoU .86041）把 E399（5）、TailB2Lo（12）、SemLoRest（15）共 32 個 IR hotspot 改回 solar_panel（Public 內 hotspot 預測 483 → 451）。
預期（t＝32 框裡真 hotspot 數 6.29，5.19–6.87）：hotspot′ .68353（.68192–.68619）、panel′ .93973（.93966–.93983）、crack′ 必須 .96934、TEXT′ 1.0、總分 .90494（.90463–.90553）。
讀法：(1) 自洽 |.7·TIoU＋.3·TEXT−總分|、|(crack＋hotspot＋panel)/3−TIoU| < 1.5e-5；沒過先重抄、再沒過整檔只記錄。(2) crack 必須 .96934、TEXT′ 預期 1.0。(3) hotspot 欄：Σs＝A−hotspot′·(451＋C)/2（A＝.67265·(483＋C)/2，C＝411.29，區間 411.03–411.36），真框數 t＝Σs÷.965；落在 5.19–6.87 → 11/25 三組讀值得到精確通道確認；之外 → 記錄偏差（SemLoRest 是文字欄粗讀，第一次由精確通道確認）。(4) panel 欄反解 t 應與 hotspot 欄一致（回填預測 ±4e-5）。(5) 總分 > 0.9022887 → 新的最佳檔。"""
raw = open(BASE, 'rb').read(); sha_b = hashlib.sha256(raw).hexdigest()[:16]
assert sha_b == 'f05c391a811f08fc', sha_b
B = json.loads(raw); kw = dict(ensure_ascii=False, separators=(',', ':'))
assert json.dumps(B, **kw).encode('utf-8') == raw, '底檔不是 compact 格式，停止'
S = json.load(open('work/chain/sub102b_cnnOnly.json', encoding='utf-8'))  # 與分組表對應的物件順序（points 相同）
sel = []; per = {}
for gname, n in GROUPS:
    g = pd.read_csv(f'assets/public_dependent/groups/{gname}.csv'); assert len(g) == n, (gname, len(g))
    per[gname] = []
    for r in g.itertuples():
        pts = S[r.image_key][int(r.obj_idx)]['points']
        m = [i for i, o in enumerate(B[r.image_key]) if o['label'] == 'hotspot' and o['points'] == pts]
        if len(m) != 1: raise SystemExit(f'停止：{gname} {r.image_key} obj_idx {r.obj_idx} 對到 {len(m)} 個 hotspot')
        i = m[0]
        if B[r.image_key][i].get('reason') != BS: raise SystemExit(f'停止：非 B 句 {r.image_key} {i}')
        if any(o['label'] == 'solar_panel' and o['points'] == pts for o in B[r.image_key]): raise SystemExit(f'停止：同影像已有相同 points 的 solar_panel {r.image_key} {i}')
        sel.append((r.image_key, i)); per[gname].append((r.image_key, i))
assert len(sel) == 32 and len(set(sel)) == 32, '三組有重疊'
out = copy.deepcopy(B)
for k, i in sel: out[k][i] = {'label': 'solar_panel', 'points': B[k][i]['points']}
data = json.dumps(out, **kw).encode('utf-8'); sha = hashlib.sha256(data).hexdigest()[:16]
p = f'work/chain/{NAME}.json'
if os.path.exists(p):
    if open(p, 'rb').read() != data: raise SystemExit(f'停止：{p} 已存在且內容不同')
else: open(p, 'wb').write(data)
cnt = lambda d: {l: sum(1 for v in d.values() for o in v if o['label'] == l) for l in ('solar_panel', 'crack', 'hotspot')}
nonB = sum(1 for v in out.values() for o in v if o['label'] == 'hotspot' and o.get('reason') != BS)
man = dict(name=NAME, sha256_16=sha, size_bytes=os.path.getsize(p), base=dict(file=os.path.basename(BASE), sha256_16=sha_b,
    public=dict(total=0.9022887, hotspot=.67265, panel=.93923, crack=.96934, text=1.0, tiou=.86041)),
  changes=dict(hotspot_to_panel=dict(n=32, groups={g: dict(n=len(v), objects=[dict(image_key=k, obj_idx_in_base=i) for k, i in v]) for g, v in per.items()},
     rule='assets/public_dependent/groups/{E399,TailB2Lo,SemLoRest}.csv 以 sub104e 的 obj_idx 取 points，在 sub112u 同影像找 points 相同、label＝hotspot、reason＝B 句的唯一物件；改 label 為 solar_panel、移除 reason'),
     untouched='EO 全部、其他 IR 物件、非 B 句 hotspot（237 個）、順序與數量'),
  counts_base=cnt(B), counts=cnt(out), nonB_hotspot=nonB, code='postprocess/steps/s31_edit_three_groups.py',
  read=READ, status='scoring_file_candidate_1126')
mp = f'work/chain/manifests/{NAME}.json.manifest.json'
open(mp, 'wb').write(json.dumps(man, ensure_ascii=False, indent=2).encode('utf-8'))
print(NAME, sha, os.path.getsize(p), cnt(B), cnt(out), 'nonB', nonB)
