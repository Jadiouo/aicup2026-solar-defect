# -*- coding: utf-8 -*-
"""把「依分數重排後的標籤」與「用 obb 角點平均過的 IR 多邊形」合成一個提交檔。
  標籤與 reason、EO 全部來自 sub09_rankavg_909（s03 的第二次輸出）；
  IR 影像的 points 換成 sub14_ir_obbavg（s04）的 points；EO 影像不動。
說明：比賽期間沒有留下這一步的腳本，這份是依逐物件比對重建的，輸出與當年上傳的檔案逐位元相同（final/build_submission.py 會驗 sha256）。
用法：python postprocess/steps/s05_compose_labels_and_polygons.py"""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
L = lambda n: json.load(open(f'work/chain/{n}.json', encoding='utf-8'))
s09, s14 = L('sub09_rankavg_909'), L('sub14_ir_obbavg')
out = {}
for k in s09:
    assert len(s09[k]) == len(s14[k]), k
    out[k] = [dict(a, points=b['points']) if '/IR/' in k else a for a, b in zip(s09[k], s14[k])]
with open('work/chain/sub15_rankavg_iravg.json', 'w', encoding='utf-8') as f:
    f.write(json.dumps(out, ensure_ascii=False))
print('sub15_rankavg_iravg written')
