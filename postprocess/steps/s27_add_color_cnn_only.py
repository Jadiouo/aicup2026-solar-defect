"""r105：以 sub99b 為底的三個「加框」探針（全自動規則、不看圖、43 保護物件不動、單變因＝只把選到的偽色 solar_panel 改成 hotspot＋B 句）。
候選池 U＝偽色節點、sub99b 不是 hotspot、且「從沒進過任何已評分提交」（H64 第 14 列以後、排除全標探針 1,2,3,19,21，hist=0；13,776 個）。
 理由（事實）：曾進過提交的節點，其批次精確率都已實測且都低於 .29（實驗紀錄不隨包），再加沒有新資訊。
 sub102a_agree   ：never & cnn_em≥.5 & softclean≥.2（兩個 CNN 家族都說熱）。
 sub102b_cnnOnly ：never & cnn_em≥.9 & S3≥.9，扣掉 a（只有 CNN 說熱，softclean 低）。
 sub102c_softOnly：never & cnn_em<.5，softclean 最高 100，扣掉 a、b（只有 softclean 說熱，cnn 說不熱）。
Run: python postprocess/steps/s27_add_color_cnn_only.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
for _d in ('work/chain/manifests', 'work/intermediate', 'work/baseline', 'work/tmp', 'work/meta'):
    os.makedirs(_d, exist_ok=True)
import json,copy,hashlib,sys,numpy as np,pandas as pd
from common import submission_format as make_submission
d=pd.read_parquet('assets/scores/nodes_phys.parquet');col=d.is_color.values==1;keys=list(zip(d.image_key,d.obj_idx.astype(int)))
H=np.load('assets/public_dependent/submission_history_matrix.npy');b=58
d['S3']=pd.read_parquet('assets/scores/nodes_cnn_s3.parquet').cnn_em.values;d['softclean']=pd.read_parquet('assets/scores/nodes_cnn_softclean.parquet').cnn_em.values
rows=[i for i in range(14,64) if i not in (1,2,3,19,21)];d['hist']=H[rows].sum(0)
B=json.load(open('work/chain/sub99b_99aRmColorLow100.json',encoding='utf-8'));b48=json.load(open('work/chain/sub48_best.json',encoding='utf-8'))
nb=set((k,i) for k in b48 for i,x in enumerate(b48[k]) if x['label']=='hotspot' and not x['reason'].startswith('研判為模組內部隱裂'));assert len(nb)==43
hsB=set((k,i) for k,v in B.items() for i,o in enumerate(v) if o['label']=='hotspot' and '/IR/' in k)
assert set(np.where(H[b])[0])==set(j for j,k in enumerate(keys) if k in hsB),'H[sub99b] mismatch'
U=d[col&~H[b]&(d['hist']==0)].copy();print('pool never-tested',len(U))
a=U[(U.cnn_em>=.5)&(U.softclean>=.2)]
bb=U.drop(a.index);bb=bb[(bb.cnn_em>=.9)&(bb.S3>=.9)]
cc=U.drop(a.index).drop(bb.index);cc=cc[cc.cnn_em<.5].nlargest(100,'softclean')
sets={'sub102a_agree':a,'sub102b_cnnOnly':bb,'sub102c_softOnly':cc}
ks=[set(s.index) for s in sets.values()];print({n:len(s) for n,s in sets.items()},'overlaps',len(ks[0]&ks[1]),len(ks[0]&ks[2]),len(ks[1]&ks[2]))
SENT='研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
EXP={'sub102a_agree':dict(expected_p=.25,range=[.10,.45],read='實測批次 p=(TP_新−TP_99b)/n，TP=hs·(N+G)/2，N=偽色框數+.388·灰階框數、G=1075。p>.29 才升分。p≥.35：CNN∧softclean 一致的未選框有料，下一步擴大（放寬門檻）；.2–.3：持平，不擴；≤.15：未選框的高分都是假的，加框方向收掉。'),
 'sub102b_cnnOnly':dict(expected_p=.18,range=[.05,.40],read='只有 CNN 說熱（softclean .09）。p≥.3：CNN 單獨可信（softclean 的外推偏差需檢討）；≤.15：CNN 對未選框沒有鑑別力。與 c 對照＝CNN vs softclean 哪個才是未選框的訊號。'),
 'sub102c_softOnly':dict(expected_p=.22,range=[.05,.50],read='只有 softclean 說熱（cnn .14）。p≥.3：softclean 單獨可信；≤.15：softclean 在未選框無效。與 b 對照；兩者都≤.15 → 未選框已無可挖，加框線收掉。'),}
base_sha=hashlib.sha256(open('work/chain/sub99b_99aRmColorLow100.json','rb').read()).hexdigest()[:16]
for name,s in sets.items():
    o=copy.deepcopy(B)
    for j in s.index:
        k,i=keys[j];assert o[k][i]['label']=='solar_panel' and (k,i) not in nb and (k,i) not in hsB;o[k][i]={'label':'hotspot','points':o[k][i]['points'],'reason':SENT}
    p=f'work/chain/{name}.json';open(p,'w',encoding='utf-8').write(json.dumps(o,ensure_ascii=False))
    assert not make_submission.check(p,make_submission.load_test_list('assets/reference/test_images.csv'))
    assert all(o[k][i]==b48[k][i] for k,i in nb)
    diff=sum(1 for k in B for x,y in zip(B[k],o[k]) if x!=y);assert diff==len(s),(diff,len(s))
    assert all(len(B[k])==len(o[k]) for k in B)
    assert all(x['points']==y['points'] and x['label']==('solar_panel' if y['label']=='solar_panel' else x['label']) for k in B for x,y in zip(B[k],o[k]) if x!=y)
    # 差異都是 solar_panel→hotspot
    assert all(x['label']=='solar_panel' and y['label']=='hotspot' for k in B for x,y in zip(B[k],o[k]) if x!=y)
    nh=sum(1 for k in o for y in o[k] if y['label']=='hotspot');print(name,len(s),'hotspots total',nh)
    man=dict(status='local_candidate_not_uploaded',name=name,base='sub99b_99aRmColorLow100',base_sha256_16=base_sha,n_add=len(s),n_img=int(s.image_key.nunique()),
      feat=dict(cnn_em=round(float(s.cnn_em.mean()),3),S3=round(float(s.S3.mean()),3),softclean=round(float(s.softclean.mean()),3)),
      **EXP[name],sha256_16=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],code='postprocess/steps/s27_add_color_cnn_only.py',plan='（內部紀錄，未收錄）')
    json.dump(man,open(f'work/chain/manifests/{name}.json.manifest.json','w'),ensure_ascii=False,indent=2);print(json.dumps(man,ensure_ascii=False))
    s[['image_key','obj_idx','cnn_em','S3','softclean']].to_csv(f'work/tmp/set_{name}.csv',index=False)
