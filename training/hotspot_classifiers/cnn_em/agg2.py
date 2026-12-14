"""聚合：各設定的交叉擬合分數 -> 新 parquet（以 nodes_phys.parquet 為底，替換同名欄 score、cnn_em；另附 score_<variant>）。
設定 CFGS：name -> (標籤型態 hard/soft, [(labtag, variant, seeds)...])。無 labtag 的舊檔名在 <RAW1>/s_<variant>_s<seed>_f<f>.npy，
有 labtag 的在 <RAW2>/s_<labtag>_<variant>_s<seed>_f<f>.npy（RAW1、RAW2 見下方環境變數）。
分數定義（硬偽標籤版本的舊聚合規則）：每 variant 對 seed 取平均；有訓練標籤的節點（hard: pl>=0；soft: 偽色）取其 fold 的 held-out 模型，其餘節點取 5 折平均；
score = 各 variant 平均；cnn_em = entity_new 平均（同舊聚合規則）。
Run（PKG 根目錄）: python training/hotspot_classifiers/cnn_em/agg2.py NAME [NAME...]
（包內的整理版是 ranking/cnn/aggregate_variants.py；本檔保留比賽期間的原版）"""
import os,sys,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
R1=os.environ.get('RAW1','work/ranking/cnn_raw_hard');R2=os.environ.get('RAW2','work/ranking/cnn_raw')
NODES_PHYS=os.environ.get('NODES_PHYS','assets/scores/nodes_phys.parquet');OUT_DIR=os.environ.get('AGG_OUT','work/ranking/cnn_agg')
def fpath(labtag,v,s,f):
    p2=f'{R2}/s_{labtag}_{v}_s{s}_f{f}.npy'
    if os.path.exists(p2):return p2
    if labtag=='hard' and os.path.exists(f'{R1}/s_{v}_s{s}_f{f}.npy'):return f'{R1}/s_{v}_s{s}_f{f}.npy'
    raise FileNotFoundError((labtag,v,s,f))
H=lambda v,seeds:('hard',v,seeds)
CFGS={
 'r1_2seed':('hard',[H('crop_m0',[0,1]),H('img_m1',[0,1])]),
 'A5':('hard',[H('crop_m0',[0,1,2,3,4]),H('img_m1',[0,1,2,3,4])]),
 'A3new':('hard',[H('crop_m0',[2,3,4]),H('img_m1',[2,3,4])]),   # 只用新 seed（與 r1_2seed 不重疊的獨立重複）
 'S3':('hard',[H('small_crop_in',[0,1,2]),H('small_img_in',[0,1,2])]),
 'S2':('hard',[H('small_crop_in',[0,1]),H('small_img_in',[0,1])]),
 'T2in':('hard',[H('crop_in',[0,1])]),
 'A5S3':('hard',[H('crop_m0',[0,1,2,3,4]),H('img_m1',[0,1,2,3,4]),H('small_crop_in',[0,1,2]),H('small_img_in',[0,1,2])]),
 'softall':('soft',[('softall','crop_m0',[0,1,2]),('softall','img_m1',[0,1,2])]),
 'softclean':('soft',[('softclean','crop_m0',[0,1,2]),('softclean','img_m1',[0,1,2])]),
}
def build(name,d):
    mode,parts=CFGS[name];fold=d.fold.values;pl=d.pl.values;N=len(d);lab=(pl>=0) if mode=='hard' else (d.is_color.values==1)
    per={}
    for lt,v,seeds in parts:
        S=np.zeros((5,N))
        for f in range(5):S[f]=np.mean([np.load(fpath(lt,v,s,f)) for s in seeds],0)
        sc=S.mean(0)
        for f in range(5):
            m=(fold==f)&lab;sc[m]=S[f][m]
        per[f'{lt}_{v}']=sc
    sc=np.mean(list(per.values()),0)
    return sc,per
def auc_table(sc,d):
    fold=d.fold.values;pl=d.pl.values;r=[]
    for f in range(5):
        m=(fold==f)&(pl>=0);r.append((roc_auc_score(pl[m],sc[m]),average_precision_score(pl[m],sc[m])))
    return np.mean([x[0] for x in r]),np.mean([x[1] for x in r])
if __name__=='__main__':
    d0=pd.read_parquet(NODES_PHYS)
    for name in sys.argv[1:]:
        d=d0.copy();sc,per=build(name,d);d['score']=sc
        for k,v in per.items():d['score_'+k]=v
        d['cnn_em']=d.groupby('entity_new').score.transform('mean')
        au,ap=auc_table(sc,d);print(name,'held-out(hard pl) mean AUC %.4f AP %.4f'%(au,ap),flush=True)
        os.makedirs(OUT_DIR,exist_ok=True);d.to_parquet(f'{OUT_DIR}/nodes_phys_{name}.parquet')
        if name=='r1_2seed':print('與現有 score 最大差',float(np.abs(sc-d0.score.values).max()),'cnn_em',float(np.abs(d.cnn_em.values-d0.cnn_em.values).max()))
