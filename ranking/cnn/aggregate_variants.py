"""聚合各種自訓設定（變體組合）的交叉擬合分數，輸出覆蓋 score、cnn_em 的節點表 nodes_cnn_<設定名小寫>.parquet。

用途
  最終提交鏈用到的兩份：S3（ConvNeXt-S 兩變體 x 3 seed、硬偽標籤）→ nodes_cnn_s3.parquet；
  softclean（ConvNeXt-T crop_m0／img_m1 x 3 seed、LLP 前 48 個提交擬合出的軟標籤）→ nodes_cnn_softclean.parquet。
  其餘設定（r1_2seed、A5、A3new、S2、T2in、A5S3、softall）是比較用，保留在 CFGS。
  分數定義：每 variant 對 seed 取平均；有訓練標籤的節點（硬：pl>=0；軟：偽色）取其 fold 的 held-out 模型，其餘取 5 折平均；
  score＝各 variant 平均；cnn_em＝entity_new 平均。
輸入  --nodes-phys nodes_phys.parquet（phys_entity.py 的輸出）；--raw selftrain.py 的輸出資料夾（s_<labtag>_<variant>_s<seed>_f<fold>.npy）
輸出  --out-dir/nodes_cnn_<設定名小寫>.parquet（例：S3 → nodes_cnn_s3.parquet）
指令範例  python ranking/cnn/aggregate_variants.py S3 softclean --raw work/ranking/cnn_raw --nodes-phys work/ranking/nodes/nodes_phys.parquet --out-dir work/ranking/nodes
已知不確定性
  - 軟標籤設定的 held-out AUC 以硬偽標籤 pl 當尺，有循環性（比賽期間的實驗紀錄（不隨包））。
  - softall（用 54 個提交的 LLP 擬合）與 softclean（只用前 48 個）都用到 Public 排行榜成績；見 ranking/README.md 「使用 Public 排行榜成績的部分」。
  - CNN 訓練不保證逐位元重現；賽後重訓權重在 weights/hotspot/retrain_cnnem_*（與原分數的差異見 WEIGHTS.md），後處理鏈用的是儲存的原始分數。
"""
import argparse,os,sys,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
R2='work/ranking/cnn_raw'
def fpath(labtag,v,s,f):
    p2=f'{R2}/s_{labtag}_{v}_s{s}_f{f}.npy'
    if os.path.exists(p2):return p2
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
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+',choices=sorted(CFGS))
    ap.add_argument('--raw',default='work/ranking/cnn_raw');ap.add_argument('--nodes-phys',default='work/ranking/nodes/nodes_phys.parquet');ap.add_argument('--out-dir',default='work/ranking/nodes')
    AR=ap.parse_args();R2=AR.raw;os.makedirs(AR.out_dir,exist_ok=True)
    d0=pd.read_parquet(AR.nodes_phys)
    for name in AR.names:
        d=d0.copy();sc,per=build(name,d);d['score']=sc
        for k,v in per.items():d['score_'+k]=v
        d['cnn_em']=d.groupby('entity_new').score.transform('mean')
        au,ap_=auc_table(sc,d);print(name,'held-out(hard pl) mean AUC %.4f AP %.4f'%(au,ap_),flush=True)
        d.to_parquet(f'{AR.out_dir}/nodes_cnn_{name.lower()}.parquet')
