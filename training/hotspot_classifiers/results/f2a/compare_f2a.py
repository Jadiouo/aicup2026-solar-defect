import numpy as np, pandas as pd, json, os
from scipy.stats import spearmanr
# 重訓輸出（modal_retrain_f2a.py 的 OUT_DIR/f2a/）與原分數（比賽期間的輸出，不隨包；fp16 重訓版見 weights/hotspot/retrain_f2a_*）
M=os.environ.get('F2A_RETRAIN','work/hotspot_classifiers/retrain_out/f2a/')
ORIG=os.environ.get('HSC_ORIG','work/hotspot_classifiers/original')
PACK=os.environ.get('PACK','work/ranking/crop_pack')
m=pd.read_parquet(PACK+'/pack_meta.parquet'); m=m[m.split=='test'].reset_index(drop=True)
gray=(m.is_color==0).values&(m.label=='solar_panel').values
res={'seeds':{}}; O=[];R=[]
for s in range(5):
    o=pd.read_parquet(f'{ORIG}/f2A/F2A_full_s{s}/test_scores.parquet'); r=pd.read_parquet(f'{M}F2A_full_s{s}_test_scores.parquet')
    assert (o.image_key.values==r.image_key.values).all()
    a,b=o.local_spot.values,r.local_spot.values; O.append(pd.Series(a).rank(pct=True).values); R.append(pd.Series(b).rank(pct=True).values)
    res['seeds'][s]=dict(spearman=float(spearmanr(a,b)[0]),max_abs_diff=float(np.abs(a-b).max()),spearman_gray=float(spearmanr(a[gray],b[gray])[0]),
       gray_top300_overlap=len(set(np.argsort(-a[gray])[:300])&set(np.argsort(-b[gray])[:300])))
ao,ar=np.mean(O,0),np.mean(R,0)
res['mean5']=dict(spearman=float(spearmanr(ao,ar)[0]),spearman_gray=float(spearmanr(ao[gray],ar[gray])[0]),gray_top300_overlap=len(set(np.argsort(-ao[gray])[:300])&set(np.argsort(-ar[gray])[:300])),gray_top100=len(set(np.argsort(-ao[gray])[:100])&set(np.argsort(-ar[gray])[:100])))
# noise floor: original seed0 vs seed1 gray top300
res['orig_s0_vs_s1_gray_top300']=len(set(np.argsort(-O[0][gray])[:300])&set(np.argsort(-O[1][gray])[:300]))
res['n_gray']=int(gray.sum())
json.dump(res,open(M+'../compare_f2a.json','w'),indent=1)
print(json.dumps(res,indent=1))
for s in range(5): print(json.load(open(M+f'F2A_full_s{s}_result.json')))
