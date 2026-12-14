#!/bin/bash
# run21.sh TAG HFH SEED   （ARCH=tiny；與 v13 Q 臂同：外部 raptor,suas,ts,hfS{HFH} 預訓練 8 epoch -> 官方 train 微調 2 epoch、凍結 features[:6]）
R=$(pwd)
export DATA_DIR=$R/data10/ DATA2_DIR=$R/data11/ OUT_DIR=$R/out21/ TORCH_HOME=$R/torch
export EXTSET=raptor,suas,ts,hfS$2 LR=2e-4 SEED=$3 FT_EP=2 FT_LR=5e-5 FT_FREEZE=6 ARCH=tiny
exec python -I train21.py $1 8 G01 G02 G03 G04 full
